"""Rebuild all trained components on one CUDA GPU. Save only best inner-dev epochs."""

import gc
import random

import torch
from torch.nn.functional import cross_entropy

from . import bert, qwen
from .candidates import generate
from .dataset import load
from .encoding import collate, encode
from .extractive_f1 import evaluate_f1
from .policy import top
from .splits import inner
from .storage import SEEDS, file_hash, read, seed_all, write

KEY = "macro_extractive_f1"


def check_cuda():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires CUDA and BF16. CPU replay is available separately.")


def state(path, obj):
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def bert_epoch(net, rows, order, pad, micro, weight, optimizer, schedule):
    net.train()
    for step, ids in enumerate(order, 1):
        block = [rows[i] for i in ids]
        total = sum(weight if e.chat.vertical == "Services" else 1.0 for e in block)
        optimizer.zero_grad(set_to_none=True)
        for group in bert.parts(block, micro):
            tok, mask, owner, starts = collate(group, pad)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                joint, none = net(tok.cuda(), mask.cuda(), owner.cuda())
                parts = net.loss(joint, none, group, starts, per_example=True)
            weights = parts.new_tensor(
                [weight if e.chat.vertical == "Services" else 1.0 for e in group]
            )
            ((parts * weights).sum() / total).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step == 1 or step % 100 == 0:
            print(f"  step {step}/{len(order)}", flush=True)


def fit_bert(kind, seed, fold, fit, dev, rows, weights, balanced, smoke):
    name = (
        "rubert_large" if kind == "large" else ("bal" if balanced else "qa") + str(seed)
    ) + f"_f{fold}"
    file = weights / (name + ".pt")
    if file.exists():
        return
    best_file = file.with_suffix(".best")
    seed_all(seed)
    tok, net = bert.build(kind)
    if balanced:
        base = weights / f"qa{seed}_f{fold}.pt"
        net.load_state_dict(
            torch.load(base, map_location="cpu", weights_only=True, mmap=True)["model"]
        )
    active = [rows[i] for i in fit if rows[i].chat.target == "NONE" or rows[i].gold_spans]
    if balanced:
        rng = random.Random(seed)
        services = [x for x in active if x.chat.vertical == "Services"]
        other = [x for x in active if x.chat.vertical != "Services"]
        n = min(2000, len(services), len(other))
        active = rng.sample(services, n) + rng.sample(other, n)
    held = [rows[i] for i in dev]
    epochs = 1 if balanced or smoke else 2
    if smoke:
        active, held = active[:4], held[:8]
    cap = max(48, max(len(x.windows) for x in active))
    orders = [bert.batches(active, 24, seed + e, cap) for e in range(epochs)]
    steps = sum(map(len, orders))
    warmup = max(1, round(steps * 0.05))
    lr = 0.000003 if balanced else 0.00002
    net.cuda()
    optimizer = torch.optim.AdamW(
        [
            {"params": net.encoder.parameters(), "lr": lr},
            {
                "params": [p for k, p in net.named_parameters() if not k.startswith("encoder.")],
                "lr": lr * 10,
            },
        ],
        weight_decay=0.01,
        fused=True,
    )

    def ratio(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (steps - step) / max(1, steps - warmup))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, ratio)
    micro = 24 if kind == "modern" else 10
    best = -1.0
    for epoch, order in enumerate(orders, 1):
        print(name, epoch, len(active), flush=True)
        bert_epoch(
            net,
            active,
            order,
            tok.pad_token_id,
            micro,
            1.0 if balanced else 1.6,
            optimizer,
            schedule,
        )
        predictions = bert.score(net, held, tok.pad_token_id, micro, bias=0.0)
        metrics = evaluate_f1([e.chat for e in held], [top(p) for p in predictions])
        print(name, "inner-dev", metrics, flush=True)
        if metrics[KEY] > best + 1e-8:
            best = metrics[KEY]
            state(
                best_file,
                dict(model=net.state_dict(), epoch=epoch, metrics=metrics, fold=fold, seed=seed),
            )
    best_file.replace(file)


def fit_qwen(family, fold, fit, dev, chats, candidates, weights, smoke):
    name = f"{family}_f{fold}"
    adapter = weights / name
    if (adapter / "adapter_model.safetensors").exists():
        return
    seed_all()
    net = qwen.load_model(family)
    model, backbone, weight, tok = net
    selected = [i for i in fit if chats[i].target in qwen.candidates_for(chats[i], candidates[i])]
    rng = random.Random(42)
    valid = []
    for category in sorted({c.vertical for c in chats}):
        possible = [i for i in dev if chats[i].vertical == category]
        valid.extend(rng.sample(possible, min(192, len(possible))))
    valid.sort()
    if smoke:
        selected, valid = selected[:4], valid[:8]
    limit = qwen.LIMITS[family]
    eval_rows = qwen.prompts(tok, chats, candidates, valid, limit)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=5.0e-5, weight_decay=0.01, fused=True
    )
    epochs = 1 if smoke else 2
    total = ((len(selected) + 31) // 32) * epochs
    best = -1.0
    step = 0
    temporary = weights / (name + ".partial")
    for epoch in range(epochs):
        salt = 42 + epoch
        encoded = qwen.prompts(tok, chats, candidates, selected, limit, salt)
        model.train()
        for block in qwen.batches(selected, encoded, 32, random.Random(salt)):
            step += 1
            optimizer.param_groups[0]["lr"] = (
                5.0e-5 * min(1.0, step / 24) * max(0.08, 1 - step / total)
            )
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(block), 4):
                group = block[offset : offset + 4]
                logits, gold = qwen.model_logits(backbone, weight, tok, encoded, group, chats)
                loss = cross_entropy(
                    logits, torch.tensor(gold, device="cuda"), reduction="sum"
                ) / len(block)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % 50 == 0:
                print(name, f"step {step}/{total}", flush=True)
        optimizer.zero_grad(set_to_none=True)
        scores = qwen.score(net, eval_rows, valid)
        metrics = evaluate_f1([chats[i] for i in valid], [top(scores[i]) for i in valid])
        print(name, "inner-dev", metrics, flush=True)
        if metrics[KEY] > best + 1e-8:
            best = metrics[KEY]
            model.save_pretrained(temporary, safe_serialization=True)
            write(temporary / "metrics.json", dict(fold=fold, epoch=epoch + 1, metrics=metrics))
    temporary.replace(adapter)


def train(data, work, smoke=False, only="all"):
    check_cuda()
    plan = read(work / "folds.json")
    if any(file_hash(data / (s + ".csv")) != plan[s + "_sha256"] for s in ("train", "val")):
        raise ValueError("Data changed after preparing folds")
    weights = work / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    key = {"split": plan["split_sha256"], "source": plan["train_sha256"], "smoke": smoke}
    sig = weights / "source.json"
    if (sig.exists() and read(sig) != key) or (not sig.exists() and any(weights.iterdir())):
        raise ValueError("Different or untracked checkpoints. Use an empty working directory.")
    write(sig, key)
    chats = load(data / "train.csv")
    folds = [inner(chats, plan, f) for f in range(1 if smoke else 5)]
    for kind in ("modern", "large"):
        if only not in ("all", "bert"):
            continue
        tok = bert.TransformersTokenizer(bert.snapshot(kind))
        rows = [encode(c, tok) for c in chats]
        for f, (fit, dev) in enumerate(folds):
            for seed in (42,) if kind == "large" or smoke else SEEDS:
                for balanced in (False, True) if kind == "modern" else (False,):
                    fit_bert(kind, seed, f, fit, dev, rows, weights, balanced, smoke)
                    gc.collect()
                    torch.cuda.empty_cache()
        del rows
    if only == "bert":
        return
    candidates = [generate(c) for c in chats]
    for family, n in qwen.FOLDS.items():
        if only not in ("all", family):
            continue
        for f, (fit, dev) in enumerate(folds[:n]):
            fit_qwen(family, f, fit, dev, chats, candidates, weights, smoke)
            gc.collect()
            torch.cuda.empty_cache()
