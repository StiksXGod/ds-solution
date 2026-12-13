"""Extractive support vote. Identical message boundaries and top-20 span decoder."""

import gc
import math
import random

import torch
from torch import nn

from .encoding import TransformersTokenizer, collate, encode
from .policy import top
from .storage import SEEDS, seed_all, snapshot


class HFEncoder(nn.Module):
    def __init__(self, model, vocab_size, *, from_config=False):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        if from_config:
            config = AutoConfig.from_pretrained(model, local_files_only=True)
            self.encoder = AutoModel.from_config(config)
        else:
            self.encoder = AutoModel.from_pretrained(model, local_files_only=True)
        self.encoder.resize_token_embeddings(vocab_size, mean_resizing=False)
        self.hidden = self.encoder.config.hidden_size

    def forward(self, ids, mask):
        return self.encoder(input_ids=ids, attention_mask=mask.long()).last_hidden_state


class ExtractiveQA(nn.Module):
    def __init__(self, encoder, max_answer=16):
        super().__init__()
        self.encoder = encoder
        self.max_answer = max_answer
        self.qa = nn.Linear(encoder.hidden, 2)
        self.none = nn.Linear(encoder.hidden, 1)

    def forward(self, ids, mask, owner):
        hidden = self.encoder(ids, mask)
        start, end = self.qa(hidden).float().unbind(dim=-1)
        width = self.max_answer
        pad = nn.functional.pad(end, (0, width - 1), value=-1e4)
        padded_end = pad.unfold(1, width, 1)
        same_message = owner[:, :, None] == nn.functional.pad(
            owner, (0, width - 1), value=-1
        ).unfold(1, width, 1)
        valid = same_message & (owner[:, :, None] >= 0)
        joint = (start[:, :, None] + padded_end).masked_fill(~valid, -1e4)
        return joint, self.none(hidden[:, 0]).float().squeeze(-1)

    @staticmethod
    def loss(joint, none, examples, starts, *, per_example=False):
        losses = []
        for example, begin, end in zip(examples, starts[:-1], starts[1:], strict=True):
            no_answer = none[begin:end].max()
            if example.chat.target == "NONE":
                gold = no_answer
            elif example.gold_spans:
                w, a, d = torch.tensor(example.gold_spans, device=joint.device).T
                gold = torch.logsumexp(joint[w + begin, a, d], dim=0)
            else:
                continue
            total = torch.logaddexp(torch.logsumexp(joint[begin:end].flatten(), dim=0), no_answer)
            losses.append(total - gold)
        if per_example:
            if len(losses) != len(examples):
                raise ValueError("Per-dialogue scoring requires an aligned span for every example")
            return torch.stack(losses)
        return torch.stack(losses).mean() if losses else none.sum() * 0


def batches(examples, batch, seed, max_windows):
    rng = random.Random(seed)
    ids = list(range(len(examples)))
    rng.shuffle(ids)
    chunks = []
    for p in range(0, len(ids), batch * 20):
        pool = sorted(
            ids[p : p + batch * 20], key=lambda j: max(len(w.ids) for w in examples[j].windows)
        )
        pack = []
        windows = 0
        for index in pool:
            n = len(examples[index].windows)
            if pack and (len(pack) == batch or windows + n > max_windows):
                chunks.append(pack)
                pack, windows = [], 0
            pack.append(index)
            windows += n
        if pack:
            chunks.append(pack)
    rng.shuffle(chunks)
    return chunks


def parts(rows, maximum):
    chunk, windows = [], 0
    for row in rows:
        n = len(row.windows)
        if chunk and windows + n > maximum:
            yield chunk
            chunk, windows = [], 0
        chunk.append(row)
        windows += n
    if chunk:
        yield chunk


def build(kind, from_config=False):
    path = snapshot(kind)
    tok = TransformersTokenizer(path)
    net = ExtractiveQA(HFEncoder(path, len(tok), from_config=from_config))
    if getattr(net.encoder.encoder, "pooler", None) is not None:
        net.encoder.encoder.pooler = None
    return tok, net


def softmax(z):
    peak = max(z.values())
    exps = {k: math.exp(max(-100.0, v - peak)) for k, v in z.items()}
    norm = sum(exps.values())
    return {k: x / norm for k, x in exps.items()}


def avg_log(rows):
    # Missing entries in the truncated top 20 receive a conservative log probability.
    floors = [math.log(max(1.0e-15, min(min(p.values()), math.exp(-8)))) for p in rows]
    weight = 1 / len(rows)
    return softmax(
        {
            key: sum(
                weight * (math.log(max(1.0e-15, p[key])) if key in p else floor)
                for p, floor in zip(rows, floors, strict=True)
            )
            for key in dict.fromkeys(t for p in rows for t in p)
        }
    )


def decode(joint, none, rows, starts, bias):
    vals, idx = joint.flatten(1).topk(min(20, joint.shape[1] * joint.shape[2]), dim=1)
    nv = none.detach().cpu().tolist()
    vals, idx = vals.cpu().tolist(), idx.cpu().tolist()
    for e, lo, hi in zip(rows, starts[:-1], starts[1:], strict=True):
        vis = {}
        for w in range(lo, hi):
            win = e.windows[w - lo]
            for z, ind in zip(vals[w], idx[w], strict=True):
                if z <= -1.0e4:
                    continue
                a, d = divmod(ind, joint.size(-1))
                mi, start, _ = win.metadata[a]
                mj, _, end = win.metadata[a + d]
                if mi == mj and mi >= 0 and end > start and not e.chat.messages[mi].seller:
                    key = (mi, start, end)
                    vis[key] = max(vis.get(key, -1.0e4), z)
        logits = {"NONE": max(nv[lo:hi]) + bias}
        for mi, start, end in sorted(vis, key=vis.get, reverse=True)[:20]:
            value = e.chat.messages[mi].text[start:end]
            logits[value] = max(logits.get(value, -1.0e4), vis[mi, start, end])
        yield softmax(logits)


@torch.inference_mode()
def score(net, rows, pad, micro=24, bias=-0.25):
    net.eval()
    result = [None] * len(rows)
    for indices in batches(rows, micro, 17, micro):
        block = [rows[i] for i in indices]
        ids, mask, owner, starts = collate(block, pad)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            joint, none = net(ids.cuda(), mask.cuda(), owner.cuda())
        for i, p in zip(indices, decode(joint, none, block, starts, bias), strict=True):
            result[i] = p
    return result


def vote(chats, weights, heldout=None):
    seed_all()
    families = []
    for kind, prefixes in [("modern", [f"bal{s}" for s in SEEDS]), ("large", ["rubert_large"])]:
        tok, net = build(kind, from_config=True)
        examples = [encode(c, tok) for c in chats]
        for prefix in prefixes:
            predictions = []
            for fold in range(5) if heldout is None else [heldout]:
                name = f"{prefix}_f{fold}"
                print(f"BERT {name}", flush=True)
                payload = torch.load(
                    weights / (name + ".pt"), map_location="cpu", mmap=True, weights_only=True
                )
                net.load_state_dict(payload["model"], strict=True)
                del payload
                net.cuda()
                predictions.append(score(net, examples, tok.pad_token_id))
            families.append([avg_log(ps) for ps in zip(*predictions, strict=True)])
        del net, examples
        gc.collect()
        torch.cuda.empty_cache()
    return [top(avg_log(ps)) for ps in zip(*families, strict=True)]
