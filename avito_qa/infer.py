"""Recompute the original seven Qwen distributions, then two selective views."""

import gc
from dataclasses import replace

import torch

from .bid_signals import bids
from .candidates import generate
from .dataset import load
from .ensemble import mix
from .policy import top
from .qwen import FOLDS, LIMITS, load_model, prompts, score
from .storage import file_hash, seed_all, write


def crop(c, dist):
    hints = bids(c)
    if len({h.text for h in hints}) == 1:
        turn = hints[-1].turn
    else:
        positive = {t: v for t, v in dist.items() if t != "NONE"}
        if not positive:
            return None
        proposal = top(positive)
        turn = next((x.message_id for x in reversed(generate(c)) if x.raw_text == proposal), None)
        if turn is None:
            return None
    return replace(c, messages=c.messages[max(0, turn - 2) : turn + 1], target=None)


def mean_folds(streams):
    if any(s.keys() != streams[0].keys() for s in streams):
        raise ValueError("Fold coverage differs")
    return {i: mix([s[i] for s in streams], "prob") for i in streams[0]}


def model_rows(chats, weights, heldout=None):
    seed_all()
    raw = [generate(c) for c in chats]
    indices = list(range(len(chats)))
    original = {}
    for family, n in FOLDS.items():
        scores = []
        for position, f in enumerate(range(n) if heldout is None else [heldout]):
            print(f"Base {family} fold {f}", flush=True)
            model = load_model(family, weights / f"{family}_f{f}")
            if position == 0:
                encoded = prompts(model[-1], chats, raw, indices, LIMITS[family])
            scores.append(score(model, encoded, indices))
            del model
            gc.collect()
            torch.cuda.empty_cache()
        original[family] = mean_folds(scores)

    small, large = original["4b"], original["8b"]
    uncertain = set()
    narrow = {}
    for i, c in enumerate(chats):
        a, b = small[i], large[i]
        if top(a) != top(b) or max(mix([a, b], "prob").values()) < 0.98:
            uncertain.add(i)
        p = mix([a, b])
        if top(p) == "NONE" and (bids(c) or p["NONE"] <= 0.96 or top(a) != top(b)):
            window = crop(c, p)
            if window is not None:
                narrow[i] = window
    narrow_ix = list(narrow)
    narrowed = {i: generate(c) for i, c in narrow.items()}
    extended, focused = {}, {}
    for family, n in FOLDS.items():
        contexts = []
        fragments = []
        for position, f in enumerate(range(n) if heldout is None else [heldout]):
            print(f"Extra views {family} fold {f}", flush=True)
            model = load_model(family, weights / f"{family}_f{f}")
            if position == 0:
                encoded = prompts(model[-1], chats, raw, indices, 3072)
                long_ix = [
                    i
                    for i in indices
                    if len(encoded[i][1]) > 1 and (len(encoded[i][0]) >= 768 or i in uncertain)
                ]
                if family == "8b":
                    lengths = {i: len(encoded[i][0]) for i in long_ix}
                short = (
                    prompts(model[-1], narrow, narrowed, narrow_ix, LIMITS[family])
                    if narrow_ix
                    else {}
                )
            contexts.append(score(model, encoded, long_ix, full=True))
            fragments.append(score(model, short, narrow_ix))
            del model
            gc.collect()
            torch.cuda.empty_cache()
        extended[family] = mean_folds(contexts)
        focused[family] = mean_folds(fragments)

    def fuse(d, i):
        if i not in d["8b"] or i not in d["4b"]:
            return None
        return mix([d["4b"][i], d["8b"][i]])

    rows = [
        {
            "chat_id": c.chat_id,
            "4b": small[i],
            "8b": large[i],
            "tokens": lengths.get(i, 0),
            "context": fuse(extended, i),
            "focus": fuse(focused, i),
        }
        for i, c in enumerate(chats)
    ]
    print(
        f"Scored {len(rows)} dialogues, {len(lengths)} extended, {len(narrow)} focused", flush=True
    )
    return rows


def predict(chats, weights, heldout=None):
    from .bert import vote

    rows = model_rows(chats, weights, heldout)
    gc.collect()
    torch.cuda.empty_cache()
    choices = vote(chats, weights, heldout)
    for row, answer in zip(rows, choices, strict=True):
        row["bert"] = answer
    return rows


def compute(test, weights, destination):
    rows = predict(load(test), weights)
    write(destination, {"version": 1, "sha256": file_hash(test), "rows": rows})
