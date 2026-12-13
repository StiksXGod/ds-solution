"""Form a connected component before assigning any train/validation folds."""

import json
from hashlib import sha256

from .dataset import load, tokens
from .groups import near_groups
from .storage import file_hash, write


def partition(train, val):
    from sklearn.model_selection import StratifiedGroupKFold

    chats = train + val
    initial, _ = near_groups(chats)
    parent = list(range(len(chats)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def link(i, j):
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)

    seen = {}
    for i, c in enumerate(chats):
        link(i, initial[i])
        key = tuple((m.seller, t) for m in c.messages for t in tokens(m.text))
        if key:
            link(i, seen.setdefault(key, i))
    groups = [find(i) for i in range(len(train))]
    blocked = {find(i) for i in range(len(train), len(chats))}
    usable = [i for i, g in enumerate(groups) if g not in blocked]
    folds = [-1] * len(train)
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for f, (_, test_ids) in enumerate(
        split.split(usable, strata(train, usable), [groups[i] for i in usable])
    ):
        for j in test_ids:
            folds[usable[j]] = f
    for f in range(5):
        allowed = {g for g, v in zip(groups, folds, strict=True) if v == f}
        others = {g for g, v in zip(groups, folds, strict=True) if v != f}
        if not allowed or allowed.intersection(others | blocked):
            raise ValueError("Invalid group split")
    return folds, groups


def strata(chats, ix):
    return [chats[i].vertical + str(chats[i].target != "NONE") for i in ix]


def inner(chats, plan, f):
    from sklearn.model_selection import StratifiedGroupKFold

    ix = [i for i, v in enumerate(plan["fold"]) if v >= 0 and v != f]
    groups = [plan["group"][i] for i in ix]
    cv = StratifiedGroupKFold(10, shuffle=True, random_state=42)
    fit, dev = next(cv.split(ix, strata(chats, ix), groups))
    if {groups[j] for j in fit} & {groups[j] for j in dev}:
        raise ValueError("Inner split shares a group")
    return [ix[j] for j in fit], [ix[j] for j in dev]


def prepare(data, work):
    train, val = load(data / "train.csv"), load(data / "val.csv")
    if not train or not val or any(c.target is None for c in train + val):
        raise ValueError("train.csv and val.csv need targets")
    folds, groups = partition(train, val)
    signature = sha256(json.dumps([folds, groups], separators=(",", ":")).encode()).hexdigest()
    info = {
        "fold": folds,
        "group": groups,
        "split_sha256": signature,
        "train_sha256": file_hash(data / "train.csv"),
        "val_sha256": file_hash(data / "val.csv"),
    }
    write(work / "folds.json", info)
    print("Outer folds", [folds.count(f) for f in range(5)], "excluded", folds.count(-1), signature)
    return info
