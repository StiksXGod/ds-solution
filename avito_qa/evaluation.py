"""Recalculate matched outer-fold metrics. No gold labels are passed into predict()."""

from dataclasses import replace

from .dataset import load
from .ensemble import decide
from .extractive_f1 import evaluate_f1
from .policy import top
from .storage import file_hash, read, write


def summary(chats, rows):
    answers = [decide(c, r) for c, r in zip(chats, rows, strict=True)]
    return {
        name: evaluate_f1(chats, values)
        for name, values in {
            "bert": [r["bert"] for r in rows],
            "4b": [top(r["4b"]) for r in rows],
            "8b": [top(r["8b"]) for r in rows],
            "ensemble": [v[0] for v in answers],
            "final": [v[1] for v in answers],
        }.items()
    }


def evaluate(data, work):
    from .bootstrap import paired
    from .infer import predict
    from .splits import inner

    plan = read(work / "folds.json")
    source = read(work / "weights" / "source.json")
    if (
        source["smoke"]
        or source["split"] != plan["split_sha256"]
        or file_hash(data / "train.csv") != source["source"]
    ):
        raise ValueError("OOF requires the same training set, full models and folds")
    train = load(data / "train.csv")
    metrics = {}
    by_index = {}
    for f in (0, 1):
        chosen = [i for i, v in enumerate(plan["fold"]) if v == f]
        fit, dev = inner(train, plan, f)
        if {plan["group"][i] for i in chosen}.intersection(plan["group"][i] for i in fit + dev):
            raise ValueError("Held-out groups overlap")
        chats = [train[i] for i in chosen]
        inputs = [replace(c, target=None) for c in chats]
        rows = predict(inputs, work / "weights", heldout=f)
        write(work / f"held_{f}.json.gz", {"indices": chosen, "rows": rows})
        metrics[f"fold_{f}"] = summary(chats, rows)
        by_index.update(zip(chosen, rows, strict=True))
    indices = sorted(by_index)
    all_chats = [train[i] for i in indices]
    all_rows = [by_index[i] for i in indices]
    metrics["pooled_0_1"] = summary(all_chats, all_rows)
    decisions = [decide(c, r) for c, r in zip(all_chats, all_rows, strict=True)]
    metrics["final_vs_ensemble"] = paired(
        all_chats,
        [plan["group"][i] for i in indices],
        [d[0] for d in decisions],
        [d[1] for d in decisions],
    )
    metrics["changed"] = sum(x != y for x, y, _ in decisions)
    metrics["fixed"] = sum(
        x != y and y == c.target for c, (x, y, _) in zip(all_chats, decisions, strict=True)
    )
    metrics["lost"] = sum(
        x != y and x == c.target for c, (x, y, _) in zip(all_chats, decisions, strict=True)
    )
    write(work / "evaluation.json", metrics)
    return metrics
