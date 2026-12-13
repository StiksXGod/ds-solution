"""The winning decision rule. CPU replay uses only the standard library."""

import math
from collections import Counter

from .candidates import generate
from .dataset import load
from .policy import rescue, top
from .predict import save
from .storage import file_hash, read, write

REFERENCE = "e158c8b96ed74f557f890a26b6d02a6d493c0249db620785c1abb78a05cdc87d"


def mix(rows, method="logit"):
    """Pool folds arithmetically, pool families geometrically. Preserve exact strings."""
    if not rows or any(r.keys() != rows[0].keys() for r in rows):
        raise ValueError("Mismatched candidate sets")
    weight = 1 / len(rows)
    if method == "prob":
        return {key: sum(weight * r[key] for r in rows) for key in rows[0]}
    if method != "logit":
        raise ValueError(method)
    out = {
        key: math.exp(sum(weight * math.log(max(1.0e-15, r[key])) for r in rows)) for key in rows[0]
    }
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


def checked(chat, dist):
    if (
        "NONE" not in dist
        or any(not math.isfinite(x) or x < 0 for x in dist.values())
        or not math.isclose(sum(dist.values()), 1, abs_tol=1.0e-4)
    ):
        raise ValueError("Invalid probability distribution")
    texts = [txt for _, txt in chat.buyers]
    if any(not s or (s != "NONE" and not any(s in txt for txt in texts)) for s in dist):
        raise ValueError("Choice outside a buyer message")
    return dist


def decide(chat, row):
    if row["chat_id"] != chat.chat_id:
        raise ValueError("Score bank has a different test order")
    a, b = checked(chat, row["4b"]), checked(chat, row["8b"])
    original = mix([a, b])
    for key in ("context", "focus"):
        if row[key] is not None:
            checked(chat, row[key])
    answer, why = rescue(
        chat, original, a, b, row["bert"], row["context"], row["focus"], row["tokens"]
    )
    if answer not in original or answer not in {x.raw_text for x in generate(chat)}:
        raise ValueError("Unreachable answer")
    return top(original), answer, why


def replay(test, bank, out, strict=False):
    blob = read(bank)
    chats = load(test)
    if blob.get("version") != 1 or file_hash(test) != blob["sha256"]:
        raise ValueError("Test file differs from the score bank")
    result = []
    events = []
    for i, (chat, row) in enumerate(zip(chats, blob["rows"], strict=True)):
        old, new, why = decide(chat, row)
        result.append(new)
        if new != old:
            events.append(
                {
                    "index": i,
                    "chat_id": chat.chat_id,
                    "category": chat.vertical,
                    "from": old,
                    "to": new,
                    "rule": why,
                }
            )
    if not result:
        raise ValueError("Empty test file")
    save(out, chats, result)
    checksum = file_hash(out)
    info = {
        "rows": len(result),
        "prices": len(result) - result.count("NONE"),
        "changed": len(events),
        "by_rule": dict(Counter(ev["rule"] for ev in events)),
        "sha256": checksum,
        "reference_match": checksum == REFERENCE,
    }
    write(out.with_suffix(".audit.json"), {**info, "events": events})
    if strict and not info["reference_match"]:
        raise ValueError(f"Different submission hash: {checksum}")
    return info
