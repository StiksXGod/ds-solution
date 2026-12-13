"""Save and validate official extractive CSVs."""

import csv
from pathlib import Path


def validate(path, chats):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["chat_id", "target_price"]:
            raise ValueError(f"{path}: wrong header {reader.fieldnames}")
        rows = list(reader)
    if any(set(row) != {"chat_id", "target_price"} for row in rows):
        raise ValueError(f"{path}: wrong number of columns")
    if [r["chat_id"] for r in rows] != [c.chat_id for c in chats]:
        raise ValueError(f"{path}: wrong row count or chat_id order")
    if len(set(r["chat_id"] for r in rows)) != len(rows):
        raise ValueError(f"{path}: duplicate identifiers")
    for chat, item in zip(chats, rows, strict=True):
        target = item["target_price"]
        if not target or (target != "NONE" and not any(target in text for _, text in chat.buyers)):
            raise ValueError(f"{path}: non-extractive prediction for {chat.chat_id}")
    return len(rows)


def save(path, chats, targets):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("chat_id", "target_price"))
        writer.writerows((c.chat_id, p) for c, p in zip(chats, targets, strict=True))
    validate(temporary, chats)
    temporary.replace(path)
