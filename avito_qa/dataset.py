"""Read the challenge files without changing text, targets, or row order."""

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Message:
    seller: bool
    text: str


@dataclass(frozen=True, slots=True)
class Chat:
    chat_id: str
    vertical: str
    messages: tuple[Message, ...]
    target: str | None = None

    @property
    def buyers(self):
        return ((i, message.text) for i, message in enumerate(self.messages) if not message.seller)


def load(path):
    chats = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"chat_id", "vertical", "payload"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: missing required columns")
        for row in reader:
            try:
                payload = json.loads(row["payload"])
                if not isinstance(payload, list) or not all(
                    type(item["side"]) is bool and isinstance(item["text"], str) for item in payload
                ):
                    raise ValueError("invalid payload schema")
                target = row.get("target", row.get("target_price"))
                if not row["chat_id"] or not row["vertical"] or target == "":
                    raise ValueError("empty required column")
                messages = tuple(Message(item["side"], item["text"]) for item in payload)
                chats.append(Chat(row["chat_id"], row["vertical"], messages, target))
            except (TypeError, KeyError, ValueError) as error:
                raise ValueError(f"{path}:{reader.line_num}: {error}") from error
    return chats


WORD = re.compile(r"[\w]+(?:[.,]\d+)?", re.UNICODE)


def tokens(text):
    return WORD.findall(text.lower().replace("ё", "е"))
