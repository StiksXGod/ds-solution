"""Tokenize role-marked dialogues while preserving reversible message offsets."""

from dataclasses import dataclass

import torch

QUESTION = "Какую максимальную цену покупатель готов заплатить за товар или услугу?"
MARKERS = [
    "[BUYER]",
    "[SELLER]",
    *[f"[VERTICAL_{v}]" for v in ("GOODS", "TRANSPORT", "REALTY", "SERVICES")],
]


class TransformersTokenizer:
    def __init__(self, model):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True, local_files_only=True)
        if not self.tokenizer.is_fast:
            raise ValueError(f"{model} does not expose fast tokenizer offsets")
        self.tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})
        self.pad_token_id = self.tokenizer.pad_token_id

    def tokenize(self, text):
        enc = self.tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )
        return [
            (token, start, end)
            for token, (start, end) in zip(enc.input_ids, enc.offset_mapping, strict=True)
            if end > start
        ]

    def marker(self, word):
        return self.tokenizer.convert_tokens_to_ids(word)

    def wrap(self, ids):
        wrapped = self.tokenizer.build_inputs_with_special_tokens(ids)
        # Generic fast tokenizers can leave special tokens entirely to their Rust postprocessor.
        if wrapped == ids and self.tokenizer.num_special_tokens_to_add(pair=False) == 2:
            cls, sep = self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
            if cls is not None and sep is not None:
                return [cls, *ids, sep], 1
        if wrapped[1 : 1 + len(ids)] == ids:
            return wrapped, 1
        if wrapped[: len(ids)] == ids:
            return wrapped, 0
        raise ValueError("Unsupported tokenizer special token layout")

    def __len__(self):
        return len(self.tokenizer)


@dataclass
class Window:
    ids: list
    metadata: list
    buyer_owner: list


@dataclass
class Example:
    chat: object
    windows: list
    gold_spans: list


def encode(chat, tokenizer, max_length=512, max_answer=16):
    prefix = [tokenizer.marker(f"[VERTICAL_{chat.vertical.upper()}]")]
    prefix.extend(token for token, _, _ in tokenizer.tokenize(QUESTION))
    content = []
    for i, message in enumerate(chat.messages):
        marker = "[SELLER]" if message.seller else "[BUYER]"
        content.append((tokenizer.marker(marker), (-1, 0, 0)))
        pieces = tokenizer.tokenize(message.text)
        # Some byte-level tokenizers include leading whitespace in their offsets.
        for token, start, end in pieces:
            while start < end and message.text[start].isspace():
                start += 1
            if end > start:
                content.append((token, (i, start, end)))

    capacity = max_length - len(prefix) - 2
    if capacity <= max_answer:
        raise ValueError("max_length too short for question and answer span")
    stride = capacity - min(capacity // 3, 112)
    windows = []
    gold_spans = []
    for wi, left in enumerate(range(0, max(1, len(content)), stride)):
        chunk = content[left : left + capacity]
        ids, pad_left = tokenizer.wrap(prefix + [token for token, _ in chunk])
        meta = [(-1, 0, 0)] * (len(prefix) + pad_left) + [pos for _, pos in chunk]
        meta += [(-1, 0, 0)] * (len(ids) - len(meta))
        buyer_owner = [i if i >= 0 and not chat.messages[i].seller else -1 for i, _, _ in meta]
        windows.append(Window(ids, meta, buyer_owner))

        message_bounds = {}
        for j, (mi, a, b) in enumerate(meta):
            if mi >= 0:
                message_bounds.setdefault(mi, []).append((j, a, b))
        if chat.target not in (None, "NONE"):
            for mi, bounds in message_bounds.items():
                if chat.messages[mi].seller:
                    continue
                text = chat.messages[mi].text
                for k, (start_index, sa, _) in enumerate(bounds):
                    if text.startswith(chat.target, sa):
                        for end_index, _, eb in bounds[k : k + max_answer]:
                            if eb == sa + len(chat.target) and end_index - start_index < max_answer:
                                gold_spans.append((wi, start_index, end_index - start_index))
        if left + capacity >= len(content):
            break
    return Example(chat, windows, gold_spans)


def collate(examples, pad):
    starts = [0]
    for example in examples:
        starts.append(starts[-1] + len(example.windows))
    length = max(len(w.ids) for example in examples for w in example.windows)
    ids = torch.full((starts[-1], length), pad, dtype=torch.long)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    owner = torch.full_like(ids, -1)
    for begin, example in zip(starts[:-1], examples):
        for j, window in enumerate(example.windows, begin):
            n = len(window.ids)
            ids[j, :n] = torch.tensor(window.ids)
            mask[j, :n] = True
            owner[j, :n] = torch.tensor(window.buyer_owner)
    return ids, mask, owner, starts
