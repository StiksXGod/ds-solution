"""Group repeated IDs, exact duplicates and highly similar chats before splitting."""

import hashlib
from collections import defaultdict

from .dataset import tokens


def exact_key(chat):
    digest = hashlib.sha256()
    for message in chat.messages:
        digest.update(repr((message.seller, message.text)).encode("utf-8", "surrogatepass"))
    return digest.digest()


def near_groups(chats):
    signatures = []
    bins = defaultdict(list)
    parent = list(range(len(chats)))
    ids = {}
    exact = {}
    links = []

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def join(left, right, reason):
        a, b = root(left), root(right)
        if a != b:
            parent[max(a, b)] = min(a, b)
            links.append((left, right, reason))

    for i, chat in enumerate(chats):
        key = exact_key(chat)
        if chat.chat_id in ids:
            join(i, ids[chat.chat_id], "id")
        ids.setdefault(chat.chat_id, i)
        if key in exact:
            join(i, exact[key], "exact")
        exact.setdefault(key, i)
        words = tuple(
            f"{int(msg.seller)}{word}" for msg in chat.messages for word in tokens(msg.text)
        )
        grams = set(zip(words, words[1:], words[2:]))
        signatures.append((words, grams))
        if len(words) >= 7:
            for gram in grams:
                bins[gram].append(i)

    for i, (words, grams) in enumerate(signatures):
        if len(words) < 7:
            continue
        rare = sorted(
            (gram for gram in grams if 1 < len(bins[gram]) <= 60), key=lambda g: (len(bins[g]), g)
        )[:12]
        for j in sorted({k for gram in rare for k in bins[gram] if k < i}):
            other, other_grams = signatures[j]
            if words == other or (
                min(len(words), len(other)) >= 12
                and len(grams & other_grams) / len(grams | other_grams) >= 0.86
            ):
                join(i, j, "near")
    return [root(i) for i in range(len(chats))], links
