"""Small, portable files. Inference banks are private, just like their source data."""

import gzip
import hashlib
import json
import random
from pathlib import Path


def file_hash(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def digest(values):
    return hashlib.sha256(
        json.dumps(values, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def read(path):
    path = Path(path)
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with (gzip.open if path.suffix == ".gz" else open)(tmp, "wt", encoding="utf-8") as f:
        json.dump(
            obj, f, ensure_ascii=False, allow_nan=False, indent=None if path.suffix == ".gz" else 2
        )
    tmp.replace(path)


def seed_all(seed=42):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(3)


MODELS = {
    "4b": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
    "8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "modern": ("deepvk/RuModernBERT-base", "797f7ff2a4c6e873525e7c3f0a2afb5746bd226f"),
    "large": ("ai-forever/ruBert-large", "efdc76b4678bc5c9a51642a4a5364371a89cea96"),
}
SEEDS = (42, 123, 2026, 3407, 777)


def snapshot(key, download=False):
    from huggingface_hub import snapshot_download

    model, revision = MODELS[key]
    return snapshot_download(
        model,
        revision=revision,
        local_files_only=not download,
        allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors"]
        + (["pytorch_model.bin"] if key == "large" else []),
    )
