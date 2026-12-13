"""One constrained token per chat. No text generation or paid API calls."""

import random
import string

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .storage import digest, snapshot

QUESTION = "Какую максимальную цену покупатель готов заплатить за товар или услугу?"
LABELS = string.ascii_letters
LIMITS = {"4b": 1024, "8b": 768}
FOLDS = {"4b": 5, "8b": 2}


def load_model(family, adapter=None):
    cfg = dict(
        gradient_checkpointing=True,
        lora_rank=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules="all-linear",
    )
    directory = snapshot(family)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    tokens = [tokenizer.encode(label, add_special_tokens=False) for label in LABELS]
    if any(len(ids) != 1 for ids in tokens) or len({ids[0] for ids in tokens}) != len(LABELS):
        raise ValueError("Qwen candidate tokens must be independent")
    base = AutoModelForCausalLM.from_pretrained(
        directory,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    if adapter:
        model = PeftModel.from_pretrained(base, adapter, local_files_only=True)
    else:
        model = get_peft_model(
            base,
            LoraConfig(
                r=cfg["lora_rank"],
                lora_alpha=cfg["lora_alpha"],
                lora_dropout=cfg["lora_dropout"],
                target_modules=cfg["target_modules"],
                task_type="CAUSAL_LM",
            ),
        )
    model.cuda()
    if not adapter and cfg["gradient_checkpointing"]:
        base.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    weight = base.get_output_embeddings().weight[[ids[0] for ids in tokens]].detach()
    return model, base.model, weight, tokenizer


def candidates_for(chat, raw):
    # One option per exact string. Favor marked amounts if a dialogue exceeds the alphabet.
    ordered = sorted(
        raw, key=lambda x: (x.is_none, x.currency or x.scale > 1, x.position), reverse=True
    )
    options = list(dict.fromkeys(candidate.raw_text for candidate in ordered))[: len(LABELS)]
    random.Random(int(digest(chat.chat_id)[:16], 16)).shuffle(options)
    return options


def prompts(tokenizer, chats, candidates, indices, limit, salt=0):
    order = {}
    messages = []
    for i in indices:
        chat = chats[i]
        options = candidates_for(chat, candidates[i])
        if salt:
            random.Random(int(digest([salt, chat.chat_id])[:16], 16)).shuffle(options)
        order[i] = options
        dialogue = "\n".join(
            f"{'Продавец' if m.seller else 'Покупатель'}: {m.text}" for m in chat.messages
        )
        choices = "\n".join(f"{letter}. {text}" for letter, text in zip(LABELS, options))
        question = (
            f"{QUESTION}\nКатегория: {chat.vertical}\n{dialogue}\nВарианты:\n{choices}"
            "\nВыбери одно предложение покупателя или NONE. Ответь только буквой варианта."
        )
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        messages.append(rendered)
    encoded = tokenizer(messages, add_special_tokens=False, verbose=False).input_ids
    return {
        i: (ids if len(ids) <= limit else ids[:48] + ids[-(limit - 48) :], order[i])
        for i, ids in zip(indices, encoded, strict=True)
    }


def batches(indices, encoded, size, rng=None):
    ordered = list(indices)
    if rng is not None:
        rng.shuffle(ordered)
    blocks = []
    for offset in range(0, len(ordered), size * 24):
        group = sorted(ordered[offset : offset + size * 24], key=lambda i: len(encoded[i][0]))
        blocks.extend(group[start : start + size] for start in range(0, len(group), size))
    if rng is not None:
        rng.shuffle(blocks)
    return blocks


def model_logits(backbone, weight, tokenizer, encoded, block, chats=None):
    length = max(len(encoded[i][0]) for i in block)
    ids = torch.full((len(block), length), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    allowed = torch.zeros((len(block), len(LABELS)), dtype=torch.bool)
    gold = []
    for j, i in enumerate(block):
        tokens, options = encoded[i]
        ids[j, -len(tokens) :] = torch.tensor(tokens)
        mask[j, -len(tokens) :] = 1
        allowed[j, : len(options)] = True
        if chats is not None:
            gold.append(options.index(chats[i].target))
    ids, mask, allowed = ids.cuda(), mask.cuda(), allowed.cuda()
    position = (mask.cumsum(-1) - 1).clamp_min(0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = backbone(
            input_ids=ids, attention_mask=mask, position_ids=position, use_cache=False
        )
        logits = F.linear(hidden.last_hidden_state[:, -1], weight).float()
    logits = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
    return logits, gold


@torch.inference_mode()
def score(net, encoded, indices, full=False):
    model, backbone, weight, tok = net
    model.eval()
    distributions = {}
    partitions = (
        [(indices, 8)]
        if not full
        else [
            ([i for i in indices if len(encoded[i][0]) <= 1050], 8),
            ([i for i in indices if len(encoded[i][0]) > 1050], 2),
        ]
    )
    for take, size in partitions:
        for block in batches(take, encoded, size):
            logits, _ = model_logits(backbone, weight, tok, encoded, block)
            for i, probabilities in zip(block, logits.softmax(-1).cpu().tolist(), strict=True):
                keys = encoded[i][1]
                distributions[i] = dict(zip(keys, probabilities[: len(keys)], strict=True))
    return distributions
