"""The torch side every command shares: device and dtype, seeds, loading a pinned model and its tokenizer, the two
label tokens, tokenizing (whole, never cut), the limit on a text's length and encoding only the rows within it,
batches by length under a token budget, and the head that reads only the two label logits at the last position.

The head runs the decoder, takes the hidden state at each text's last token (padding is on the right) and multiplies
it by the output layer's rows for the two label tokens only, so neither the loss nor the score ever touches another
logit: score = logit(deny) - logit(allow). bf16 on CUDA; fp32 on MPS and CPU; the two label logits are fp32
everywhere.

A batch pads every text to its longest, so batches() groups texts by length and keeps count x longest within the
arm's score.batch_tokens (score.batch the count ceiling when scoring or evaluating the dev set, train.batch when
training): without the budget, sixteen texts near the 32,768-token window would go through one forward pass together.
A single text always forms a batch, however long.
"""

import os
import random
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import torch
from torch.nn import functional
from transformers import AutoModelForCausalLM, AutoTokenizer

from rogue_model.lora import Model

DEVICE_ENV = "ROGUE_DEVICE"  # cpu, mps or cuda; default the best available


def device(name: str | None = None) -> torch.device:
    """The device asked for (or in ROGUE_DEVICE), else CUDA, then MPS, then CPU."""
    wanted = name or os.environ.get(DEVICE_ENV)
    if wanted:
        return torch.device(wanted)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def dtype(where: torch.device) -> torch.dtype:
    return torch.bfloat16 if where.type == "cuda" else torch.float32


def seeds(seed: int, data_seed: int | None = None) -> int:
    """Seed Python, numpy and torch with the model seed; returns the data-order seed (the model seed by default),
    which the trainer's sampler uses on its own so the data order can vary without the initialisation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed if data_seed is None else data_seed


def load(model: Model, where: torch.device) -> tuple[Any, Any]:
    """The pinned model in the device's dtype and its tokenizer, set to pad on the right."""
    network: Any = AutoModelForCausalLM.from_pretrained(model.repo, revision=model.revision, dtype=dtype(where))
    tokenizer: Any = AutoTokenizer.from_pretrained(model.repo, revision=model.revision)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return network.to(where), tokenizer


def window(network: Any) -> int:
    """The model's context window in tokens, from its config."""
    return int(network.config.max_position_embeddings)


def limit(network: Any, max_tokens: int | None) -> int:
    """The longest text the model reads: its window, lowered to the arm's score.max_tokens when one is set."""
    return min(max_tokens, window(network)) if max_tokens else window(network)


def label_ids(tokenizer: Any, targets: tuple[str, str]) -> tuple[int, int]:
    """The token ids of the two targets (label 0, label 1); each must be exactly one token."""
    ids = []
    for text in targets:
        found = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(found) != 1:
            raise ValueError(f"target {text!r} is {len(found)} tokens for this tokenizer; a label must be one token")
        ids.append(found[0])
    if ids[0] == ids[1]:
        raise ValueError(f"targets {targets} map to the same token")
    return ids[0], ids[1]


def _tokenized(tokenizer: Any, texts: Sequence[str], chunk: int) -> Iterator[list[int]]:
    """The token ids of each text in turn, tokenized a chunk at a time, without special tokens."""
    for start in range(0, len(texts), chunk):
        yield from tokenizer(list(texts[start : start + chunk]), add_special_tokens=False)["input_ids"]


def lengths(tokenizer: Any, texts: Sequence[str], chunk: int = 1000) -> list[int]:
    """Each text's length in tokens, keeping no ids: the check for texts longer than the window before any are
    encoded."""
    return [len(found) for found in _tokenized(tokenizer, texts, chunk)]


def encode(tokenizer: Any, texts: Sequence[str], chunk: int = 1000) -> tuple[list[list[int]], list[int]]:
    """Token ids per text, whole, and each text's length; nothing is ever cut."""
    ids = [list(found) for found in _tokenized(tokenizer, texts, chunk)]
    return ids, [len(item) for item in ids]


def encode_within(
    tokenizer: Any, texts: Sequence[str], owners: np.ndarray, over: np.ndarray
) -> tuple[list[list[int]], list[int], np.ndarray]:
    """Token ids and lengths of the texts whose row is within the window (`over` marks the rows that are not, as
    data.over_window finds them from lengths()), and those texts' owners; a row over the window is never encoded."""
    kept = ~over[owners]
    ids, found = encode(tokenizer, [text for text, ok in zip(texts, kept, strict=True) if ok])
    return ids, found, owners[kept]


def collate(items: list[dict[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    """A batch padded on the right: input_ids, attention_mask and, when the items carry them, labels."""
    width = max(len(item["input_ids"]) for item in items)
    input_ids = torch.full((len(items), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(items), width), dtype=torch.long)
    for row, item in enumerate(items):
        n = len(item["input_ids"])
        input_ids[row, :n] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[row, :n] = 1
    batch = {"input_ids": input_ids, "attention_mask": attention_mask}
    if "labels" in items[0]:
        batch["labels"] = torch.tensor([item["labels"] for item in items], dtype=torch.long)
    return batch


def _parts(network: Any) -> tuple[Any, Any]:
    """The decoder and the output layer of a causal LM, through a PEFT wrapper when there is one."""
    base = network.get_base_model() if hasattr(network, "get_base_model") else network
    return base.model, base.lm_head


def head_logits(network: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor, ids: tuple[int, int]) -> Any:
    """The (label 0, label 1) logits at each text's last token: [batch, 2]. The two-row product runs in fp32 outside
    any autocast, so bf16 on CUDA does not round the logits (steps of 0.125 near 30) and tie the scores."""
    decoder, head = _parts(network)
    hidden = decoder(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    last = attention_mask.sum(dim=1) - 1
    picked = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
    rows = list(ids)
    with torch.autocast(picked.device.type, enabled=False):
        logits = picked.float() @ head.weight[rows].float().T
        if getattr(head, "bias", None) is not None:
            logits = logits + head.bias[rows].float()
    return logits


def loss(logits: Any, labels: torch.Tensor, items: int | None = None) -> Any:
    """Cross-entropy over the two label logits: the batch mean, or the sum divided by `items` (the texts of a whole
    accumulation window, so each weighs the same whatever the size of its batch)."""
    if items is None:
        return functional.cross_entropy(logits, labels)
    return functional.cross_entropy(logits, labels, reduction="sum") / items


def score(logits: Any) -> Any:
    """logit(label 1) - logit(label 0): higher means deny (or ai)."""
    return logits[:, 1] - logits[:, 0]


def batches(lengths: Sequence[int], batch: int, batch_tokens: int) -> list[list[int]]:
    """The texts' positions grouped into batches by length: at most `batch` texts each and count x longest at most
    batch_tokens, the longest texts last; a single text always forms a batch."""
    out: list[list[int]] = []
    current: list[int] = []
    for i in np.argsort(lengths, kind="stable"):
        if current and (len(current) == batch or (len(current) + 1) * lengths[i] > batch_tokens):
            out.append(current)
            current = []
        current.append(int(i))
    if current:
        out.append(current)
    return out


@torch.no_grad()
def score_ids(
    network: Any, ids: list[list[int]], label: tuple[int, int], pad_id: int, batch: int, batch_tokens: int
) -> np.ndarray:
    """Scores for tokenized texts, batched by length within the token budget (batches()); in the input order."""
    network.eval()
    where = next(network.parameters()).device
    out = np.empty(len(ids), dtype=float)
    for picked in batches([len(item) for item in ids], batch, batch_tokens):
        inputs = collate([{"input_ids": ids[i]} for i in picked], pad_id)
        with torch.autocast(where.type, dtype=torch.bfloat16, enabled=where.type == "cuda"):
            logits = head_logits(network, inputs["input_ids"].to(where), inputs["attention_mask"].to(where), label)
        out[picked] = score(logits).cpu().numpy()
    return out
