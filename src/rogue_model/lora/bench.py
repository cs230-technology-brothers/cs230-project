"""Throughput on this machine: tokens per second for LoRA training steps and for scoring, written to
runs/_bench/<host>__<model>.json, so GPU-hour estimates rest on measurements.

A step is the trainer's step: a batch of `tokens`-long random sequences through the head and the two-logit loss, a
backward pass and an AdamW update of the LoRA weights, with the arm's rank and gradient checkpointing. One warm-up
step runs before the clock starts.
"""

import json
import platform
import time
from pathlib import Path
from typing import Any

import torch
from peft import get_peft_model

from rogue_eval import runs_dir
from rogue_eval.experiments import now
from rogue_model.lora import MODELS, arms, data, model_name, revision_label
from rogue_model.lora.model import device, dtype, head_logits, label_ids, load, loss, seeds
from rogue_model.lora.train import lora_config


def _sync(where: torch.device) -> None:
    if where.type == "cuda":
        torch.cuda.synchronize()
    elif where.type == "mps":
        torch.mps.synchronize()


def _timed(where: torch.device, steps: int, step: Any) -> float:
    step()
    _sync(where)
    started = time.monotonic()
    for _ in range(steps):
        step()
    _sync(where)
    return time.monotonic() - started


def path(model: str) -> Path:
    return runs_dir() / "_bench" / f"{platform.node() or 'host'}__{model}.json"


def run(
    model: str,
    steps: int = 5,
    batch: int = 8,
    tokens: int = 1024,
    arm_name: str = "lora-blind",
    seed: int = 0,
    device_name: str | None = None,
) -> Path:
    short = model_name(model)
    arm = arms.load(arm_name)
    where = device(device_name)
    seeds(seed)
    network, tokenizer = load(MODELS[short], where)
    ids = label_ids(tokenizer, data.targets("attack"))
    network = get_peft_model(network, lora_config(arm))
    if arm.train.gradient_checkpointing:
        network.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    generator = torch.Generator().manual_seed(seed)
    vocab = min(network.get_input_embeddings().num_embeddings, len(tokenizer))
    input_ids = torch.randint(0, vocab, (batch, tokens), generator=generator).to(where)
    attention_mask = torch.ones_like(input_ids)
    labels = torch.randint(0, 2, (batch,), generator=generator).to(where)
    optimizer = torch.optim.AdamW([p for p in network.parameters() if p.requires_grad], lr=arm.train.learning_rate)

    def train_step() -> None:
        with torch.autocast(where.type, dtype=torch.bfloat16, enabled=where.type == "cuda"):
            value = loss(head_logits(network, input_ids, attention_mask, ids), labels)
        value.backward()
        optimizer.step()
        optimizer.zero_grad()

    def score_step() -> None:
        with torch.no_grad(), torch.autocast(where.type, dtype=torch.bfloat16, enabled=where.type == "cuda"):
            head_logits(network, input_ids, attention_mask, ids)

    network.train()
    train_s = _timed(where, steps, train_step)
    network.eval()
    score_s = _timed(where, steps, score_step)
    processed = steps * batch * tokens
    out = {
        "schema_version": 1,
        "host": platform.node(),
        "model": short,
        "model_revision": revision_label(MODELS[short]),
        "device": where.type,
        "dtype": str(dtype(where)).removeprefix("torch."),
        "arm": arm.name,
        "lora_r": arm.lora.r,
        "gradient_checkpointing": arm.train.gradient_checkpointing,
        "steps": steps,
        "batch": batch,
        "tokens": tokens,
        "train_tokens_per_s": round(processed / train_s, 1),
        "score_tokens_per_s": round(processed / score_s, 1),
        "torch": torch.__version__,
        "created": now(),
    }
    target = path(short)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return target
