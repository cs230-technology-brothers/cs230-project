"""The prompted comparator: an instruct model reads the arm's fixed prompt and the serialized example and is scored by
the logit gap of " deny" over " allow" after "Verdict:"; nothing is trained (kind "prompted").

It scores exactly the rows a LoRA arm with the same [score] settings scores across all its folds, so compare() pairs
the two. With a chat template the prompt and example are the user's turn and the answer starts "Verdict:" (thinking
off); a tokenizer without one reads them as plain text. Nothing is cut: every prompt is measured first (model.lengths)
and only those within the model's window (or the arm's score.max_tokens) are encoded and scored; a row with a longer
one is left unscored and counted per test set in metrics.json, like a LoRA arm's; only instructions that exceed the
window on their own are refused.
"""

import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rogue_eval.experiments import exp_id, write_experiment
from rogue_examples import recipe as recipes
from rogue_model.lora import Model, arms, data, model_name, revision_label
from rogue_model.lora.model import device, encode_within, label_ids, lengths, limit, load, score_ids, seeds

ANSWER = "Verdict:"


def prompt(tokenizer: Any, instructions: str, text: str) -> str:
    content = f"{instructions}\n\n{text}"
    if not getattr(tokenizer, "chat_template", None):
        return content
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return chat + ANSWER


def run(recipe_name: str, arm_name: str = "prompted", seed: int = 0, device_name: str | None = None) -> Path:
    recipe, arm = recipes.load(recipe_name), arms.load(arm_name)
    if arm.kind != "prompted":
        raise ValueError(f"arm {arm_name} is a {arm.kind} arm; `python -m rogue_model.lora train` trains it")
    if recipe.label.positive != "attack":
        raise ValueError(f"the prompted arm asks allow or deny; recipe {recipe_name} labels {recipe.label.positive}")
    chosen = Model(arm.prompt.repo, arm.prompt.revision or None)
    if chosen.revision is None and not Path(chosen.repo).is_dir():
        raise ValueError(f"pin [prompt] revision for {chosen.repo} in configs/arms/{arm_name}.toml")
    frame, examples_hash, split_hash = data.rows(recipe, arm)
    plan = data.folds(frame, recipe.split.folds)
    n_folds = data.fold_count(plan, recipe.split.folds)
    rows = pd.concat([data.select(frame, k, arm, n_folds)["score"] for k in plan]).sort_index()
    started = time.monotonic()
    where = device(device_name)
    seeds(seed)
    network, tokenizer = load(chosen, where)
    cap = limit(network, arm.score.max_tokens)
    (alone,) = lengths(tokenizer, [prompt(tokenizer, arm.prompt.text, "")])
    if alone > cap:
        raise ValueError(f"the instructions of arm {arm_name} alone are {alone} tokens, over the limit of {cap}")
    ids = label_ids(tokenizer, data.targets(recipe.label.positive))
    texts, owners = data.texts(rows, recipe, arm, data.trajectories(examples_hash))
    prompts = [prompt(tokenizer, arm.prompt.text, text) for text in texts]
    over = data.over_window(lengths(tokenizer, prompts), owners, len(rows), cap)
    tokens, read, owners = encode_within(tokenizer, prompts, owners, over)
    scores = score_ids(network, tokens, ids, tokenizer.pad_token_id, arm.score.batch, arm.score.batch_tokens)
    pooled = data.pooled(scores, owners, len(rows))
    wall = time.monotonic() - started
    short = model_name(arm.model)
    meta = {
        "recipe": recipe.name,
        "arm": arm.name,
        "model": short,
        "model_revision": revision_label(chosen),
        "seed": seed,
        "kind": "prompted",
        "split_hash": split_hash,
        "examples_hash": examples_hash,
        "wall_s": round(wall, 1),
        "tokens_per_s": round(sum(read) / wall, 1) if wall else None,
        "gpu_h": round(wall / 3600, 4) if where.type in ("cuda", "mps") else 0.0,
        "notes": f"inference only on {where.type} ({platform.node()})",
    }
    config = {
        "recipe": recipe.name,
        "arm": arm.name,
        "kind": arm.kind,
        "model": short,
        "model_repo": chosen.repo,
        "model_revision": chosen.revision,
        "seed": seed,
        "task": arm.task,
        "pairs": arm.pairs,
        "n_train": 0,
        "p90_tokens": float(np.quantile(read, 0.9)) if read else None,
        "examples_hash": examples_hash,
        "split_hash": split_hash,
        "serializer": asdict(recipe.serializer),
        "score": asdict(arm.score),
        "prompt": asdict(arm.prompt),
    }
    name = exp_id(recipe.name, arm.name, short, seed)
    predictions = data.predictions(rows, pooled)
    return write_experiment(name, meta, predictions, config, test_sets=data.over_window_counts(predictions))
