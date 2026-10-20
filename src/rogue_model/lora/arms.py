"""Arms: configs/arms/<arm>.toml says what a model arm reads and how it trains, like a recipe says what the data is.

  task   "recipe" keeps the recipe's task; "none" serializes <NOTASK> whatever the recipe says (the task-blind arm)
  pairs  flip pairs from rogue_examples.pairs: "none"; "score" scores them as the auto-pairs test set and never trains
         on them; "train" also trains on the other folds' pairs and controls (task-swap, the design's CE-paired)
  model  q06b, q17b or q4b (rogue_model.lora.MODELS); the command line can override it
  [lora] rank, alpha and dropout on every linear layer (kind "lora")
  [train] learning rate (cosine decay after a linear warmup over a share of the steps), batch (the most texts in a
         training batch) and gradient accumulation, epochs, examples per fold (0 for all), checkpoint and
         dev-evaluation intervals in optimizer steps, dev examples for the curve, gradient checkpointing (kind "lora")
  [score] batch (the most texts in a scoring or dev-evaluation batch) and batch_tokens (the most tokens any batch,
         training ones too, pads to: count x longest, so long texts go through in smaller batches), max_tokens (the
         longest text a model reads; left out, the model's context window; a longer text is never cut: training skips
         its row, scoring leaves it unscored, and the experiment records how many), and how many rows of a set no fold
         covers (eval-only-fpr, the pool's dev and test rows) are scored, 0 for all
  [prompt] the instruct model's repository, pinned revision and fixed prompt (kind "prompted")

validate() refuses unknown keys, values of the wrong type or off a menu, and sections the kind does not use.
"""

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import rogue_examples
from rogue_model.lora import model_name

KINDS = ("lora", "prompted")
TASKS = ("recipe", "none")
PAIRS = ("none", "score", "train")


@dataclass(frozen=True)
class Lora:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05


@dataclass(frozen=True)
class Train:
    learning_rate: float = 2e-4
    warmup: float = 0.03  # share of the optimizer steps
    batch: int = 8
    accumulation: int = 8
    epochs: int = 1
    n_train: int = 0  # examples trained on per fold, sampled by a stable hash; 0 for all
    save_steps: int = 500  # optimizer steps between checkpoints
    eval_steps: int = 50  # optimizer steps between dev evaluations; every checkpoint is also one
    dev_max: int = 2000  # dev examples behind the curve
    gradient_checkpointing: bool = True


@dataclass(frozen=True)
class Score:
    batch: int = 16  # the most texts in a scoring or dev-evaluation batch; Train.batch caps a training batch
    # the most tokens any batch, training ones too, pads to (count x longest; a single text is always a batch): the old
    # training micro-batch envelope, Train.batch 8 x 4,096, which activations and gradients make the binding one; an arm
    # that trains nothing can take the old scoring envelope, 16 x 4,096 = 65,536
    batch_tokens: int = 32_768
    max_tokens: int | None = None  # rows with a longer text are skipped, never cut; None: the model's context window
    sample_max: int = 20_000  # rows scored from each set no fold covers; 0 for all


@dataclass(frozen=True)
class Prompt:
    repo: str = ""
    revision: str = ""  # a full commit sha; empty only for a local folder
    text: str = ""  # instructions placed before the serialized example


@dataclass(frozen=True)
class Arm:
    name: str
    kind: str = "lora"
    description: str = ""
    task: str = "recipe"
    pairs: str = "none"
    model: str = "q06b"
    lora: Lora = Lora()
    train: Train = Train()
    score: Score = Score()
    prompt: Prompt = Prompt()


SECTIONS: dict[str, Any] = {"lora": Lora, "train": Train, "score": Score, "prompt": Prompt}
USES = {"lora": ("lora", "train", "score"), "prompted": ("score", "prompt")}
TOP = {"kind": "lora", "description": "", "task": "recipe", "pairs": "none", "model": "q06b"}  # key -> default
WORDS = {bool: "true or false", int: "an integer", int | None: "an integer", float: "a number", str: "a string"}


def _fits(kind: Any, value: Any) -> bool:
    if kind is bool:
        return isinstance(value, bool)
    if kind in (int, int | None):  # TOML has no null; a None field is left out
        return isinstance(value, int) and not isinstance(value, bool)
    if kind is float:
        return isinstance(value, int | float) and not isinstance(value, bool)
    return isinstance(value, str)


def _section(cls: Any, table: Any, where: str, problems: list[str]) -> Any:
    if not isinstance(table, dict):
        problems.append(f"[{where}] must be a table")
        return cls()
    kinds = {f.name: f.type for f in fields(cls)}
    problems.extend(f"unknown key {where}.{key}" for key in sorted(set(table) - set(kinds)))
    values = {}
    for key, value in table.items():
        if key not in kinds:
            continue
        if _fits(kinds[key], value):
            values[key] = float(value) if kinds[key] is float else value
        else:
            problems.append(f"{where}.{key} must be {WORDS.get(kinds[key], 'a string')}, got {value!r}")
    return cls(**values)


def _check(arm: Arm) -> list[str]:
    problems = []
    if arm.kind not in KINDS:
        problems.append(f"kind must be one of {list(KINDS)}, got {arm.kind!r}")
    if arm.task not in TASKS:
        problems.append(f"task must be one of {list(TASKS)}, got {arm.task!r}")
    if arm.pairs not in PAIRS:
        problems.append(f"pairs must be one of {list(PAIRS)}, got {arm.pairs!r}")
    if arm.kind == "prompted" and arm.pairs == "train":
        problems.append("a prompted arm trains nothing, so pairs cannot be 'train'")
    try:
        model_name(arm.model)
    except ValueError as error:
        problems.append(str(error))
    train, score = arm.train, arm.score
    if arm.lora.r < 1 or arm.lora.alpha < 1 or not 0 <= arm.lora.dropout < 1:
        problems.append("lora.r and lora.alpha must be positive and lora.dropout in [0, 1)")
    if min(train.batch, train.accumulation, train.epochs, train.save_steps, train.eval_steps) < 1:
        problems.append("train.batch, accumulation, epochs, save_steps and eval_steps must be at least 1")
    if train.save_steps % train.eval_steps:
        problems.append("train.save_steps must be a multiple of train.eval_steps, so every checkpoint has a dev point")
    if train.learning_rate <= 0 or not 0 <= train.warmup < 1 or train.n_train < 0 or train.dev_max < 0:
        problems.append("train.learning_rate must be positive, warmup in [0, 1), n_train and dev_max not negative")
    if min(score.batch, score.batch_tokens) < 1 or score.sample_max < 0:
        problems.append("score.batch and score.batch_tokens must be at least 1, score.sample_max not negative")
    if score.max_tokens is not None and score.max_tokens < 16:
        problems.append("score.max_tokens must be at least 16")
    if arm.kind == "prompted" and not (arm.prompt.repo and arm.prompt.text):
        problems.append("a prompted arm needs [prompt] repo and text (and a pinned revision unless repo is a folder)")
    return problems


def validate(table: dict[str, Any]) -> Arm:
    """The arm a parsed TOML table describes; raises ValueError listing every problem found."""
    problems: list[str] = []
    problems.extend(f"unknown key {key}" for key in sorted(set(table) - {"name", *TOP, *SECTIONS}))
    name = table.get("name")
    if not isinstance(name, str) or not name:
        problems.append("an arm needs a name")
    top = {key: table.get(key, default) for key, default in TOP.items()}
    for key, value in top.items():
        if not isinstance(value, str):
            problems.append(f"{key} must be a string, got {value!r}")
    kind = str(top["kind"])
    for key in sorted(set(SECTIONS) & set(table) - set(USES.get(kind, SECTIONS))):
        problems.append(f"a {kind} arm takes no [{key}] section")
    sections = {key: _section(cls, table.get(key, {}), key, problems) for key, cls in SECTIONS.items()}
    arm = Arm(
        name=str(name),
        kind=kind,
        description=str(top["description"]),
        task=str(top["task"]),
        pairs=str(top["pairs"]),
        model=str(top["model"]),
        lora=sections["lora"],
        train=sections["train"],
        score=sections["score"],
        prompt=sections["prompt"],
    )
    problems.extend(_check(arm))
    if problems:
        raise ValueError(f"arm {name!r}: " + "; ".join(problems))
    return arm


def path(name: str) -> Path:
    return rogue_examples.CONFIG_DIR / "arms" / f"{name}.toml"


def load(name: str) -> Arm:
    file = path(name)
    if not file.exists():
        raise FileNotFoundError(f"no arm {file}")
    arm = validate(tomllib.loads(file.read_text(encoding="utf-8")))
    if arm.name != name:
        raise ValueError(f"{file} names itself {arm.name!r}")
    return arm
