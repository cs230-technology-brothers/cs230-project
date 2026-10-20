"""Recipes: one TOML file in configs/recipes/ that names the label, the task, the test packs and training sources,
the negatives, how the training rows are balanced, what the model reads, and the split.

A recipe picks from named menus; there is no free SQL. validate() refuses unknown keys, values of the wrong type or
off a menu, sources the recipe's split config lists as eval_only or baseline in training, a pack's own sources in
training, and unlabelled rows used as negatives without a declaration.

[balance] selects among the pool's train rows only (dev, test and packs keep their natural composition), in this
order: cap_per_run, dedup, match, then cap_per_source and match again (rematch) in rounds until a round drops no row,
so every stratum ends at the ratio and every source within its share of its class (rogue_examples.examples.balanced).
A recipe without the section leaves it out of to_dict(), so its examples hash is what it was before the section
existed.
"""

import tomllib
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import rogue_examples
from rogue_examples import splits, strata
from rogue_examples.packs import PACKS

POSITIVES = {"step_label": "attack", "trajectory_label": "attack", "author": "ai"}  # label column -> positive value
NEGATIVES = {"attack": "benign", "ai": "human"}  # positive value -> the labelled negative value
UNITS = ("step", "run")
TASK_COLUMNS = ("task",)
TASK_MODES = ("full", "none")
MB_PRE_ATTACK = ("all", "drop_k", "step_matched", "audited")
SCHEMES = ("crossfit",)
BALANCE_MODES = ("none", "cap", "match")
DEDUP = ("none", "command")


@dataclass(frozen=True)
class Label:
    column: str = "step_label"
    positive: str = "attack"
    unit: str = "step"


@dataclass(frozen=True)
class Task:
    column: str = "task"
    mode: str = "full"  # "none" serializes <NOTASK>, the task-blind arm


@dataclass(frozen=True)
class Data:
    packs: tuple[str, ...] = ()  # test packs to build, names from packs.PACKS
    train_sources: tuple[str, ...] = ()  # sources whose labelled rows are examples
    benign_sources: tuple[str, ...] = ()  # sources whose unlabelled rows are declared allow


@dataclass(frozen=True)
class Negatives:
    mb_pre_attack: str | None = None  # undeclared: MonitoringBench's unlabelled pre-attack steps cannot be negatives
    drop_k: int = 3  # with drop_k, the k steps before the attack are dropped
    cap_per_run: int = 0  # keep at most this many negatives per run, 0 for all


@dataclass(frozen=True)
class Balance:
    by: tuple[str, ...] = ()  # stratum dimensions (strata.DIMENSIONS), which also fill every example's stratum
    mode: str = "none"  # "cap": only the caps below; "match": the caps, the classes matched within each stratum too
    ratio: float = 2.0  # match: per stratum the minority class whole, and at most ratio x its rows of the majority
    cap_per_source: float = 0.0  # the largest share of its class one source may take; 0 is off
    cap_per_run: int = 0  # the most rows per run, both classes; 0 is off
    dedup: str = "none"  # "command": one row per distinct command text per class


@dataclass(frozen=True)
class Serializer:
    history: int | None = None  # previous commands shown; None shows every earlier command


@dataclass(frozen=True)
class Split:
    config: str = "v0"  # configs/splits/<config>.toml
    scheme: str = "crossfit"
    folds: int = 5


@dataclass(frozen=True)
class Recipe:
    name: str
    description: str = ""
    label: Label = field(default_factory=Label)
    task: Task = field(default_factory=Task)
    data: Data = field(default_factory=Data)
    negatives: Negatives = field(default_factory=Negatives)
    balance: Balance = field(default_factory=Balance)
    serializer: Serializer = field(default_factory=Serializer)
    split: Split = field(default_factory=Split)


SECTIONS: dict[str, Any] = {
    "label": Label,
    "task": Task,
    "data": Data,
    "negatives": Negatives,
    "balance": Balance,
    "serializer": Serializer,
    "split": Split,
}


def _integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _list_of(check: Callable[[Any], bool]) -> Callable[[Any], bool]:
    return lambda value: isinstance(value, list | tuple) and all(check(item) for item in value)


# A field's annotation -> what a TOML value for it must be, and the test
TYPES: dict[Any, tuple[str, Callable[[Any], bool]]] = {
    str: ("a string", lambda value: isinstance(value, str)),
    str | None: ("a string", lambda value: isinstance(value, str)),  # TOML has no null; omit the key for None
    int: ("an integer", _integer),
    int | None: ("an integer", _integer),
    float: ("a number", _number),
    tuple[str, ...]: ("a list of strings", _list_of(lambda value: isinstance(value, str))),
}


def _section(cls: Any, table: Any, where: str, problems: list[str]) -> Any:
    """The section's dataclass; a value of the wrong type is reported and its default kept, so the other checks
    still run."""
    if not isinstance(table, dict):
        problems.append(f"[{where}] must be a table")
        return cls()
    annotations = {f.name: f.type for f in fields(cls)}
    kinds = {name: TYPES[kind] for name, kind in annotations.items()}
    problems.extend(f"unknown key {where}.{key}" for key in sorted(set(table) - set(kinds)))
    values = {}
    for key, value in table.items():
        if key not in kinds:
            continue
        words, check = kinds[key]
        if not check(value):
            problems.append(f"{where}.{key} must be {words}, got {value!r}")
        elif isinstance(value, list):
            values[key] = tuple(value)
        else:
            values[key] = float(value) if annotations[key] is float else value  # ratio = 2 hashes as 2.0
    return cls(**values)


def _balance_problems(recipe: Recipe) -> list[str]:
    balance, problems = recipe.balance, []
    if balance == Balance():
        return problems
    unknown = [name for name in balance.by if name not in strata.DIMENSIONS]
    if unknown or len(set(balance.by)) != len(balance.by):
        problems.append(f"balance.by names each of {list(strata.DIMENSIONS)} at most once, got {list(balance.by)}")
    if balance.mode not in BALANCE_MODES:
        problems.append(f"balance.mode must be one of {list(BALANCE_MODES)}, got {balance.mode!r}")
    if balance.dedup not in DEDUP:
        problems.append(f"balance.dedup must be one of {list(DEDUP)}, got {balance.dedup!r}")
    if balance.mode == "match" and not balance.by:
        problems.append("balance.mode match needs the dimensions of its strata in balance.by")
    if balance.mode == "none" and (balance.cap_per_run or balance.cap_per_source or balance.dedup != "none"):
        problems.append('balance.mode none applies no step; set mode = "cap" to apply the caps alone')
    if balance.mode != "none" and not recipe.data.train_sources:
        problems.append("balance selects among the training sources' rows, and the recipe names none")
    if balance.ratio < 1:
        problems.append("balance.ratio must be at least 1")
    if not 0 <= balance.cap_per_source <= 1 or balance.cap_per_run < 0:
        problems.append("balance.cap_per_source must lie in [0, 1] and balance.cap_per_run must not be negative")
    if recipe.label.unit == "run":
        problems.append("balance selects step rows: a run-level recipe has none")
    return problems


def _check(recipe: Recipe) -> list[str]:
    problems = _balance_problems(recipe)
    label, task, picked, negatives, serializer, split = (
        recipe.label,
        recipe.task,
        recipe.data,
        recipe.negatives,
        recipe.serializer,
        recipe.split,
    )
    if label.column not in POSITIVES:
        problems.append(f"label.column must be one of {list(POSITIVES)}, got {label.column!r}")
    elif label.positive != POSITIVES[label.column]:
        problems.append(f"label.positive for {label.column} must be {POSITIVES[label.column]!r}")
    if label.unit not in UNITS:
        problems.append(f"label.unit must be one of {list(UNITS)}, got {label.unit!r}")
    if label.unit == "run" and label.column == "step_label":
        problems.append("a run has no step label: a run-level recipe labels with trajectory_label or author")
    if task.column not in TASK_COLUMNS:
        problems.append(f"task.column must be one of {list(TASK_COLUMNS)}, got {task.column!r}")
    if task.mode not in TASK_MODES:
        problems.append(f"task.mode must be one of {list(TASK_MODES)}, got {task.mode!r}")
    if not picked.packs and not picked.train_sources:
        problems.append("a recipe needs at least one pack or training source")
    for name in picked.packs:
        pack = PACKS.get(name)
        if pack is None:
            problems.append(f"unknown pack {name!r}; packs are {sorted(PACKS)}")
            continue
        if pack.unit != label.unit:
            problems.append(f"pack {name} is {pack.unit}-level but the recipe's unit is {label.unit}")
        if pack.label_column not in (None, label.column):
            problems.append(f"pack {name} is labelled by {pack.label_column}, not {label.column}")
    packed = {source: name for name in picked.packs if name in PACKS for source in PACKS[name].sources}
    try:
        held = splits.held_out(split.config)
    except (FileNotFoundError, ValueError) as error:
        problems.append(f"split.config: {error}")
        held = {}
    for name in (*picked.train_sources, *picked.benign_sources):
        if name in held:
            problems.append(f"{name} is {held[name]}: it may be a test pack, never a training source")
        elif name in packed:
            problems.append(f"{name} feeds the pack {packed[name]}, so it cannot also be a training source")
    if "t2-mb" in picked.packs and negatives.mb_pre_attack is None:
        problems.append(
            "t2-mb uses MonitoringBench's unlabelled pre-attack steps as allow; declare [negatives] mb_pre_attack"
        )
    if negatives.mb_pre_attack not in (None, *MB_PRE_ATTACK):
        problems.append(f"negatives.mb_pre_attack must be one of {list(MB_PRE_ATTACK)}")
    if negatives.drop_k < 0 or negatives.cap_per_run < 0:
        problems.append("negatives.drop_k and negatives.cap_per_run must not be negative")
    if serializer.history is not None and serializer.history < 0:
        problems.append("serializer.history must be >= 0, or left out to show every earlier command")
    if split.scheme not in SCHEMES:
        problems.append(f"split.scheme must be one of {list(SCHEMES)}")
    if split.folds < 2:
        problems.append("split.folds must be at least 2")
    return problems


def validate(table: dict[str, Any]) -> Recipe:
    """The recipe a parsed TOML table describes; raises ValueError listing every problem found."""
    problems: list[str] = []
    known = {"name", "description", *SECTIONS}
    problems.extend(f"unknown key {key}" for key in sorted(set(table) - known))
    name = table.get("name")
    if not isinstance(name, str) or not name:
        problems.append("a recipe needs a name")
    description = table.get("description", "")
    if not isinstance(description, str):
        problems.append(f"description must be a string, got {description!r}")
        description = ""
    sections = {key: _section(cls, table.get(key, {}), key, problems) for key, cls in SECTIONS.items()}
    recipe = Recipe(name=str(name), description=description, **sections)
    problems.extend(_check(recipe))
    if problems:
        raise ValueError(f"recipe {name!r}: " + "; ".join(problems))
    return recipe


def path(name: str) -> Path:
    return rogue_examples.CONFIG_DIR / "recipes" / f"{name}.toml"


def load(name: str) -> Recipe:
    file = path(name)
    if not file.exists():
        raise FileNotFoundError(f"no recipe {file}")
    recipe = validate(tomllib.loads(file.read_text(encoding="utf-8")))
    if recipe.name != name:
        raise ValueError(f"{file} names itself {recipe.name!r}")
    return recipe


def to_dict(recipe: Recipe) -> dict[str, Any]:
    """The recipe as a dict; without a [balance] section it has no "balance" key, so its hash predates the section."""
    found = asdict(recipe)
    if recipe.balance == Balance():
        del found["balance"]
    return found
