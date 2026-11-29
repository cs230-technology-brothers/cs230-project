"""Experiment configs: TOML files under configs/, resolved into one nested dict, plus the flat config.json of a run.

A config has top-level `name`, `description`, `pipeline` ("authorship" or "liu_buford") and `seed`, then one
`[section]` table per concern (see configs/authorship/distilbert.toml). `extends = "other.toml"` (relative to the file)
starts from another config: tables merge key by key, anything else is replaced. `--set section.key=value` overrides
one value after that (a TOML value; anything that does not parse as one is a string). validate() then checks every
value's type against the pipeline's reference config (REFERENCES), so `--set data.smoke=False` (not TOML: a string) is
refused. TOML has no null, so a nullable key (NULLABLE) is null when absent or set to "none".

A run writes the resolved config twice: `config.resolved.toml` (the nested config, for people and for resuming) and
`config.json` (the flat UPPER_CASE keys that the old training notebook wrote and that releases, views.py, Predictor
and the server read; see FLAT). Settings of a section that FLAT does not list become `SECTION_KEY`, so a new model
kind's table reaches its code without changes here.
"""

import copy
import json
import math
import os
import re
import tomllib
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
# the runs root of training (runs/authorship/), the replication (runs/replication/) and releases (runs/releases/)
RUNS_ROOT = Path(os.environ.get("ROGUE_RUNS_DIR") or ROOT / "runs")
CONFIGS = ROOT / "configs" / "authorship"
SMOKE = CONFIGS / "smoke.toml"
TOP = ["name", "description", "pipeline", "seed"]  # top-level keys; everything else is a table
PIPELINES = ["authorship", "liu_buford"]
SMOKES = {"authorship": SMOKE, "liu_buford": CONFIGS / "liu_buford_smoke.toml"}  # what --smoke merges in
REFERENCES = {"authorship": CONFIGS / "distilbert.toml", "liu_buford": CONFIGS / "liu_buford.toml"}  # value types
# dotted key -> config.json key, in the order the old training notebook wrote them (releases read this file)
FLAT = {
    "seed": "SEED",
    "data.smoke": "SMOKE",
    "data.smoke_frac": "SMOKE_FRAC",
    "data.window": "WINDOW",
    "data.max_cmd_chars": "MAX_CMD_CHARS",
    "data.max_window_chars": "MAX_WINDOW_CHARS",
    "data.mask": "MASK",
    "data.salt": "SALT",
    "data.max_ai_trajectories": "MAX_AI_TRAJECTORIES",
    "data.fractions": "FRACTIONS",
    "data.eval_only": "EVAL_ONLY",
    "data.baseline": "BASELINE",
    "data.namespaces": "NAMESPACES",
    "eval.max_fpr": "MAX_FPR",
    "tfidf.ngrams": "NGRAMS",
    "tfidf.hash_features": "HASH_FEATURES",
    "encoder.base_model": "BASE_MODEL",
    "encoder.vocab_size": "VOCAB_SIZE",
    "encoder.max_len": "MAX_LEN",
    "pretrain.eval_frac": "PRETRAIN_EVAL_FRAC",
    "pretrain.epochs": "PRETRAIN_EPOCHS",
    "pretrain.batch_size": "PRETRAIN_BATCH_SIZE",
    "pretrain.lr": "PRETRAIN_LR",
    "pretrain.mlm_probability": "MLM_PROBABILITY",
    "pretrain.warmup": "PRETRAIN_WARMUP",
    "finetune.warmup": "FINETUNE_WARMUP",
    "train.weight_decay": "WEIGHT_DECAY",
    "train.ai_per_human": "AI_PER_HUMAN",
    "finetune.epochs": "FINETUNE_EPOCHS",
    "finetune.batch_size": "FINETUNE_BATCH_SIZE",
    "finetune.lr": "FINETUNE_LR",
    "setfit.n": "SETFIT_N",
    "setfit.batch_size": "SETFIT_BATCH_SIZE",
    "setfit.body_lr": "SETFIT_BODY_LR",
    "setfit.iterations": "SETFIT_ITERATIONS",
    "train.max_steps": "MAX_STEPS",
    "audit.n_boot": "N_BOOT",
    "audit.k": "K",
}
NULLABLE = {"encoder.base_model", "data.max_ai_trajectories", "data.sources"}
# recorded in config.json as SCRUBBER_VERSION (None when off), as the old training notebook did, and as `sources`
NOT_FLAT = {"data.scrub", "data.sources"}
# keys of a run's config.json that the pipeline computes, not the config; resuming also checks them
COMPUTED = ["git", "code_sha256", "SCRUBBER_VERSION", "sources", "data_sha256", "masks", "SERVE_NAMES", "SERVE_FILES"]
UNCHECKED = {"git", "code_sha256", "name", "description", "NAME"}  # may change when a run is resumed
PROVENANCE = ["git", "code_sha256"]  # config.json keeps the values of the session that created the run
# data keys an older config.json may lack; their absence meant no scrubbing and no cap, so a resume compares with that
ABSENT_MEANS = {"SCRUBBER_VERSION": None, "MAX_AI_TRAJECTORIES": None}


class ConfigError(ValueError):
    pass


def merge(base: dict, override: dict) -> dict:
    """base with override's values; tables merge key by key, anything else is replaced."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def read(path: Path, _chain: tuple[Path, ...] = ()) -> dict:
    """A TOML config with its `extends` chain applied (no validation)."""
    path = Path(path)
    if not path.exists() and not path.is_absolute() and (CONFIGS / path).exists():
        path = CONFIGS / path
    path = path.resolve()
    if path in _chain:
        cycle = " -> ".join(p.name for p in [*_chain[_chain.index(path) :], path])
        raise ConfigError(f"`extends` cycle: {cycle}")
    with path.open("rb") as f:
        config = tomllib.load(f)
    parent = config.pop("extends", None)
    if parent is None:
        return config
    return merge(read(path.parent / parent, (*_chain, path)), config)


def parse_value(text: str) -> Any:
    """A --set value: TOML (`3`, `1e-5`, `true`, `[16, 64]`, `"x"`), else the text itself."""
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


def apply_set(config: dict, assignment: str) -> dict:
    """config with one `section.key=value` override (a top-level key has no section)."""
    key, sep, value = assignment.partition("=")
    if not sep or not key.strip():
        raise ConfigError(f"--set wants section.key=value, got {assignment!r}")
    *tables, last = key.strip().split(".")
    out = copy.deepcopy(config)
    node = out
    for table in tables:
        node = node.setdefault(table, {})
        if not isinstance(node, dict):
            raise ConfigError(f"--set {key}: {table} is not a table")
    node[last] = parse_value(value.strip())
    return out


def smoke_overrides(pipeline: str = "authorship") -> dict:
    """The pipeline's smoke config's own settings (without its extends, name and description)."""
    with SMOKES[pipeline].open("rb") as f:
        smoke = tomllib.load(f)
    return {k: v for k, v in smoke.items() if k not in ("extends", "name", "description")}


def load(path: Path, sets: Sequence[str] = (), smoke: bool = False) -> dict:
    """The resolved, validated config of a TOML file, with --smoke and then --set applied."""
    config = read(path)
    if smoke:
        config = merge(config, smoke_overrides(config.get("pipeline", "authorship")))
        config["name"] = f"{config.get('name', Path(path).stem).removesuffix('-smoke')}-smoke"
    for assignment in sets:
        config = apply_set(config, assignment)
    return validate(config)


def _get(config: dict, dotted: str, default: Any = KeyError) -> Any:
    node = config
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            if default is KeyError:
                raise KeyError(dotted)
            return default
        node = node[part]
    return node


def _null(value: Any) -> Any:
    return None if isinstance(value, str) and value.lower() == "none" else value


def known_sections() -> set[str]:
    from rogue_authorship.models import KINDS

    flat_sections = {key.split(".")[0] for key in [*FLAT, *NOT_FLAT] if "." in key}
    return flat_sections | {"models", "replication"} | set(KINDS)


def _type_name(reference: Any) -> str:
    if isinstance(reference, bool):
        return "a boolean (TOML booleans are lowercase: true or false)"
    if isinstance(reference, int):
        return "an integer"
    if isinstance(reference, float):
        return "a number"
    if isinstance(reference, str):
        return "a string"
    if isinstance(reference, list):
        item = reference[0] if reference else None
        items = {bool: "booleans", int: "integers", float: "numbers", str: "strings"}.get(type(item), "values")
        return f"a list of {items}"
    return "a table"


def _fits(value: Any, reference: Any) -> bool:
    """Whether value has reference's TOML type (an integer is a number; list items are checked too)."""
    if isinstance(reference, bool):
        return isinstance(value, bool)
    if isinstance(reference, int):
        return isinstance(value, int) and not isinstance(value, bool)
    if isinstance(reference, float):
        return isinstance(value, int | float) and not isinstance(value, bool)
    if isinstance(reference, str):
        return isinstance(value, str)
    if isinstance(reference, list):
        return isinstance(value, list) and (not reference or all(_fits(v, reference[0]) for v in value))
    if isinstance(reference, dict):
        return isinstance(value, dict)
    return True


def check_types(config: dict, reference: dict, nullable: set[str], prefix: str = "") -> None:
    """ConfigError unless every key of config that reference has holds a value of the same type ("none" where the key
    is nullable). Keys reference lacks (a new kind's table) are not checked."""
    for key, value in config.items():
        dotted = f"{prefix}{key}"
        if key not in reference:
            continue
        ref = reference[key]
        if dotted in nullable and (_null(value) is None or dotted == "data.sources"):  # validate() checks data.sources
            continue
        if isinstance(ref, dict) and isinstance(value, dict):
            check_types(value, ref, nullable, f"{dotted}.")
        elif not _fits(value, ref):
            hint = "; --set values are TOML: quote strings, write lists as [1, 2]" if isinstance(value, str) else ""
            none = ' or "none"' if dotted in nullable else ""
            raise ConfigError(f"{dotted} must be {_type_name(ref)}{none}, got {value!r}{hint}")


def check_served(config: dict) -> None:
    """The served kind ([models] serve) must give each unit exactly one model with files to ship (Model.files())."""
    from rogue_authorship import UNITS, models

    serve = _null(_get(config, "models.serve", None))
    if serve is None:
        return
    served = models.instances(flat(config), [serve])
    units = sorted(model.unit for model in served if model.files())
    if units != sorted(UNITS):
        raise ConfigError(
            f"[models] serve = {serve!r} must give each of {', '.join(UNITS)} exactly one model with files to ship; "
            f"it gives {', '.join(f'{m.unit}__{m.name} ({len(m.files())} files)' for m in served) or 'none'}"
        )


def validate(config: dict) -> dict:
    """Check the top-level keys, the sections, the keys of the sections FLAT knows, value types and the model
    kinds."""
    for key in ["name", "pipeline", "seed"]:
        if key not in config:
            raise ConfigError(f"config has no top-level {key!r}")
    if config["pipeline"] not in PIPELINES:
        raise ConfigError(f"pipeline must be one of {', '.join(PIPELINES)}, got {config['pipeline']!r}")
    if not isinstance(config["seed"], int) or isinstance(config["seed"], bool):
        raise ConfigError(f"seed must be an integer, got {config['seed']!r}")
    stray = [k for k, v in config.items() if k not in TOP and not isinstance(v, dict)]
    if stray:
        raise ConfigError(f"top-level keys other than {', '.join(TOP)} must be tables: {', '.join(stray)}")
    with REFERENCES[config["pipeline"]].open("rb") as f:
        reference = tomllib.load(f)
    if config["pipeline"] == "liu_buford":
        from rogue_authorship.replication import liu_buford

        check_types(config, reference, liu_buford.NULLABLE)
        check_source_ids(liu_buford.validate(config))
        return config
    check_types(config, reference, NULLABLE | {"models.serve"})
    unknown = sorted(set(config) - set(TOP) - known_sections())
    if unknown:
        raise ConfigError(f"unknown sections {', '.join(unknown)} (a new model kind needs its KINDS entry first)")
    listed = {*FLAT, *NOT_FLAT}
    sections = {key.split(".")[0] for key in listed if "." in key}
    for section in sections & set(config):
        extra = sorted(f"{section}.{k}" for k in config[section] if f"{section}.{k}" not in listed)
        if extra:
            raise ConfigError(f"unknown keys {', '.join(extra)}")
    missing = sorted(k for k in listed if k not in NULLABLE and _get(config, k, None) is None)
    if missing:
        raise ConfigError(f"config lacks {', '.join(missing)}")
    from rogue_authorship.models import KINDS

    kinds = _get(config, "models.kinds", None)
    if not kinds or not isinstance(kinds, list):
        raise ConfigError("[models] kinds must list the model kinds to train")
    bad = [k for k in kinds if k not in KINDS]
    if bad:
        raise ConfigError(f"unknown model kinds {', '.join(bad)}; known: {', '.join(KINDS)}")
    from rogue_authorship import models

    for kind in kinds:
        models.get(kind).check_config(config)
    check_ranges(config)
    sources = _null(_get(config, "data.sources", None))
    if sources is not None:
        if not isinstance(sources, list) or not all(isinstance(s, str) for s in sources):
            raise ConfigError(f'data.sources must be a list of strings or "none", got {sources!r}')
        if not sources or len(set(sources)) != len(sources):
            raise ConfigError('data.sources must list distinct sources, or be "none" (every table found)')
        if both := sorted(set(sources) & set(config["data"]["baseline"])):
            raise ConfigError(f"data.sources lists baseline sources, which are never read: {', '.join(both)}")
    check_source_ids(config)
    serve = _null(_get(config, "models.serve", None))
    if serve is not None and serve not in kinds:
        raise ConfigError(f"[models] serve = {serve!r} is not in kinds")
    check_served(config)
    return config


def source_ids() -> set[str]:
    """The declared sources: modules of rogue_data/sources/ (the tests add their synthetic ones here)."""
    from rogue_data.source import all_ids

    return set(all_ids())


def check_source_ids(config: dict) -> None:
    """data.sources, data.eval_only, data.baseline and the members of data.namespaces must be source ids (modules in
    rogue_data/sources/): a misspelt one would read a table nobody declared, or leave a source in training."""
    ids = source_ids()
    data = config["data"]
    named = {"data.sources": _null(data.get("sources")) or [], "data.eval_only": data.get("eval_only", [])}
    named["data.baseline"] = data.get("baseline", [])
    for group, members in data.get("namespaces", {}).items():
        if not isinstance(members, list) or not all(isinstance(m, str) for m in members):
            raise ConfigError(f"data.namespaces.{group} must be a list of strings, got {members!r}")
        named[f"data.namespaces.{group}"] = members
    for key, names in named.items():
        if unknown := sorted(set(names) - ids):
            raise ConfigError(f"{key} names unknown sources {', '.join(unknown)} (not in rogue_data/sources/)")


POSITIVE = [  # sizes, counts and rates that must be above 0
    "tfidf.hash_features",
    "encoder.vocab_size",
    "encoder.max_len",
    "pretrain.epochs",
    "pretrain.batch_size",
    "pretrain.lr",
    "finetune.epochs",
    "finetune.batch_size",
    "finetune.lr",
    "train.ai_per_human",
    "setfit.batch_size",
    "setfit.body_lr",
    "setfit.iterations",
    "audit.n_boot",
]
SHARES = ["pretrain.eval_frac", "pretrain.warmup", "finetune.warmup"]  # in [0, 1)


def check_ranges(config: dict) -> None:
    """Values of the right type that no run can use: fractions, sizes, counts, rates and shares. Comparisons are
    written so that NaN fails them."""
    data = config["data"]
    fractions = data["fractions"]
    if set(fractions) != {"train", "dev", "test"} or not all(value >= 0 for value in fractions.values()):
        raise ConfigError("data.fractions must give train, dev and test, none below 0")
    if not (fractions["train"] > 0 and fractions["dev"] > 0):  # written so that NaN is refused too
        raise ConfigError("data.fractions.train and data.fractions.dev must be above 0")
    if not abs(sum(fractions.values()) - 1) <= 1e-9:
        raise ConfigError(f"data.fractions must sum to 1, not {sum(fractions.values())}")
    least = {"window": 2, "max_cmd_chars": 1, "max_window_chars": 1, "max_ai_trajectories": 1}
    for key, low in least.items():
        if (value := _null(data.get(key))) is not None and value < low:
            raise ConfigError(f"data.{key} must be at least {low}, not {value}")
    if not 0 < data["smoke_frac"] <= 1:
        raise ConfigError(f"data.smoke_frac must be in (0, 1], not {data['smoke_frac']}")
    if not 0 < config["eval"]["max_fpr"] < 1:
        raise ConfigError(f"eval.max_fpr must be in (0, 1), not {config['eval']['max_fpr']}")
    for key in POSITIVE:
        if not (math.isfinite(_get(config, key)) and _get(config, key) > 0):
            raise ConfigError(f"{key} must be above 0 and finite, not {_get(config, key)}")
    for key in SHARES:
        if not (math.isfinite(_get(config, key)) and 0 <= _get(config, key) < 1):
            raise ConfigError(f"{key} must be in [0, 1), not {_get(config, key)}")
    if not 0 < _get(config, "pretrain.mlm_probability") < 1:
        raise ConfigError(f"pretrain.mlm_probability must be in (0, 1), not {_get(config, 'pretrain.mlm_probability')}")
    if not (math.isfinite(_get(config, "train.weight_decay")) and _get(config, "train.weight_decay") >= 0):
        raise ConfigError(f"train.weight_decay must be at least 0 and finite, not {_get(config, 'train.weight_decay')}")
    ngrams = _get(config, "tfidf.ngrams")
    if len(ngrams) != 2 or not 1 <= ngrams[0] <= ngrams[1]:
        raise ConfigError(f"tfidf.ngrams must be [low, high] with 1 <= low <= high, not {ngrams}")
    for key in ["setfit.n", "audit.k"]:
        if not _get(config, key) or min(_get(config, key)) < 1:
            raise ConfigError(f"{key} must list at least one value, each at least 1, not {_get(config, key)}")


def sources(config: dict) -> list[str] | None:
    """The sources an authorship config names (data.sources, sorted), or None: every table found."""
    listed = _null(_get(config, "data.sources", None))
    return None if listed is None else sorted(listed)


def flat(config: dict) -> dict:
    """The config.json keys of a resolved authorship config (without COMPUTED's, which the pipeline adds)."""
    out = {name: _null(_get(config, key, None)) for key, name in FLAT.items()}
    out["NAME"] = config["name"]
    done = {*FLAT, *NOT_FLAT}
    for section, table in config.items():
        if isinstance(table, dict):
            for key, value in table.items():
                if f"{section}.{key}" not in done:
                    out[f"{section}_{key}".upper()] = _null(value)
    out.setdefault("MODELS_SERVE", None)  # nullable: config.resolved.toml omits [models] serve when it is none
    return out


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf") if math.isinf(value) else repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, dict):  # an inline table, as in a list of layer tables
        return "{" + ", ".join(f"{_toml_key(k)} = {_toml_value(v)}" for k, v in value.items()) + "}"
    raise TypeError(f"cannot write {type(value).__name__} to TOML")


def _toml_key(key: str) -> str:
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else json.dumps(key, ensure_ascii=False)


def to_toml(config: dict[str, Any], path: tuple[str, ...] = ()) -> str:
    """A TOML document for a config of scalars, lists and nested tables; None values are left out (as in
    rogue_eval.experiments.to_toml)."""
    scalars = {key: value for key, value in config.items() if value is not None and not isinstance(value, dict)}
    tables = {key: value for key, value in config.items() if isinstance(value, dict)}
    lines = [f"{_toml_key(key)} = {_toml_value(value)}" for key, value in scalars.items()]
    if path and (scalars or not tables):
        lines.insert(0, "[" + ".".join(map(_toml_key, path)) + "]")
    for key, table in tables.items():
        lines += ["", to_toml(table, (*path, key)).rstrip("\n")]
    return "\n".join(lines).lstrip("\n") + "\n"


def normalized(config: dict) -> dict:
    """The config as written to and read back from config.resolved.toml (nulls dropped, "none" as null)."""
    return _drop_null(tomllib.loads(to_toml(_drop_null(config))))


def _drop_null(config: dict) -> dict:
    kept = {k: v for k, v in config.items() if _null(v) is not None}
    return {k: _drop_null(v) if isinstance(v, dict) else v for k, v in kept.items()}


def differences(old: dict, new: dict, prefix: str = "") -> list[str]:
    """Dotted keys whose values differ between two nested configs (name and description ignored; "none" = absent)."""
    out = []
    for key in sorted(set(old) | set(new)):
        if not prefix and key in UNCHECKED:
            continue
        a, b = _null(old.get(key)), _null(new.get(key))
        if isinstance(a, dict) and isinstance(b, dict):
            out += differences(a, b, f"{prefix}{key}.")
        elif a != b:
            out.append(f"{prefix}{key}")
    return out


def check_resume(run_dir: Path, config: dict) -> None:
    """Refuse to resume a run whose saved config differs from `config` (resolved, nested)."""
    resolved = Path(run_dir) / "config.resolved.toml"
    if resolved.exists():
        old = tomllib.loads(resolved.read_text())
        differ = differences(old, normalized(config))
    elif (Path(run_dir) / "config.json").exists():  # runs of the old training notebook: compare the flat keys it saved
        old = json.loads((Path(run_dir) / "config.json").read_text())
        differ = _differ(old, flat(config))
    else:
        return
    if differ:
        raise ConfigError(
            f"the config differs from the one {run_dir} was run with, in {', '.join(differ)}; "
            "start a new run (no --run), or pass the same config"
        )


def _differ(old: dict, new: dict) -> list[str]:
    """The keys of `new` that differ from an old config.json's (a key it lacks: ABSENT_MEANS, or not compared)."""
    new = json.loads(json.dumps(new))
    old = ABSENT_MEANS | old
    return sorted(k for k in new if k in old and k not in UNCHECKED and old[k] != new[k])


def check_computed(run_dir: Path, computed: dict) -> None:
    """Refuse to resume a run whose recorded data, scrubber or masks differ from this checkout's."""
    path = Path(run_dir) / "config.json"
    if not path.exists():
        return
    differ = _differ(json.loads(path.read_text()), computed)
    if differ:
        raise ConfigError(f"{path} differs from this checkout in {', '.join(differ)}; start a new run")


def write_flat(run_dir: Path, config: dict, computed: dict) -> dict:
    """Write config.json: the flat config, then the computed keys in the old training notebook's order; keeps older
    keys, and the PROVENANCE of the session that created the run (meta.json records every session's)."""
    path = Path(run_dir) / "config.json"
    new = json.loads(json.dumps(flat(config) | {k: computed[k] for k in COMPUTED if k in computed}))
    old = json.loads(path.read_text()) if path.exists() else {}
    new |= {k: old[k] for k in PROVENANCE if k in old and k in new}
    merged = new | {k: v for k, v in old.items() if k not in new}
    path.write_text(json.dumps(merged, indent=2))
    return merged


def write_resolved(run_dir: Path, config: dict) -> None:
    (Path(run_dir) / "config.resolved.toml").write_text(to_toml(_drop_null(config)))


def read_run(run_dir: Path) -> dict:
    """A run's flat config (config.json), for stages run on an existing run dir."""
    path = Path(run_dir) / "config.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: not a run dir")
    return json.loads(path.read_text())
