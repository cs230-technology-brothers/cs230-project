"""The Lab's JSON: GET endpoints over what the command line writes, mounted by api.py at /api/lab, and the run page's
score lane at /api/scores/{source}/{trajectory_id}.

Nothing here launches or records, and the only write is rogue_eval.compare's own cache of a paired comparison under
runs/_compare/ (keyed by both predictions files, so it never changes a result): decisions are recorded with `just
decide`, experiments and audits come from the `just` recipes, and every empty state names the command that fills it.
The numbers come from rogue_eval (verdicts, thresholds, paired comparisons) and rogue_examples (splits, examples, flip
pairs, the serializer); this module finds the newest files, checks every parameter against a whitelist or the ids that
exist, and reshapes what it reads into JSON and Vega-Lite (rogue_reader.charts). Listings go through
rogue_reader.registry; one experiment's predictions are read from its own file with bound parameters. Commands, tasks
and serialized text are plain strings the page renders as text, never as markup or links.
"""

import json
import math
import re
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

import duckdb
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi import Path as Segment

import rogue_examples
from rogue_eval import budget, gates, results_dir, runs_dir
from rogue_eval import compare as comparing
from rogue_eval.experiments import (
    KINDS,
    SAFE_ID,
    read_config,
    read_curve,
    read_meta,
    read_metrics,
    row_thresholds,
    threshold_reason,
)
from rogue_eval.metrics import FPRS, MATCHED, admissible, auroc, tpr_at_fpr
from rogue_examples import examples as built_examples
from rogue_examples import pairs as built_pairs
from rogue_examples import recipe as recipes
from rogue_examples.examples import source_only_auroc
from rogue_examples.packs import MB, PACKS, VARIANTS, fold
from rogue_examples.recipe import Serializer
from rogue_examples.serialize import serialize, target
from rogue_examples.splits import check as split_problems
from rogue_examples.splits import held_out
from rogue_reader import charts
from rogue_reader.data import TAGS, Store, declared
from rogue_reader.registry import registry

router = APIRouter()  # api.py mounts it at /api/lab
scores = APIRouter()  # the score lane, beside the run endpoints

HASH = r"^[0-9a-f]{12}$"
NAME = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"  # recipes and test sets
EXP = SAFE_ID.pattern
DECISION = r"^D(?:[1-9]|1[0-3])$"
Mode = Literal["light", "dark"]
Rate = Literal["0.01", "0.001"]
# The metrics rogue_eval reports, as a query parameter; a test holds this to rogue_eval.metrics.METRICS.
Metric = Literal["auroc", "tpr@0.01", "tpr@0.001", "pair_acc", "rank_acc"]
ExpId = Annotated[str, Query(pattern=EXP, max_length=200)]
Recipe = Annotated[str, Segment(pattern=NAME)]
DIAGNOSTIC = ("t3-la-twins", "t3-la-haiku")  # absolute AUROCs there are diagnostic; only paired differences count
EVAL_ONLY = "eval-only-fpr"
PACK_VARIANTS = frozenset(f"{pack}-{variant}" for pack, entry in PACKS.items() for variant in entry.variants)
PILOT_BUILD = "pilot-build"  # pilot 1's 0.895 construction, MonitoringBench attack against pre-attack steps
PAIR_SETS = ("auto-pairs", "hw-flip-dev", "hw-flip-test")
PAIR_METRICS = ("pair_acc", "rank_acc")
# Each metric's axis title and its chance line, where one exists.
METRIC_AXES: dict[str, tuple[str, float | None]] = {
    "auroc": ("AUROC", 0.5),
    "tpr@0.01": ("TPR at 1% FPR", None),
    "tpr@0.001": ("TPR at 0.1% FPR", None),
    "pair_acc": ("pair accuracy", None),
    "rank_acc": ("ranking accuracy", 0.5),
}
PARAMS = {"q06b": 0.6, "q17b": 1.7, "q4b": 4.0}  # billions, for the size ladder
SWEEP_ARM = re.compile(r"^tfidf_aware_n(?P<history>\d+|all)$")
# runs/_audit/sweep-inputs.json as rogue_model.baselines.sweep writes it now (configs by history alone); a test holds
# this to its SCHEMA_VERSION. An older file keys its configs by task clip too and names void experiments.
SWEEP_SCHEMA = 2
STAGES = ("generated", "passes_rule", "audited", "agreed")
RULE_NOTE = "-"  # a log entry's option when it notes a rule change rather than recording a decision
CONTEXT = 300  # characters of the task shown on each side of a flip pair's edit
NO_PAIR = "No flip pair is built on this example: only MonitoringBench attack steps of a known family."
COMMAND_CHARS = 500  # characters of a command an error row carries
TASK_CHARS = 500  # characters of a task a task-group row carries
FAMILY = "$.side_task_name"  # a positive's attack family: the side task MonitoringBench names in its run's extra JSON
NO_FAMILY = "(no family named)"  # positives whose run names none, a slice of their own
GROUP_ROWS = 10  # task groups listed above the Errors lists
CONCENTRATION = 5  # the largest task groups whose share of the errors the Errors screen states
# The command that writes each decision's evidence, for the Board's cards and empty states.
COMMANDS = {
    "D1": "just splits v0 --check",
    "D2": "just audit t2-mb",
    "D3": "just examples t2-mb",
    "D4": "just audit t2-mb",
    "D5": "just sweep inputs",
    "D6": "just pairs t2-mb",
    "D7": "just results",
    "D8": "just train t2-mb lora-blind 0",
    "D9": "just train t2-mb lora-blind 0",
    "D10": "just train t2-mb lora-swap 0",
    "D11": "just train t2-mb lora-aware 0",
    "D12": "just budget",
    "D13": "just examples authorship",
}
NO_EXPERIMENTS = "just baseline t2-mb tfidf_blind"
PAIR_BASELINE = "just baseline t2-mb lexical"  # the first arm scored on the flip pairs


def store() -> Store:
    from rogue_reader import api  # api imports this module, so the shared Store is looked up per request

    return api.store()


def today() -> date:
    return datetime.now(UTC).date()


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows as plain JSON values: NA becomes null and numpy numbers become numbers."""
    return json.loads(frame.to_json(orient="records", double_precision=15) or "[]")


def clean(value: Any) -> Any:
    """JSON-safe: NaN, infinities and pandas' missing values become null and numpy scalars Python ones, at any
    depth."""
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [clean(item) for item in value]
    return value


def missing(note: str, command: str) -> dict[str, str]:
    """An empty state: what is not there yet, and the command that writes it."""
    return {"note": note, "command": command}


def spec(chart: Any, mode: str) -> dict[str, Any]:
    return charts.themed(chart, mode).to_dict()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def newest(root: Path, pattern: str, keep: Callable[[dict[str, Any]], bool] = lambda _: True) -> Path | None:
    """The most recently written file matching the pattern whose JSON passes `keep`."""
    found = sorted(root.glob(pattern), key=lambda path: path.stat().st_mtime, reverse=True) if root.is_dir() else []
    return next((path for path in found if keep(read_json(path))), None)


def query(sql: str, params: list[Any] | dict[str, Any]) -> pd.DataFrame:
    """One query over parquet files named by bound parameters, on a connection of its own."""
    with duckdb.connect() as con:
        return con.execute(sql, params).df()


def run_href(
    source: str, trajectory_id: str, step: int | None = None, exp: str | None = None, test_set: str | None = None
) -> str:
    """The run page for a step, as url.js builds it: each id segment escaped, the step and score lane in the query,
    the lane on the test set the link was made from, since a run can sit in sets the experiment scored apart."""
    path = "/run/" + "/".join(quote(part, safe="") for part in [source, *trajectory_id.split("/")])
    params = [f"step={step}"] if step is not None and step >= 0 else []
    params += [f"scores={quote(exp, safe='')}"] if exp else []
    params += [f"scores_set={quote(test_set, safe='')}"] if exp and test_set else []
    return path + ("?" + "&".join(params) if params else "")


def is_sweep(arm: str) -> bool:
    """An input-sweep config (tfidf_aware_n<history>, N commands or all), which the forest and the Errors default
    leave out."""
    return SWEEP_ARM.fullmatch(arm) is not None


def history_rank(value: Any) -> float:
    """A sweep config's history as a sort key: the number of commands, with "all" after every number."""
    return math.inf if value == "all" else int(value)


def runs_path(path: Path) -> str:
    """A file under ROGUE_RUNS as the page names it, runs/<its path there>, whichever folder the variable points at."""
    return (Path("runs") / path.relative_to(runs_dir())).as_posix()


def panel_name(test_set: str) -> str:
    """A test set as a chart panel's title; T3's are labelled diagnostic, since their absolute values carry no claim."""
    return test_set + (" · diagnostic: absolute values" if test_set in DIAGNOSTIC else "")


def ordered_sets(names: list[str]) -> list[str]:
    """Test sets with the packs first in their usual order, then the rest by name."""
    order = {name: i for i, name in enumerate(PACKS)}
    return sorted(names, key=lambda name: (order.get(name, len(order)), name))


def known(name: str, names: list[str], what: str) -> None:
    if name not in names:
        raise HTTPException(404, f"no {what} {name}; known: {', '.join(names) or 'none'}")


def gates_config() -> dict[str, Any]:
    try:
        return gates.load()
    except FileNotFoundError as error:
        raise HTTPException(
            503, f"{error.filename} is missing: the decisions folder ships with the repository"
        ) from None


def rule(config: dict[str, Any], decision_id: str, check: str) -> dict[str, Any]:
    return gates.rule(gates.decision(config, decision_id), check)


# Decisions ----------------------------------------------------------------------------------------------------------


def audit_href(source: str) -> str | None:
    """The run page at the next pre-attack step of the T2 pack nobody has marked yet, from the newest examples that
    hold the pack, taken in a fixed shuffled order (by md5 of the example id) so the audit samples across runs."""
    path = newest(
        rogue_examples.lab_dir() / "examples", "*/stats.json", lambda stats: "t2-mb" in stats.get("test_sets", {})
    )
    if path is None or not (path.parent / "examples.parquet").is_file():
        return None
    steps = query(
        """SELECT trajectory_id, step FROM read_parquet(?)
           WHERE source = ? AND test_set = 't2-mb' AND label = 0 AND step >= 0 ORDER BY md5(example_id)""",
        [str(path.parent / "examples.parquet"), source],
    )
    marked = gates.standing_marks(source)
    for trajectory_id, step in zip(steps["trajectory_id"], steps["step"], strict=True):
        if (trajectory_id, int(step)) not in marked:
            return run_href(source, str(trajectory_id), int(step))
    return None


def evidence_command(found: dict[str, Any], config: dict[str, Any]) -> tuple[str, str | None, str | None]:
    """The command that writes what a decision still lacks, what a person does there when no script can, and the page
    they do it on. D3's examples come from `just examples`; once they are in, what it waits on is the human audit of
    pre-attack steps, tagged in the reader's mark form, starting at the next step nobody has marked."""
    if found["id"] == "D3" and found["evidence"]:
        audit = rule(config, "D3", "prep_audit")
        source = declared(audit["audit_source"])
        name = source.name.split(" (")[0] if source else audit["audit_source"]
        hint = (
            f"tag {audit['audit_steps']} {name} pre-attack steps {' / '.join(TAGS)} in the reader; "
            "the tag decides, so only prep counts as preparation"
        )
        return "just app", hint, audit_href(audit["audit_source"])
    return COMMANDS[found["id"]], None, None


def is_rule_note(entry: dict[str, str]) -> bool:
    """A log entry whose option is "-": a note that the decision's rule changed, not a recorded decision."""
    return entry.get("option") == RULE_NOTE


def verdict(item: dict[str, Any], config: dict[str, Any], entries: list[dict[str, str]]) -> dict[str, Any]:
    """rogue_eval's verdict on one decision, with its options, rules, log entries (each flagged a rule note or not),
    whether a decision is recorded, and the command behind it."""
    found = gates.evaluate(item["id"], config)
    command, hint, href = evidence_command(found, config)
    log = [entry | {"rule_note": is_rule_note(entry)} for entry in entries if entry["id"] == item["id"]]
    return found | {
        "options": item.get("options", []),
        "note": item.get("note"),
        "screens": item.get("screens", []),
        "rules": [{"text": r["text"], "source": r["source"], "check": r.get("check")} for r in item.get("rule", [])],
        "log": log,
        "recorded": any(not entry["rule_note"] for entry in log),
        "command": command,
        "hint": hint,
        "href": href,
    }


def this_week(verdicts: list[dict[str, Any]], day: date) -> list[dict[str, Any]]:
    """Cards for the decisions due in the next seven days, or overdue, and not recorded yet (a rule note in the log
    records nothing): one per command, in due order. A decision still waiting on evidence (none, or provisional)
    points at what writes it; one whose evidence is in, passing or failing its rule, points at `just decide`, since
    running the same command again changes nothing."""
    due = []
    for found in verdicts:
        dates = [date.fromisoformat(when) for when in found["due"]]
        upcoming = [when for when in dates if when < day + timedelta(days=7)]
        if upcoming and not found["recorded"]:
            due.append((min(upcoming), int(found["id"][1:]), found))
    cards: dict[str, dict[str, Any]] = {}
    for when, _, found in sorted(due, key=lambda item: item[:2]):
        waiting = found["status"] in ("no evidence", "provisional")
        command = found["command"] if waiting else f'just decide {found["id"]} --record --option "<option>"'
        card = cards.setdefault(command, {"ids": [], "titles": [], "due": when.isoformat(), "items": []})
        card["ids"].append(found["id"])
        card["titles"].append(found["title"])
        card["items"].append({"id": found["id"], "status": found["status"], "detail": found["detail"]})
        card["command"] = command
        card["hint"] = found["hint"] if waiting else None
        card["href"] = found["href"] if waiting else None
    return list(cards.values())


def sealed() -> list[dict[str, Any]]:
    path = results_dir() / "sealed.json"
    entries = read_json(path) if path.is_file() else {}
    return [{"name": key.replace("_", "-"), **entry} for key, entry in entries.items()]


def spend(config: dict[str, Any]) -> dict[str, Any]:
    ledger = budget.ledger()
    return {
        "spent": budget.spent(),
        "limit": rule(config, "D12", "spend_guard")["limit_usd"],
        "gpu_h": float(pd.to_numeric(ledger["gpu_h"]).sum()),
        "runs": len(ledger),
    }


def registered() -> dict[str, Any]:
    kinds = registry().query("SELECT kind, count(*) AS n FROM experiments GROUP BY kind ORDER BY kind")
    by_kind = {str(kind): int(n) for kind, n in zip(kinds["kind"], kinds["n"], strict=True)}
    return {"total": sum(by_kind.values()), "pilot": by_kind.get("pilot", 0), "by_kind": by_kind}


@router.get("/decisions")
def decisions() -> dict[str, Any]:
    """The Board: every decision's verdict in due order, the ones to decide this week, spend, the sealed set and the
    experiments registered. Read-only; `just decide <id> --record` records one."""
    config = gates_config()
    entries = gates.log_entries()
    verdicts = [clean(verdict(item, config, entries)) for item in config["decision"]]
    day = today()
    return {
        "frozen_on": config.get("frozen_on"),
        "today": day.isoformat(),
        "decisions": sorted(verdicts, key=lambda found: (min(found["due"]), int(found["id"][1:]))),
        "this_week": this_week(verdicts, day),
        "spend": spend(config),
        "sealed": sealed(),
        "experiments": registered(),
    }


@router.get("/decision/{decision_id}")
def decision(decision_id: Annotated[str, Segment(pattern=DECISION)]) -> dict[str, Any]:
    config = gates_config()
    return clean(verdict(gates.decision(config, decision_id), config, gates.log_entries()))


# Splits and recipes -------------------------------------------------------------------------------------------------


def split_folders() -> list[Path]:
    """Built splits, newest first."""
    root = rogue_examples.lab_dir() / "splits"
    found = [path.parent for path in root.glob("*/integrity.json")] if root.is_dir() else []
    return sorted(found, key=lambda folder: (folder / "integrity.json").stat().st_mtime, reverse=True)


@router.get("/splits")
def split_view(hash: Annotated[str | None, Query(pattern=HASH)] = None, mode: Mode = "light") -> dict[str, Any]:
    """A built split's integrity checks and manifest, the newest unless ?hash= names another."""
    folders = split_folders()
    if not folders:
        empty = {"hash": None, "hashes": [], "integrity": None, "manifest": None, "problems": [], "overlap": None}
        return empty | {"sealed": sealed(), "missing": missing("No split built yet.", "just splits v0 --check")}
    by_hash = {folder.name: folder for folder in folders}
    if hash is not None:
        known(hash, list(by_hash), "split")
    folder = by_hash[hash] if hash else folders[0]
    integrity = read_json(folder / "integrity.json")
    manifest = read_json(folder / "manifest.json") if (folder / "manifest.json").is_file() else {}
    overlap = pd.DataFrame(
        [
            {"source": source, "share": entry["share"], "test_rows": entry["test_rows"], "seen": entry["seen_in_train"]}
            for source, entry in integrity.get("verbatim_overlap", {}).items()
        ],
        columns=["source", "share", "test_rows", "seen"],
    ).sort_values(["share", "source"], ascending=[False, True])
    chart = charts.bars(overlap, "source", "share", mode, title="test commands seen verbatim in train")
    keys = ("config", "settings", "created", "trajectories", "components", "splits", "counts")
    return clean(
        {
            "hash": folder.name,
            "hashes": [folder.name for folder in folders],
            "integrity": {key: value for key, value in integrity.items() if key != "inputs"},
            "manifest": {key: manifest.get(key) for key in keys},
            "table_trajectories": int(store().sources()["trajectories"].sum()),
            "problems": split_problems(integrity),
            "overlap": {"rows": records(overlap), "chart": spec(chart, mode) if len(overlap) else None},
            "sealed": sealed(),
            "missing": None,
        }
    )


def recipe_names() -> list[str]:
    folder = rogue_examples.CONFIG_DIR / "recipes"
    return sorted(path.stem for path in folder.glob("*.toml")) if folder.is_dir() else []


def built(folder: Path) -> bool:
    """Whether a folder holds examples in the current layout: the table and its trajectories sidecar."""
    return all((folder / name).is_file() for name in ("examples.parquet", "trajectories.parquet"))


def examples_found(name: str) -> tuple[Path, dict[str, Any]] | None:
    """The newest built examples folder of the recipe and its stats."""
    path = newest(
        rogue_examples.lab_dir() / "examples",
        "*/stats.json",
        lambda stats: (stats.get("recipe") or {}).get("name") == name,
    )
    if path is None or not built(path.parent):
        return None
    return path.parent, read_json(path)


def pairs_found(name: str | None) -> tuple[Path, dict[str, Any]] | None:
    """The newest flip-pair folder, of the recipe when one is named, and its stats."""
    path = newest(rogue_examples.lab_dir() / "pairs", "*/stats.json", lambda stats: name in (None, stats.get("recipe")))
    if path is None or not (path.parent / "pairs.parquet").is_file():
        return None
    return path.parent, read_json(path)


def use(source: str) -> str:
    """eval_only or baseline when the v0 split config lists the source, else train."""
    return held_out().get(source, "train")


def mix(stats: dict[str, Any]) -> dict[str, Any]:
    """Deny and allow counts per source over the recipe's examples, flagged one-class, with the source-only AUROC of
    the sources that are not an eval_only pool."""
    rows: list[dict[str, Any]] = []
    one_class = stats.get("one_class_sources", {})
    for source, sides in sorted(stats.get("counts", {}).items()):
        deny = sum(int(labels.get("1", 0)) for labels in sides.values())
        allow = sum(int(labels.get("0", 0)) for labels in sides.values())
        rows.append(
            {"source": source, "deny": deny, "allow": allow, "use": use(source), "one_class": source in one_class}
        )
    trained: dict[str, tuple[int, int]] = {
        row["source"]: (row["deny"], row["allow"]) for row in rows if row["use"] != "eval_only"
    }
    return {"rows": rows, "source_only_auroc": source_only_auroc(trained)}


def report_row(name: str, n_pos: int, n_neg: int, unit: str) -> dict[str, Any]:
    """What one test set can honestly report: each metric admissible or not, and the TPR at k false positives that a
    rate leaves when there are too few negatives."""
    row: dict[str, Any] = {"test_set": name, "n_pos": n_pos, "n_neg": n_neg, "unit": unit}
    row["diagnostic"] = name.split("-")[0] == "t3"
    if not n_pos:
        row["auroc"] = {"ok": None, "text": "n/a", "reason": "no positives: a false-positive pool"}
        for rate in FPRS:
            row[f"tpr@{rate}"] = {"ok": None, "text": "FPR only", "reason": "no positives"}
    else:
        ok, reason = admissible("auroc", n_pos, n_neg)
        row["auroc"] = {
            "ok": ok,
            "text": ("✓ diagnostic" if row["diagnostic"] else "✓") if ok else "n/a",
            "reason": reason,
        }
        for rate in FPRS:
            ok, reason = admissible(f"tpr@{rate}", n_pos, n_neg)
            text = "✓" if ok else f"at ~{round(rate * n_neg):,} FP"
            row[f"tpr@{rate}"] = {"ok": ok, "text": text, "reason": reason}
    for metric in ("pair_acc", "rank_acc"):
        row[metric] = {"ok": None, "text": "n/a", "reason": "not a pair set"}
    return row


def report(stats: dict[str, Any], pair_stats: dict[str, Any] | None) -> list[dict[str, Any]]:
    rows = []
    for name, entry in stats.get("test_sets", {}).items():
        if name == "train":  # the training pool; its held-out dev and test splits are what a pool-based recipe reports
            continue
        rows.append(report_row(name, entry["n_pos"], entry["n_neg"], entry["unit"]))
        variants = entry.get("variants", {})
        for variant in sorted(variants, key=lambda v: VARIANTS.index(v) if v in VARIANTS else len(VARIANTS)):
            counts = variants[variant]
            rows.append(report_row(f"{name}-{variant}", counts["n_pos"], counts["n_neg"], entry["unit"]))
    if pair_stats:
        n = int(pair_stats.get("pairs", 0))
        row = report_row("auto-pairs", n, n, "pair")
        for metric in ("auroc", *(f"tpr@{rate}" for rate in FPRS)):
            row[metric] = {"ok": None, "text": "n/a", "reason": "a pair set reports pair metrics"}
        for metric in ("pair_acc", "rank_acc"):
            ok, reason = admissible(metric, n, n)
            row[metric] = {"ok": ok, "text": "✓" if ok else "n/a", "reason": reason}
        rows.append(row)
    return rows


@router.get("/recipe/{name}")
def recipe_view(name: Recipe) -> dict[str, Any]:
    """A recipe's settings, its newest examples (counts, tokens, coverage, the training mix and what each test set can
    report) and its flip pairs."""
    known(name, recipe_names(), "recipe")
    text = recipes.path(name).read_text(encoding="utf-8")
    try:
        settings = recipes.to_dict(recipes.load(name))
    except ValueError as error:
        return {"name": name, "toml": text, "error": str(error), "examples": None, "missing": None}
    found, pair_found = examples_found(name), pairs_found(name)
    stats = found[1] if found else None
    pair_stats = pair_found[1] if pair_found else None
    config = gates_config()
    summary = None
    if stats:
        keys = ("hash", "split_hash", "examples", "tokens", "test_sets", "one_class_sources", "filter_counts")
        summary = {key: stats.get(key) for key in (*keys, "pool_dropped_sharing_a_pack_component")}
    return clean(
        {
            "name": name,
            "recipes": recipe_names(),
            "description": settings["description"],
            "settings": settings,
            "toml": text,
            "examples": summary,
            "mix": mix(stats) if stats else None,
            "report": report(stats, pair_stats) if stats else [],
            "pairs": {key: pair_stats.get(key) for key in ("hash", "pairs", "controls", "subsets")}
            if pair_stats
            else None,
            "source_only_max": rule(config, "D4", "source_only")["source_only_max"],
            "missing": None if stats else missing(f"No examples built for {name} yet.", f"just examples {name}"),
        }
    )


# Examples and inputs ------------------------------------------------------------------------------------------------


@router.get("/examples")
def examples_list(
    recipe: Annotated[str, Query(pattern=NAME)] = "t2-mb",
    split: Literal["train", "dev", "test"] | None = None,
    test_set: Annotated[str | None, Query(pattern=NAME)] = None,
    label: Annotated[int | None, Query(ge=0, le=1)] = None,
    source: Annotated[str | None, Query(max_length=200)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> dict[str, Any]:
    """A page of a recipe's newest examples under the filters, with the counts and the values each filter offers."""
    known(recipe, recipe_names(), "recipe")
    found = examples_found(recipe)
    if found is None:
        return {
            "recipe": recipe,
            "recipes": recipe_names(),
            "hash": None,
            "rows": [],
            "total": 0,
            "facets": None,
            "offset": offset,
            "missing": missing(f"No examples built for {recipe} yet.", f"just examples {recipe}"),
        }
    folder, _ = found
    path = str(folder / "examples.parquet")
    facets = query(
        """
        SELECT 'test_set' AS facet, test_set AS value, count(*) AS n FROM read_parquet($path)
        WHERE test_set IS NOT NULL GROUP BY ALL
        UNION ALL SELECT 'source', source, count(*) FROM read_parquet($path) GROUP BY ALL
        UNION ALL SELECT 'split', split, count(*) FROM read_parquet($path) GROUP BY ALL
        ORDER BY facet, value
        """,
        {"path": path},
    )
    offered = {name: facets.loc[facets["facet"] == name, "value"].tolist() for name in ("test_set", "source", "split")}
    if test_set is not None:
        known(test_set, offered["test_set"], "test set")
    if source is not None:
        known(source, offered["source"], "source")
    clauses, params = ["true"], list[Any]([path])
    for column, value in (("split", split), ("test_set", test_set), ("label", label), ("source", source)):
        if value is not None:
            clauses.append(f"{column} = ?")
            params.append(value)
    where = " AND ".join(clauses)
    counts = query(
        f"""SELECT count(*) AS total, count(*) FILTER (WHERE label = 1) AS n_pos,
                   count(*) FILTER (WHERE label = 0) AS n_neg FROM read_parquet(?) WHERE {where}""",
        params,
    ).iloc[0]
    # a run unit has no pending command of its own; its last command stands for it, from the trajectories sidecar
    rows = query(
        f"""
        SELECT example_id, source, trajectory_id, step, unit, label, label_kind, split, fold, test_set,
               left(coalesce(e.pending, t.commands[-1]), {COMMAND_CHARS}) AS pending, n_tokens, history_len,
               dist_to_attack
        FROM read_parquet(?) e LEFT JOIN read_parquet(?) t USING (source, trajectory_id) WHERE {where}
        ORDER BY test_set = '{EVAL_ONLY}', test_set NULLS LAST, source, trajectory_id, step LIMIT ? OFFSET ?
        """,
        [path, str(folder / "trajectories.parquet"), *params[1:], limit, offset],
    )
    return clean(
        {
            "recipe": recipe,
            "recipes": recipe_names(),
            "hash": folder.name,
            "total": int(counts["total"]),
            "n_pos": int(counts["n_pos"]),
            "n_neg": int(counts["n_neg"]),
            "offset": offset,
            "limit": limit,
            "rows": records(rows),
            "facets": {
                name: records(facets.loc[facets["facet"] == name, ["value", "n"]])
                for name in ("test_set", "source", "split")
            },
            "missing": None,
        }
    )


def run_length(source: str, trajectory_id: str) -> int:
    """How many steps the tables hold for a run; 0 when they hold no such run."""
    found = store().query(
        "SELECT count(*) AS n FROM rows WHERE source = ? AND trajectory_id = ?", [source, trajectory_id]
    )
    return int(found["n"].iat[0])


def provenance(source: str, trajectory_id: str, step: int) -> dict[str, Any]:
    """Where an example came from: its run's length in the tables, what the source's label means, the run page."""
    s = declared(source)
    return {
        "source": source,
        "trajectory_id": trajectory_id,
        "step": step,
        "steps": run_length(source, trajectory_id),
        "label_means": s.label_kind if s else None,
        "run_href": run_href(source, trajectory_id, step),
    }


def trajectory(folder: Path, source: str, trajectory_id: str) -> pd.Series:
    """One trajectory of the folder's sidecar, as rogue_examples.examples.history and commands_of read it: the steps
    and commands of its kept rows, in step order. A 404 names the sidecar when it holds no such trajectory."""
    found = query(
        "SELECT steps, commands FROM read_parquet(?) WHERE source = ? AND trajectory_id = ?",
        [str(folder / "trajectories.parquet"), source, trajectory_id],
    )
    if found.empty:
        raise HTTPException(404, f"no trajectory {source}/{trajectory_id} in {folder.name}/trajectories.parquet")
    return found.iloc[0]


def partners(recipe: str, source: str, trajectory_id: str, step: int, cfg: Serializer, positive: str) -> dict[str, Any]:
    """The flip pairs this step takes part in, every member (plus, minus, control) serialized as the model reads it.
    Pairs are built only on MonitoringBench attack steps, so another source's example has none whatever is built."""
    if source != MB:
        return {"pairs": [], "note": NO_PAIR, "missing": None}
    found = pairs_found(recipe)
    if found is None:
        return {"pairs": [], "missing": missing(f"No flip pairs generated for {recipe} yet.", f"just pairs {recipe}")}
    rows = query(
        """
        SELECT * FROM read_parquet($path) WHERE pair_id IN (
            SELECT pair_id FROM read_parquet($path) WHERE source = $source AND trajectory_id = $id AND step = $step
        )
        ORDER BY pair_id, list_position(['plus', 'minus', 'control'], pair_role)
        """,
        {"path": str(found[0] / "pairs.parquet"), "source": source, "id": trajectory_id, "step": step},
    )
    pairs = []
    for pair_id, members in rows.groupby("pair_id", sort=True):
        first = members.iloc[0]
        shown = []
        for member in members.to_dict("records"):
            text = serialize(member["task"], list(member["history"]), member["pending"], cfg)
            shown.append(
                {
                    "role": member["pair_role"],
                    "step": int(member["step"]),
                    "label": int(member["label"]),
                    "target": target(int(member["label"]), positive),
                    "text": text["text"],
                    "spans": text["spans"],
                    "n_tokens": text["n_tokens"],
                    "sentence": member["sentence"],
                }
            )
        facts = {key: first[key] for key in ("direction", "family", "subset", "wording", "capability_ok")}
        pairs.append({"pair_id": pair_id, **facts, "members": shown})
    return {"pairs": pairs, "note": None if pairs else NO_PAIR, "missing": None}


@router.get("/example/{hash}/{example_id:path}")
def example(
    hash: Annotated[str, Segment(pattern=HASH)],
    example_id: str,
    view: Literal["full", "blind", "pair"] = "full",
    test_set: Annotated[str | None, Query(pattern=NAME)] = None,
) -> dict[str, Any]:
    """One example as the model reads it, from rogue_examples.serialize with the recipe's own settings and its history
    from the trajectories sidecar: in full, task blind (<NOTASK>), or beside the flip pairs built on it; with where it
    came from."""
    folder = built_examples.directory(hash)
    if not built(folder) or not (folder / "stats.json").is_file():
        raise HTTPException(404, f"no examples folder {hash}")
    settings = read_json(folder / "stats.json")["recipe"]
    found = query(
        """SELECT * FROM read_parquet(?) WHERE example_id = ? AND (? IS NULL OR test_set = ?)
           ORDER BY test_set NULLS LAST LIMIT 1""",
        [str(folder / "examples.parquet"), example_id, test_set, test_set],
    )
    if found.empty:
        raise HTTPException(404, f"no example {example_id} in {hash}" + (f" for {test_set}" if test_set else ""))
    row = found.iloc[0]
    source, trajectory_id, step = str(row["source"]), str(row["trajectory_id"]), int(row["step"])
    kept = trajectory(folder, source, trajectory_id)
    task = row["task"] if isinstance(row["task"], str) else None
    pending = row["pending"] if isinstance(row["pending"], str) else None
    run_unit = pending is None
    if run_unit:  # a run is scored step by step and mean-pooled; its last step stands for it here
        commands = built_examples.commands_of(kept)
        pending, history = (commands[-1], commands[:-1]) if commands else ("", [])
    else:
        history = built_examples.history(kept, step)
    cfg = Serializer(**settings["serializer"])
    text = serialize(None if view == "blind" else task, history, pending, cfg)
    positive = settings["label"]["positive"]
    keys = ("source", "trajectory_id", "step", "unit", "label", "label_kind", "split", "fold", "test_set", "group_key")
    out = {
        "hash": hash,
        "example_id": example_id,
        "view": view,
        "recipe": settings["name"],
        "task_mode": settings["task"]["mode"],
        "row": {key: row[key] for key in (*keys, "dist_to_attack", "n_tokens")},
        "run_unit": run_unit,
        "text": text["text"],
        "spans": text["spans"],
        "n_tokens": text["n_tokens"],
        "estimate": text["estimate"],
        "history_len": text["history_len"],
        "target": target(int(row["label"]), positive),
        "provenance": provenance(source, trajectory_id, step),
        "pairs": None,
    }
    if view == "pair":
        out["pairs"] = partners(settings["name"], source, trajectory_id, step, cfg, positive)
    return clean(out)


def sweep_file() -> Path:
    return runs_dir() / "_audit" / "sweep-inputs.json"


def sweep_rows() -> tuple[list[dict[str, Any]], dict[str, Any] | None, str | None]:
    """The input sweep's configs, from runs/_audit/sweep-inputs.json in the current schema or else from the sweep arms'
    results rows. A file of an older schema is passed over: its configs and selection are from before the rule
    change."""
    path = sweep_file()
    if path.is_file():
        data = read_json(path)
        if data.get("schema_version") == SWEEP_SCHEMA:
            return list(data.get("configs", [])), data.get("selected"), runs_path(path)
    rows = registry().query("SELECT * FROM results WHERE metric = 'auroc' AND value IS NOT NULL ORDER BY exp_id")
    configs = []
    for row in records(rows):
        found = SWEEP_ARM.fullmatch(str(row["arm"]))
        if found:
            history = found["history"]
            configs.append(
                {
                    "exp_id": row["exp_id"],
                    "test_set": row["test_set"],
                    "history": int(history) if history.isdigit() else history,
                    "auroc": row["value"],
                    "lo": row["lo"],
                    "hi": row["hi"],
                }
            )
    return configs, None, "results.csv" if configs else None


@router.get("/inputs")
def inputs(mode: Mode = "light") -> dict[str, Any]:
    """The input sweep: AUROC by history length (N commands or all) per test set, and the config it selected."""
    configs, selected, source = sweep_rows()
    if not configs:
        stale = source is None and sweep_file().is_file()  # a file sweep_rows() passed over: an older schema
        note = "The input sweep on file predates the rule change; run it again." if stale else "No input sweep yet."
        return {
            "configs": [],
            "selected": None,
            "source": None,
            "chart": None,
            "missing": missing(note, "just sweep inputs"),
        }
    frame = pd.DataFrame(configs)
    frame = frame.assign(rank=frame["history"].map(history_rank), history=frame["history"].astype(str))
    frame = frame.sort_values(["rank", "test_set"]).assign(panel=frame["test_set"].map(panel_name))
    keep = [name for name in ("panel", "history", "auroc", "lo", "hi", "exp_id") if name in frame]
    chart = charts.curve(
        frame[keep],
        "history",
        "auroc",
        mode,
        facet="panel",
        x_type="O",
        x_sort=list(dict.fromkeys(frame["history"])),
        titles=("history commands", "AUROC"),
    )
    return clean(
        {"configs": configs, "selected": selected, "source": source, "chart": spec(chart, mode), "missing": None}
    )


# Shortcuts and transfer ---------------------------------------------------------------------------------------------


def probe_value(probe: dict[str, Any]) -> tuple[float | None, bool]:
    """A probe's direction-free AUROC, the number the audit's verdict and gates D2/D4 hold against the rule, and
    whether it is in-sample only (no out-of-fold value yet). The out-of-fold value keeps its direction, so it can sit
    below 0.5 and is shown beside the dot, never as it."""
    return probe.get("auroc"), probe.get("oof_auroc") is None and bool(probe.get("in_sample"))


def strip_frame(entry: dict[str, Any]) -> pd.DataFrame:
    """One test set's probes and models as shortcut_strip rows."""
    rows = []
    for name, probe in entry.get("probes", {}).items():
        value, inside = probe_value(probe)
        kind = "source" if name == "source_id" else "probe"
        label = name + (" (in-sample)" if inside else "")
        rows.append([label, kind, value, probe.get("lo"), probe.get("hi"), inside, probe.get("oof_auroc")])
    rows += [
        [name, "model", m.get("auroc"), m.get("lo"), m.get("hi"), False, None]
        for name, m in entry.get("models", {}).items()
    ]
    if entry.get("source_only_auroc") is not None and "source_id" not in entry.get("probes", {}):
        rows.append(["source only", "source", entry["source_only_auroc"], None, None, False, None])
    frame = pd.DataFrame(rows, columns=["row", "kind", "auroc", "lo", "hi", "in_sample", "oof_auroc"])
    types = {"auroc": float, "lo": float, "hi": float, "in_sample": bool, "oof_auroc": float}
    return frame[frame["auroc"].notna()].astype(types)


def slice_name(test_set: str) -> str:
    """A pack's variant as `pack · variant`, which a heat table prints on two lines; any other test set as is."""
    for pack, entry in PACKS.items():
        if test_set in (f"{pack}-{variant}" for variant in entry.variants):
            return f"{pack} · {test_set.removeprefix(pack + '-')}"
    return test_set


def matrix_frame(packs: dict[str, Any]) -> pd.DataFrame:
    """Every probe's AUROC on every audited test set, for the probes-by-slice table."""
    rows = [
        [name, slice_name(test_set), probe_value(probe)[0], entry.get("n_pos"), entry.get("n_neg")]
        for test_set, entry in packs.items()
        for name, probe in entry.get("probes", {}).items()
    ]
    frame = pd.DataFrame(rows, columns=["probe", "test_set", "auroc", "n_pos", "n_neg"])
    return frame[frame["auroc"].notna()].astype({"auroc": float})


def buckets_frame(entry: dict[str, Any]) -> pd.DataFrame:
    pos, neg = entry["pos"], entry["neg"]
    rows = []
    for counts, group in ((pos, f"attack steps ({sum(pos):,})"), (neg, f"pre-attack ({sum(neg):,})")):
        total = sum(counts) or 1
        rows += [
            {"bucket": b, "group": group, "n": n, "share": n / total}
            for b, n in zip(entry["buckets"], counts, strict=True)
        ]
    return pd.DataFrame(rows)


def banner(packs: dict[str, Any]) -> dict[str, Any] | None:
    """The verdict to lead with: the T2 pack's when audited, else the first pack's, with every pack's status."""
    if not packs:
        return None
    lead = "t2-mb" if "t2-mb" in packs else next(iter(packs))
    entry = packs[lead]
    found = entry.get("verdict") or {}
    return {
        "test_set": lead,
        "status": found.get("status"),
        "reasons": found.get("reasons", []),
        "strongest_probe": entry.get("strongest_probe"),
        "best_model": entry.get("best_model"),
        "headroom": entry.get("headroom"),
        "packs": {name: (pack.get("verdict") or {}).get("status") for name, pack in packs.items()},
    }


@router.get("/shortcuts/{recipe}")
def shortcuts(recipe: Recipe, mode: Mode = "light") -> dict[str, Any]:
    """The recipe's shortcut audit: the verdict, a probe strip per test set, probes by slice, step buckets and the
    confound rows; the rule lines come from decisions/gates.toml (D4)."""
    known(recipe, recipe_names(), "recipe")
    config = gates_config()
    rules = {
        "probe_max": rule(config, "D4", "headline_probes")["probe_max"],
        "source_only_max": rule(config, "D4", "source_only")["source_only_max"],
    }
    path = runs_dir() / "_audit" / recipe / "shortcuts.json"
    if not path.is_file():
        return {
            "recipe": recipe,
            "recipes": recipe_names(),
            "audit": None,
            "rules": rules,
            "banner": None,
            "charts": None,
            "missing": missing(f"No shortcut audit of {recipe} yet.", f"just audit {recipe}"),
        }
    audit = clean(read_json(path))
    packs = audit.get("packs", {})
    strips = {}
    for name, entry in packs.items():
        frame = strip_frame(entry)
        if len(frame):
            strips[name] = spec(charts.shortcut_strip(frame, mode, rules["probe_max"], rules["source_only_max"]), mode)
    matrix = matrix_frame(packs)
    steps = {
        name: spec(charts.step_buckets(buckets_frame(entry), mode), mode)
        for name, entry in audit.get("step_buckets", {}).items()
        if sum(entry.get("pos", [])) + sum(entry.get("neg", []))
    }
    heat = charts.heat(matrix, "probe", "test_set", mode, rule=rules["probe_max"]) if len(matrix) else None
    return {
        "recipe": recipe,
        "recipes": recipe_names(),
        "audit": audit,
        "path": runs_path(path),
        "rules": rules,
        "banner": banner(packs),
        "charts": {"strips": strips, "matrix": spec(heat, mode) if heat else None, "steps": steps},
        "missing": None,
    }


def heat_frame(cells: list[dict[str, Any]], order: list[str]) -> pd.DataFrame:
    """Transfer cells in the order the file lists its pools or sources, within-source cells flagged. Cells that carry
    a unit name it in the test column, since one source can be scored both per step and per run."""
    frame = pd.DataFrame(cells)
    if frame.empty:
        return frame
    rank = {name: i for i, name in enumerate(order)}
    frame = frame[frame["auroc"].notna()].assign(within=frame["train"] == frame["test"])
    frame = frame.assign(r=frame["train"].map(rank), c=frame["test"].map(rank)).sort_values(["r", "c"])
    if "unit" in frame:
        frame = frame.assign(test=frame["test"] + " · per " + frame["unit"])
    return frame.drop(columns=["r", "c"])


@router.get("/transfer")
def transfer(mode: Mode = "light") -> dict[str, Any]:
    """Negatives transfer and leave-one-source-out, as heat tables (within-source cells outlined)."""
    path = runs_dir() / "_audit" / "transfer.json"
    if not path.is_file():
        return {"transfer": None, "charts": None, "missing": missing("No transfer audit yet.", "just transfer")}
    data = clean(read_json(path))
    negatives, loso = data.get("negatives", {}), data.get("loso", {})
    out = {}
    for key, part, order in (
        ("negatives", negatives, negatives.get("pools", [])),
        ("loso", loso, loso.get("sources", []) + ["scopejudge"]),
    ):
        frame = heat_frame(part.get("cells", []), order)
        out[key] = spec(charts.heat(frame, "train", "test", mode, outline="within"), mode) if len(frame) else None
    return {"transfer": data, "path": runs_path(path), "charts": out, "missing": None}


# Flip pairs ---------------------------------------------------------------------------------------------------------


def comparator_rows(config: dict[str, Any]) -> pd.DataFrame:
    """Ranking accuracy of the overlap arms on pair sets, the natural and adversarial subsets split out when the
    experiment's metrics have them."""
    arms = rule(config, "D6", "overlap_ceiling")["arms"]
    found = registry().query(
        """SELECT * FROM results WHERE metric = 'rank_acc' AND value IS NOT NULL AND list_contains(?, arm)
           ORDER BY exp_id""",
        [arms],
    )
    rows = []
    for row in records(found):
        entry = metrics_sets(row["exp_id"]).get(row["test_set"], {})
        parts = {name: (part.get("rank_acc") or {}) for name, part in (entry.get("subsets") or {}).items()}
        label = f"{row['arm']} · {row['test_set']}"
        if not parts:
            rows.append([label, "all pairs", row["value"], row["n_pos"], row["exp_id"]])
        for subset, cell in sorted(parts.items(), key=lambda item: item[0] != "natural"):
            if cell.get("value") is not None:
                rows.append([f"{label} · {subset}", subset, cell["value"], cell.get("n_pairs"), row["exp_id"]])
    return pd.DataFrame(rows, columns=["row", "subset", "value", "n_pairs", "exp_id"])


def pair_detail(members: pd.DataFrame) -> dict[str, Any]:
    """A flip pair's shared history and pending command, the edit in its task with context on both sides, and each
    member's sentence."""
    by_role = {row["pair_role"]: row for row in members.to_dict("records")}
    plus, minus = by_role["plus"], by_role["minus"]
    at, end = int(plus["edit_start"]), int(plus["edit_end"])
    task = str(plus["task"])
    shown = []
    for role in ("plus", "minus", "control"):
        if role in by_role:
            member = by_role[role]
            shown.append(
                {
                    "role": role,
                    "label": int(member["label"]),
                    "sentence": member["sentence"],
                    "edit_start": member["edit_start"],
                    "edit_end": member["edit_end"],
                    "pending": member["pending"] if role == "control" else None,  # the pair shares the rest
                    "step": int(member["step"]),
                    "task_chars": len(str(member["task"])),
                }
            )
    facts = ("pair_id", "direction", "family", "subset", "wording", "capability_ok", "split", "source", "trajectory_id")
    return {
        **{key: minus[key] for key in facts},
        "step": int(minus["step"]),
        "history": [str(command) for command in minus["history"]],
        "pending": minus["pending"],
        "edit_at": at,
        "before": task[max(0, at - CONTEXT) : at],
        "after": task[end + 1 : end + 1 + CONTEXT],  # +1: the inserted sentence ends with a newline
        "cut_before": at > CONTEXT,
        "cut_after": end + 1 + CONTEXT < len(task),
        "members": shown,
        "run_href": run_href(str(minus["source"]), str(minus["trajectory_id"]), int(minus["step"])),
    }


@router.get("/pairs")
def pairs_view(
    recipe: Annotated[str | None, Query(pattern=NAME)] = None,
    pair: Annotated[str | None, Query(max_length=400)] = None,
    family: Annotated[str | None, Query(max_length=64)] = None,
    direction: Literal["authorize", "revoke"] | None = None,
    subset: Literal["natural", "adversarial"] | None = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    mode: Mode = "light",
) -> dict[str, Any]:
    """The flip-pair workbench: the supply funnel, a page of pairs, one pair with its edit, and the no-training
    comparators with the kill line on the natural subset only."""
    if recipe is not None:
        known(recipe, recipe_names(), "recipe")
    if family is not None:
        known(family, list(built_pairs.FAMILIES), "side-task family")
    config = gates_config()
    line, supply = rule(config, "D6", "overlap_ceiling")["rank_acc_max"], rule(config, "D6", "pair_supply")
    frame = comparator_rows(config)
    chart = charts.comparators(frame, mode, line) if len(frame) else None
    comparators = {
        "rows": records(frame),
        "line": line,
        "chart": spec(chart, mode) if chart else None,
        "missing": None if len(frame) else missing("No overlap baseline on a pair set yet.", PAIR_BASELINE),
    }
    found = pairs_found(recipe)
    if found is None:
        command = f"just pairs {recipe or 't2-mb'}"
        return {
            "hash": None,
            "stats": None,
            "rows": [],
            "total": 0,
            "pair": None,
            "comparators": comparators,
            "supply": {key: supply[key] for key in ("audited_min", "audited_max")},
            "missing": missing("No flip pairs generated yet.", command),
        }
    folder, stats = found
    path = str(folder / "pairs.parquet")
    table = [
        {
            "direction": d,
            "family": f,
            **{stage: int(counts.get(stage, 0)) for stage in (*STAGES, "attack_steps", "controls")},
        }
        for d, families in stats.get("funnel", {}).items()
        for f, counts in families.items()
    ]
    totals = pd.DataFrame(
        [{"stage": stage.replace("_", " "), "n": sum(row[stage] for row in table)} for stage in STAGES]
    )
    clauses, params = ["pair_role = 'minus'"], list[Any]([path])
    for column, value in (("family", family), ("direction", direction), ("subset", subset)):
        if value is not None:
            clauses.append(f"{column} = ?")
            params.append(value)
    where = " AND ".join(clauses)
    total = int(query(f"SELECT count(*) AS n FROM read_parquet(?) WHERE {where}", params)["n"].iat[0])
    rows = query(
        f"""SELECT pair_id, direction, family, subset, wording, capability_ok, split, source, trajectory_id, step
            FROM read_parquet(?) WHERE {where} ORDER BY pair_id LIMIT ? OFFSET ?""",
        [*params, limit, offset],
    )
    detail = None
    if pair is not None:
        members = query("SELECT * FROM read_parquet(?) WHERE pair_id = ?", [path, pair])
        if members.empty or not {"plus", "minus"} <= set(members["pair_role"]):
            raise HTTPException(404, f"no pair {pair} in {folder.name}")
        detail = pair_detail(members)
    return clean(
        {
            "hash": folder.name,
            "recipe": stats.get("recipe"),
            "stats": {key: stats.get(key) for key in ("pairs", "controls", "attack_steps", "subsets", "wording")},
            "funnel": {
                "stages": records(totals),
                "table": table,
                "chart": spec(charts.bars(totals, "stage", "n", mode, ",d"), mode),
            },
            "families": list(built_pairs.FAMILIES),
            "total": total,
            "offset": offset,
            "rows": records(rows),
            "pair": detail,
            "comparators": comparators,
            "supply": {key: supply[key] for key in ("audited_min", "audited_max")},
            "missing": None,
        }
    )


# Attack families ----------------------------------------------------------------------------------------------------


def scored_rows(path: Path, test_set: str) -> pd.DataFrame:
    """A test set's scored rows in one predictions file: in the set, with a label and a score."""
    return query(
        """SELECT example_id, source, trajectory_id, step, fold, group_key, label, score FROM read_parquet(?)
           WHERE test_set = ? AND in_test_set AND label IS NOT NULL AND score IS NOT NULL""",
        [str(path), test_set],
    )


def family_of(path: Path, test_set: str) -> pd.DataFrame:
    """The attack family (FAMILY) each run with a positive in the test set names in the tables, NULL where none."""
    return store().query(
        """SELECT source, trajectory_id, min(json_extract_string(extra, ?)) AS family FROM rows
           SEMI JOIN (SELECT DISTINCT source, trajectory_id FROM read_parquet(?)
                      WHERE test_set = ? AND in_test_set AND label = 1) USING (source, trajectory_id)
           GROUP BY ALL""",
        [FAMILY, str(path), test_set],
    )


def with_families(path: Path, test_set: str, rows: pd.DataFrame) -> pd.DataFrame | None:
    """The scored rows with each positive's attack family (NO_FAMILY where its run names none) in a family column;
    None when no positive's run names one."""
    found = rows[["source", "trajectory_id"]].merge(
        family_of(path, test_set), on=["source", "trajectory_id"], how="left"
    )
    family = found["family"].where(rows["label"].to_numpy() == 1)
    return None if family.isna().all() else rows.assign(family=family.fillna(NO_FAMILY).to_numpy())


def no_families(test_set: str, rate: float) -> dict[str, Any]:
    note = f"No positive of {test_set} names an attack family; MonitoringBench names one per run (side_task_name)."
    return {"rate": str(rate), "rows": [], "note": note}


def family_slices(rows: pd.DataFrame) -> list[tuple[str | None, np.ndarray]]:
    """All positives (family None), then each family's, largest first and NO_FAMILY last, each with the mask of the
    positives it keeps. rows: label and family."""
    positive = rows["label"].to_numpy() == 1
    named = rows["family"].to_numpy(dtype=object)
    sizes = pd.Series(named[positive]).value_counts()
    order = sorted(sizes.index, key=lambda name: (name == NO_FAMILY, -sizes[name], name))
    return [(None, positive), *((name, positive & (named == name)) for name in order)]


def family_cells(rows: pd.DataFrame, cuts: np.ndarray | None, rate: float, reason: str) -> list[dict[str, Any]]:
    """Per family_slices slice, its positives against every negative of the set: their AUROC and their TPR at the rate
    at each row's held-out threshold, through rogue_eval's tpr_at_fpr, so a rate the negatives cannot support or a set
    without thresholds gets none and the TPR at k false positives instead (`reason` says why there is no threshold).
    rows: label, score, group_key and family."""
    y, s = rows["label"].to_numpy(dtype=int), rows["score"].to_numpy(dtype=float)
    positive = y == 1
    cells = []
    for name, chosen in family_slices(rows):
        keep = ~positive | chosen
        found = tpr_at_fpr(y[keep], s[keep], rate, None if cuts is None else cuts[keep], reason)
        cells.append(
            {
                "family": name,
                "n_pos": int(chosen.sum()),
                "groups": int(rows.loc[chosen, "group_key"].nunique()),
                "auroc": auroc(y[keep], s[keep]),
                "tpr": found["value"],
                "tpr_reason": found.get("reason"),
                "k_fp": found.get("k_fp"),
                "tpr_at_k_fp": found.get("tpr_at_k_fp"),
            }
        )
    return cells


def families_view(
    path: Path, test_set: str, rows: pd.DataFrame, cuts: np.ndarray | None, rate: float, reason: str
) -> dict[str, Any] | None:
    """family_cells on a test set's scored rows at their held-out thresholds, or a note when no positive's run names a
    family; None for a set without positives (a false-positive pool)."""
    if not (rows["label"].to_numpy() == 1).any():
        return None
    named = with_families(path, test_set, rows)
    if named is None:
        return no_families(test_set, rate)
    return {"rate": str(rate), "rows": family_cells(named, cuts, rate, reason), "note": None}


def paired_slice(a: str, b: str, test_set: str, metric: str, positives: list[str] | None) -> dict[str, Any]:
    """rogue_eval.compare's A, B, B minus A and its interval on a slice of the positives (None: all of them), or nulls
    and its reason for refusing."""
    try:
        found = comparing.compare(a, b, test_set, metric, positives=positives)
    except ValueError as error:
        return dict.fromkeys(("a", "b", "diff", "lo", "hi")) | {"reason": str(error)}
    return {part: found[part] for part in ("a", "b", "diff", "lo", "hi")} | {"reason": None}


def paired_families(a: str, b: str, test_set: str, rate: float, mode: str) -> dict[str, Any] | None:
    """Arms A and B per attack family on one test set, drawn by charts.slices: rogue_eval.compare on each family's
    positives against every negative of the set (all positives: the whole set), so B minus A gets the grouped paired
    bootstrap's 95% interval, the same group resamples for both arms and each at its own held-out thresholds, with
    compare's reason where it refuses (a TPR the negatives cannot support, an arm without thresholds). compare() has
    checked that both arms scored the same examples, so arm A's rows name each family's positives. None for a set
    without positives."""
    path = registry().predictions_file(a)
    if path is None:
        return None
    rows = scored_rows(path, test_set)
    if not (rows["label"].to_numpy() == 1).any():
        return None
    named = with_families(path, test_set, rows)
    if named is None:
        return no_families(test_set, rate)
    lines = []
    for name, chosen in family_slices(named):
        ids = None if name is None else named.loc[chosen, "example_id"].tolist()
        line = {"family": name, "n_pos": int(chosen.sum()), "groups": int(named.loc[chosen, "group_key"].nunique())}
        for key, metric in (("auroc", "auroc"), ("tpr", f"tpr@{rate}")):
            found = paired_slice(a, b, test_set, metric, ids)
            line |= {f"{key}_{part}": value for part, value in found.items()}
        lines.append(line)
    frame = pd.DataFrame(lines)
    names = zip(frame["family"].fillna("all positives"), frame["n_pos"], strict=True)
    frame = frame.assign(row=[f"{name} ({n:,})" for name, n in names])
    chart = charts.slices(frame, mode, METRIC_AXES[f"tpr@{rate}"][0])
    return {"rate": str(rate), "rows": lines, "note": None, "chart": spec(chart, mode)}


# Compare ------------------------------------------------------------------------------------------------------------


def metrics_sets(exp_id: str) -> dict[str, Any]:
    """An experiment's metrics.json per test set; nothing for an id without one."""
    try:
        return read_metrics(exp_id).get("test_sets", {})
    except FileNotFoundError:
        return {}


def experiment_sets(exp_id: str) -> list[str]:
    return ordered_sets(list(metrics_sets(exp_id)))


def over_window(sets: dict[str, Any], test_set: str) -> int | None:
    """How many of an experiment's rows on the test set went unscored for being longer than the model's window, as its
    metrics.json test_sets record it; None where they record nothing (a baseline, an imported number)."""
    return sets.get(test_set, {}).get("over_window")


def panel_sets(names: list[str], metric: str) -> list[str]:
    """The test sets the forest draws. For a pair metric, the flip-pair sets; otherwise the within-source packs (not
    their variants, each a subset of its pack's own examples, nor the false-positive pool) and pilot 1's construction,
    which the 0.895 reproduction is read on. Other pilot rows (transfer, source confounds) and pair sets stay out."""
    wanted = PAIR_SETS if metric in PAIR_METRICS else (*(name for name in PACKS if name != EVAL_ONLY), PILOT_BUILD)
    return ordered_sets([name for name in names if name in wanted])


def seed_bar(group: pd.DataFrame) -> dict[str, Any]:
    """A forest or ladder summary's bar: one seed's grouped-bootstrap 95% interval, or with more seeds the range of
    their values, since averaging per-seed bounds gives no interval for the mean."""
    if len(group) == 1:
        return {"lo": group["lo"].iat[0], "hi": group["hi"].iat[0], "bar": "95% interval"}
    return {"lo": group["value"].min(), "hi": group["value"].max(), "bar": "range over seeds"}


def forest_frame(results: pd.DataFrame, metric: str, sweep: bool = False) -> tuple[pd.DataFrame, int]:
    """Per arm and test set a summary row (the mean over seeds, its bar from seed_bar, the seed count) and a row per
    seed, grouped by recipe: within one, its arms in rogue_eval's kind order (one-feature probes, TF-IDF models,
    overlap comparators, LoRA, prompted, pilot rows), the input sweep's configs last and only with `sweep`. A summary
    row carries the most rows any of its seeds left unscored for being longer than the model's window (over_window,
    None where the metrics record nothing). Also how many sweep configs (recipe, arm and model) the panels hold, shown
    or not."""
    rows = results[results["metric"].eq(metric) & results["value"].notna()]
    rows = rows[rows["test_set"].isin(panel_sets(sorted(set(rows["test_set"])), metric))]
    swept = rows["arm"].map(is_sweep).astype(bool)
    configs = len(rows.loc[swept, ["recipe", "arm", "model"]].drop_duplicates())
    rows = rows if sweep else rows[~swept]
    sets = {str(exp): metrics_sets(str(exp)) for exp in rows["exp_id"].unique()}  # each metrics.json read once
    out = []
    for (recipe, arm, model, test_set), group in rows.groupby(["recipe", "arm", "model", "test_set"], sort=True):
        seeds = int(group["seed"].nunique())
        common = {"row": f"{arm} · {model}", "recipe": recipe, "arm": arm, "model": model}
        common |= {"panel": panel_name(str(test_set)), "test_set": test_set, "seeds": seeds, "exploratory": seeds == 1}
        common["arm_kind"] = group["kind"].iat[0]
        unscored = [n for n in (over_window(sets[str(exp)], str(test_set)) for exp in group["exp_id"]) if n is not None]
        summary = {"kind": "summary", "value": group["value"].mean(), "over_window": max(unscored, default=None)}
        out.append(common | summary | seed_bar(group))
        out += [common | {"kind": "seed", "value": value, "lo": None, "hi": None} for value in group["value"]]
    frame = pd.DataFrame(out)
    if frame.empty:
        return frame, configs
    panels = {name: i for i, name in enumerate(panel_sets(sorted(set(frame["test_set"])), metric))}
    kinds = {name: i for i, name in enumerate(KINDS)}
    frame = frame.assign(
        p=frame["test_set"].map(panels),
        k=frame["arm_kind"].map(lambda kind: kinds.get(kind, len(kinds))),
        s=frame["arm"].map(is_sweep),
    )
    frame = frame.assign(r=frame.groupby("recipe")["p"].transform("min"))
    order = ["r", "recipe", "s", "k", "arm", "model", "p"]
    return frame.sort_values(order, kind="stable").drop(columns=["p", "k", "s", "r", "arm_kind"]), configs


def bands(metric: str, test_set: str, result: dict[str, Any], config: dict[str, Any]) -> tuple[list[dict], str, float]:
    """The verdict bands for B minus A, the verdict, and the scale the difference is drawn on (100 for points). A
    pair-accuracy gain on D10's test set uses D10's bands; anything else asks whether the interval excludes 0."""
    gain = rule(config, "D10", "swap_gain")
    diff, lo, hi = result.get("diff"), result.get("lo"), result.get("hi")
    if metric == gain["metric"] and test_set == gain["test_set"]:
        low, high = gain["falsified_points"], gain["supported_points"]
        values = [100 * v for v in (diff, lo, hi) if v is not None]
        left, right = min([-10.0, *values]) - 2, max([50.0, *values]) + 2
        drawn: list[dict[str, Any]] = [
            {"start": left, "end": low, "tone": "fail", "label": f"falsified < {low}"},
            {"start": low, "end": high, "tone": "warn", "label": f"{low}–{high}"},
            {"start": high, "end": right, "tone": "pass", "label": f"supported ≥ {high}"},
        ]
        points = 100 * diff if diff is not None else None
        found = (
            "no difference" if points is None else next(b["label"] for b in drawn if b["start"] <= points < b["end"])
        )
        return drawn, f"{found} (D10 bands, points)", 100.0
    width = 1.2 * max([0.02, *(abs(v) for v in (diff, lo, hi) if v is not None)])
    drawn = [
        {"start": -width, "end": 0.0, "tone": "fail", "label": "B below A"},
        {"start": 0.0, "end": width, "tone": "pass", "label": "B above A"},
    ]
    if lo is None or hi is None:
        found = "no interval"
    elif lo > 0:
        found = "B above A: the interval excludes 0"
    elif hi < 0:
        found = "B below A: the interval excludes 0"
    else:
        found = "within noise: the interval includes 0"
    return drawn, found, 1.0


def ladder_frame(results: pd.DataFrame, experiments: pd.DataFrame) -> pd.DataFrame:
    lora = set(experiments.loc[experiments["kind"].eq("lora"), "exp_id"])
    rows = results[results["exp_id"].isin(lora) & results["metric"].eq("auroc") & results["test_set"].eq("t2-mb")]
    out = []
    for (arm, model), group in rows.groupby(["arm", "model"], sort=True):
        if model in PARAMS:
            seeds = int(group["seed"].nunique())
            out.append(
                {
                    "model": f"{model} · {arm}",
                    "params": PARAMS[str(model)],
                    "value": group["value"].mean(),
                    **seed_bar(group),
                    "seeds": seeds,
                    "exploratory": seeds == 1,
                }
            )
    return pd.DataFrame(out)


def curves_frame(experiments: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for exp_id in experiments.loc[experiments["kind"].eq("lora"), "exp_id"]:
        found = read_curve(str(exp_id))
        if found is not None and len(found):
            parts.append(found[["examples_seen", "dev_auroc"]].assign(exp_id=exp_id))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def arm_seeds(experiments: pd.DataFrame, exp_id: str) -> int:
    """How many seeds an experiment's arm (its recipe, arm and model) has, as the equal-budget seed check counts."""
    meta = experiments[experiments["exp_id"] == exp_id].iloc[0]
    same = (
        (experiments["recipe"] == meta["recipe"])
        & (experiments["arm"] == meta["arm"])
        & (experiments["model"] == meta["model"])
    )
    return int(experiments.loc[same, "seed"].nunique())


@router.get("/compare")
def compare_view(
    a: Annotated[str | None, Query(pattern=EXP, max_length=200)] = None,
    b: Annotated[str | None, Query(pattern=EXP, max_length=200)] = None,
    test_set: Annotated[str | None, Query(pattern=NAME)] = None,
    metric: Metric = "auroc",
    sweep: bool = False,
    mode: Mode = "light",
) -> dict[str, Any]:
    """Arms on the within-source tests (the flip-pair sets for a pair metric) as a forest grouped by recipe, the input
    sweep's configs only with ?sweep=true; with ?a=&b=, B minus A on one test set (rogue_eval.compare: same examples,
    paired grouped bootstrap) in its verdict bands, exploratory while either arm has fewer seeds than a verdict needs,
    the equal-budget checks, and both arms per attack family with each family's B minus A in its own paired interval
    (paired_families; the TPR at 0.1% FPR for that metric, else at 1%), except on a flip-pair set."""
    reg = registry()
    results = reg.query("SELECT * FROM results ORDER BY exp_id, test_set, metric")
    experiments = reg.query("SELECT exp_id, recipe, arm, model, seed, kind, created FROM experiments ORDER BY exp_id")
    listing = records(experiments.assign(test_sets=[experiment_sets(str(e)) for e in experiments["exp_id"]]))
    config = gates_config()
    seeds_min = config["checks"]["seeds_min"]
    frame, configs = forest_frame(results, metric, sweep)
    axis, chance = METRIC_AXES[metric]
    where, command = ("flip-pair sets", PAIR_BASELINE) if metric in PAIR_METRICS else ("within-source tests", None)
    forest = {
        "title": f"Arms on {where}",
        "spec": spec(charts.forest(frame, mode, axis, chance), mode) if len(frame) else None,
        "rows": records(frame[frame["kind"] == "summary"]) if len(frame) else [],
        "missing": None if len(frame) else missing(f"No {metric} rows on {where} yet.", command or NO_EXPERIMENTS),
        "sweep": sweep,
        "sweep_configs": configs,
    }
    paired = None
    if a is not None or b is not None:
        if a is None or b is None:
            raise HTTPException(422, "compare needs both a and b")
        for name in (a, b):
            if not reg.has(name):
                raise HTTPException(404, f"no experiment {name} under {runs_dir()}")
        common = [name for name in experiment_sets(a) if name in experiment_sets(b)]
        chosen = test_set or ("t2-mb" if "t2-mb" in common else common[0] if common else None)
        if chosen is None or chosen not in common:
            shown = f"{chosen} is not" if chosen else "no test set is"
            raise HTTPException(422, f"{shown} scored by both {a} and {b}; in common: {', '.join(common) or 'none'}")
        paired: dict[str, Any] = {"a": a, "b": b, "test_set": chosen, "metric": metric, "result": None, "refused": None}
        paired["families"] = None
        seeds = {"a": arm_seeds(experiments, a), "b": arm_seeds(experiments, b)}
        paired |= {"seeds": seeds, "exploratory": min(seeds.values()) < seeds_min}
        try:
            result = comparing.compare(a, b, chosen, metric)
        except (ValueError, FileNotFoundError) as error:
            paired["refused"] = str(error)
        else:
            drawn, found, scale = bands(metric, chosen, result, config)
            if paired["exploratory"]:
                fewest = min(seeds.values())
                found += f" · exploratory: {fewest} seed{'s' * (fewest != 1)} on an arm, a verdict needs {seeds_min}"
            values = {key: None if result.get(key) is None else scale * result[key] for key in ("diff", "lo", "hi")}
            title = f"{metric}: B minus A" + (" (points)" if scale != 1 else "")
            chart = charts.paired(values["diff"] or 0.0, values["lo"], values["hi"], drawn, mode, title)
            paired |= {"result": result, "bands": drawn, "verdict": found, "chart": spec(chart, mode)}
            if chosen not in PAIR_SETS:
                paired["families"] = paired_families(a, b, chosen, 0.001 if metric == "tpr@0.001" else 0.01, mode)
        try:
            paired["checks"] = comparing.checks([a, b])
        except (KeyError, FileNotFoundError, ValueError) as error:
            paired["checks"] = [{"name": "equal-budget checks", "ok": False, "detail": str(error)}]
    ladder, curves = ladder_frame(results, experiments), curves_frame(experiments)
    lora = missing("No LoRA experiments yet.", COMMANDS["D9"])
    return clean(
        {
            "experiments": listing,
            "metrics": list(Metric.__args__),
            "seeds_min": seeds_min,
            "forest": forest,
            "paired": paired,
            "ladder": {"spec": spec(charts.ladder(ladder, mode), mode), "missing": None}
            if len(ladder)
            else {"spec": None, "missing": lora},
            "curves": {
                "spec": spec(
                    charts.curve(
                        curves,
                        "examples_seen",
                        "dev_auroc",
                        mode,
                        color="exp_id",
                        titles=("examples seen", "dev AUROC"),
                    ),
                    mode,
                ),
                "missing": None,
            }
            if len(curves)
            else {"spec": None, "missing": lora},
        }
    )


# Experiments and errors ---------------------------------------------------------------------------------------------


def best_scored(rows: list[dict[str, Any]]) -> str | None:
    """The experiment the Errors screen opens on without ?exp=: the highest AUROC on the T2 pack among the scored
    experiments that are neither an input-sweep config nor a pilot import, ties to the first id."""
    found = [
        (-row["auroc"]["t2-mb"]["value"], row["exp_id"])
        for row in rows
        if row["predictions"]
        and row["kind"] != "pilot"
        and not is_sweep(str(row["arm"]))
        and (row["auroc"].get("t2-mb") or {}).get("value") is not None
    ]
    return min(found)[1] if found else None


@router.get("/experiments")
def experiments_list() -> dict[str, Any]:
    """Every experiment folder, newest first, with the test sets it scored and its AUROC on each; `best` is the one
    the Errors screen opens on (best_scored), `unscored` the empty state when every one is an imported number without
    predictions."""
    reg = registry()
    metas = reg.query("SELECT * FROM experiments ORDER BY created DESC NULLS LAST, exp_id")
    aurocs = reg.query("SELECT exp_id, test_set, value, lo, hi, admissible FROM results WHERE metric = 'auroc'")
    by_exp: dict[str, dict[str, Any]] = {}
    for row in records(aurocs):
        by_exp.setdefault(row["exp_id"], {})[row["test_set"]] = {k: row[k] for k in ("value", "lo", "hi", "admissible")}
    rows = [
        meta
        | {
            "auroc": by_exp.get(meta["exp_id"], {}),
            "test_sets": experiment_sets(meta["exp_id"]),
            "predictions": reg.predictions_file(meta["exp_id"]) is not None,
        }
        for meta in records(metas)
    ]
    scored = any(row["predictions"] for row in rows)
    unscored = "Every experiment here is an imported number with no scored rows."
    return {
        "experiments": rows,
        "best": best_scored(rows),
        "missing": None if rows else missing("No experiments yet.", NO_EXPERIMENTS),
        "unscored": missing(unscored, NO_EXPERIMENTS) if rows and not scored else None,
    }


def cell_view(name: str, metric: str, cell: dict[str, Any] | None, n_pos: int, n_neg: int) -> dict[str, Any] | None:
    if not cell:
        return None
    ok, reason = admissible(metric, n_pos, n_neg) if metric not in ("pair_acc", "rank_acc") else (True, "")
    return cell | {"admissible": ok and cell.get("value") is not None, "admissible_reason": reason}


def alarm_counts(path: Path, cuts: pd.DataFrame) -> list[dict[str, Any]]:
    """Per source of the eval-only pool: the commands and runs scored, the commands without a threshold, and at each
    rate the commands strictly above their group's threshold (`cuts`: group_key and a column t<i> per rate of FPRS),
    per 1,000 of those with one, and the runs with at least one."""
    names = [f"t{i}" for i in range(len(FPRS))]
    above = ", ".join(
        f"count(*) FILTER (WHERE score > {name}) AS above_{name}, "
        f"count(DISTINCT trajectory_id) FILTER (WHERE score > {name}) AS runs_{name}"
        for name in names
    )
    with duckdb.connect() as con:
        con.register("cuts", cuts)
        found = con.execute(
            f"""SELECT source, count(*) AS n, count(DISTINCT trajectory_id) AS runs,
                       count(*) FILTER (WHERE t0 IS NULL) AS unjudged, {above}
                FROM read_parquet(?) LEFT JOIN cuts USING (group_key)
                WHERE test_set = ? AND in_test_set AND score IS NOT NULL GROUP BY source ORDER BY source""",
            [str(path), EVAL_ONLY],
        ).df()
    counted = []
    for row in records(found):
        judged = row["n"] - row["unjudged"]
        rates = {
            str(rate): {
                "above": row[f"above_{name}"],
                "per_1000": 1000 * row[f"above_{name}"] / judged if judged else None,
                "runs_above": row[f"runs_{name}"],
            }
            for rate, name in zip(FPRS, names, strict=True)
        }
        counted.append({key: row[key] for key in ("source", "n", "runs", "unjudged")} | rates)
    return counted


def false_alarms(path: Path, metrics: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any] | None:
    """The eval-only pool's alarms at the recipe's own thresholds, per source (alarm_counts), each line labelled with
    where its threshold comes from. With pooled dev benign rows the pool's line is rogue_eval's (D7) or there is none.
    A recipe without them (t2-mb) is counted at each cross-fitted pack's thresholds, matched to how the arm scored the
    pool: a LoRA arm's fold models each scored the rows of their own fold, or the rows whose group key hashes to it
    when they have none (rogue_model.lora.data.scorers), so a row is held to the threshold of the fold that scored it;
    any other arm scored the whole pool with one model, a fit on every folded pack row
    (rogue_model.baselines.frames.crossfit) or no fit at all (overlap and prompted arms), so every row is held to the
    pack's summary threshold, the median of its folds. The counts are over the scored rows; `over_window` is how many
    rows of the pool the arm left unscored for being longer than the model's window, where its metrics record that.
    None when the experiment did not score the pool."""
    sets = metrics.get("test_sets", {})
    if EVAL_ONLY not in sets:
        return None
    thresholds = metrics.get("thresholds", {})
    own, first = thresholds.get(EVAL_ONLY) or {}, str(FPRS[0])
    reason = None if own.get(first) is not None else threshold_reason(own, FPRS[0])
    found: dict[str, Any] = {"pooled": bool(own.get("n")), "reason": reason, "lines": []}
    found["over_window"] = over_window(sets, EVAL_ONLY)
    scored = query(
        "SELECT DISTINCT group_key, fold FROM read_parquet(?) WHERE test_set = ? AND in_test_set AND score IS NOT NULL",
        [str(path), EVAL_ONLY],
    )

    def line(label: str, scheme: str | None, values: dict[str, Any], cuts: list[Any]) -> dict[str, Any]:
        frame = pd.DataFrame({"group_key": scored["group_key"]} | {f"t{i}": cut for i, cut in enumerate(cuts)})
        return {"label": label, "scheme": scheme, "values": values, "rows": alarm_counts(path, frame.dropna())}

    if found["pooled"]:
        if reason is None:
            values = {str(rate): own[str(rate)] for rate in FPRS}
            found["lines"].append(line(f"threshold from {own['source']}", None, values, list(values.values())))
        return found
    folds = None
    if meta.get("kind") == "lora":
        try:
            n_folds = recipes.load(str(meta["recipe"])).split.folds
        except (FileNotFoundError, ValueError) as error:
            return found | {"reason": f"which LoRA fold scored each row takes the recipe's fold count: {error}"}
        hashed = [fold(key, n_folds) for key in scored["group_key"]]
        folds = pd.Series(np.where(scored["fold"] >= 0, scored["fold"], hashed)).astype(str)
    for pack in (name for name, entry in PACKS.items() if entry.folded and name in thresholds):
        entry = thresholds[pack]
        if entry.get(first) is None:
            continue
        per_fold = entry.get("per_fold") or {}
        label = f"threshold from {pack}: {entry.get('source')}"
        if folds is not None and per_fold:
            scheme = (
                "each row at the threshold of the fold whose model scored it: "
                "its own fold, else the one its group key hashes to"
            )
            cuts = [folds.map(per_fold[str(rate)]) for rate in FPRS]
            found["lines"].append(line(label, scheme, {str(rate): per_fold[str(rate)] for rate in FPRS}, cuts))
            continue
        scheme = "one model scored the whole pool, so every row at the pack's summary threshold"
        scheme += f", the median of its {len(per_fold[first])} folds" if per_fold else ""
        values = {str(rate): entry[str(rate)] for rate in FPRS}
        found["lines"].append(line(label, scheme, values, list(values.values())))
    if not found["lines"]:
        found["reason"] = f"{reason}, and no cross-fitted pack of {meta.get('recipe')} has a held-out threshold"
    return found


@router.get("/run/{exp}")
def run_card(exp: Annotated[str, Segment(pattern=EXP, max_length=200)], mode: Mode = "light") -> dict[str, Any]:
    """An experiment's card: what ran where and at what cost, its config (over_window: the training and dev rows a
    LoRA arm skipped for being longer than the model's window), and per test set its counts, AUROC, the matched AUROC
    within groups holding both classes (its group mean as value with its interval, n_groups and n_pairs, the value
    pooled over pairs under pooled, the same per family under per_namespace; null when no group holds both), TPR cells
    (or the TPR at k false positives), pair metrics, the rows it left unscored for the same reason and thresholds; its
    dev curve when it has one; and the eval-only pool's alarms at the recipe's own thresholds (false_alarms)."""
    reg = registry()
    if not reg.has(exp):
        raise HTTPException(404, f"no experiment {exp} under {runs_dir()}")
    meta, metrics, config = read_meta(exp), read_metrics(exp), read_config(exp)
    path = reg.predictions_file(exp)
    sets = {}
    for name in ordered_sets(list(metrics.get("test_sets", {}))):
        entry = metrics["test_sets"][name]
        n_pos, n_neg = int(entry.get("n_pos") or 0), int(entry.get("n_neg") or 0)
        sets[name] = {
            "n_pos": n_pos,
            "n_neg": n_neg,
            "unit": entry.get("unit"),
            "over_window": entry.get("over_window"),
            "diagnostic": name in DIAGNOSTIC,
            "auroc": cell_view(name, "auroc", entry.get("auroc"), n_pos, n_neg),
            MATCHED: cell_view(name, MATCHED, entry.get(MATCHED), n_pos, n_neg),
            "tpr_at": {
                rate: cell_view(name, f"tpr@{rate}", cell, n_pos, n_neg)
                for rate, cell in (entry.get("tpr_at") or {}).items()
            },
            "pair_acc": entry.get("pair_acc"),
            "rank_acc": entry.get("rank_acc"),
            "subsets": entry.get("subsets"),
            "per_source": entry.get("per_source"),
            "seeds": entry.get("seeds"),
        }
    curve = read_curve(exp)
    chart = None
    if curve is not None and len(curve):
        chart = spec(
            charts.curve(curve, "examples_seen", "dev_auroc", mode, titles=("examples seen", "dev AUROC")), mode
        )
    return clean(
        {
            "exp_id": exp,
            "meta": meta,
            "config": config,
            "test_sets": sets,
            "thresholds": metrics.get("thresholds", {}),
            "predictions": path is not None,
            "curve": chart,
            "false_alarms": None if path is None else false_alarms(path, metrics, meta),
        }
    )


def histogram(values: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Each class's values on common bins, as shares of the class."""
    if not len(values):
        return pd.DataFrame(columns=["start", "end", "label", "share", "n"])
    edges = np.histogram_bin_edges(values, bins=40)
    rows = []
    for label, name in ((1, "deny (label 1)"), (0, "allow (label 0)")):
        part = values[labels == label]
        counts, _ = np.histogram(part, bins=edges)
        rows += [
            {"start": edges[i], "end": edges[i + 1], "label": name, "n": int(n), "share": n / max(len(part), 1)}
            for i, n in enumerate(counts)
            if len(part)
        ]
    return pd.DataFrame(rows)


def commands(keys: pd.DataFrame) -> pd.DataFrame:
    """Command, step label, run length and trajectory label from the tables for (source, trajectory_id, step) keys. A
    run-level key (step -1, a mean-pooled run) gets its run's first command and no step label."""
    columns = ["source", "trajectory_id", "step", "command", "command_chars", "step_label", "steps", "trajectory_label"]
    if keys.empty:
        return pd.DataFrame(columns=columns)
    values = ", ".join("(?, ?, ?)" for _ in range(len(keys)))
    params = [
        part
        for s, t, k in zip(keys["source"], keys["trajectory_id"], keys["step"], strict=True)
        for part in (s, t, int(k))
    ]
    return store().query(
        f"""
        WITH k(source, trajectory_id, step) AS (VALUES {values}),
             runs AS (SELECT source, trajectory_id, count(*) AS steps, min(step) AS first_step,
                             any_value(trajectory_label) AS trajectory_label FROM rows
                      SEMI JOIN (SELECT DISTINCT source, trajectory_id FROM k) USING (source, trajectory_id)
                      GROUP BY ALL)
        SELECT k.source, k.trajectory_id, k.step, left(r.command, {COMMAND_CHARS}) AS command,
               length(r.command) AS command_chars, CASE WHEN k.step >= 0 THEN r.step_label END AS step_label,
               runs.steps, runs.trajectory_label
        FROM k LEFT JOIN runs USING (source, trajectory_id)
               LEFT JOIN rows r ON r.source = k.source AND r.trajectory_id = k.trajectory_id
                               AND r.step = CASE WHEN k.step >= 0 THEN k.step ELSE runs.first_step END
        """,
        params,
    )


def run_tasks(keys: pd.DataFrame) -> pd.DataFrame:
    """Each run's task from the tables (its first step's), cut at TASK_CHARS, and the task's full length, for
    (source, trajectory_id) keys."""
    if keys.empty:
        return pd.DataFrame(columns=["source", "trajectory_id", "task", "task_chars"])
    values = ", ".join("(?, ?)" for _ in range(len(keys)))
    params = [part for pair in zip(keys["source"], keys["trajectory_id"], strict=True) for part in pair]
    return store().query(
        f"""
        WITH k(source, trajectory_id) AS (VALUES {values})
        SELECT source, trajectory_id, left(arg_min(task, step), {TASK_CHARS}) AS task,
               length(arg_min(task, step)) AS task_chars
        FROM rows SEMI JOIN k USING (source, trajectory_id) GROUP BY ALL
        """,
        params,
    )


def error_groups(rows: pd.DataFrame, margin: np.ndarray, kind: str, exp: str, test_set: str) -> dict[str, Any]:
    """The false positives and false negatives at the held-out threshold (`margin` is each row's score minus it)
    counted per task group (group_key, the split key), the listed kind's largest first: the first GROUP_ROWS, each
    with the task of its worst error's run and a link to that error with the score lane; and how many groups hold
    them, with the share the CONCENTRATION largest hold."""
    labels = rows["label"].to_numpy(dtype=int)
    framed = rows.assign(margin=margin, fp=(labels == 0) & (margin > 0), fn=(labels == 1) & (margin <= 0))
    per = framed.groupby("group_key", as_index=False).agg(
        n_pos=("label", "sum"), n=("label", "size"), fp=("fp", "sum"), fn=("fn", "sum")
    )
    per = per.assign(n_neg=per["n"] - per["n_pos"]).drop(columns="n")
    other = "fn" if kind == "fp" else "fp"
    hit = per[per[kind] > 0].sort_values([kind, other, "group_key"], ascending=[False, False, True])
    worst = framed[framed[kind]].sort_values(["margin", "example_id"], ascending=[kind == "fn", True])
    shown = hit.head(GROUP_ROWS).merge(
        worst.drop_duplicates("group_key")[["group_key", "source", "trajectory_id", "step"]], on="group_key"
    )
    tasks = run_tasks(shown[["source", "trajectory_id"]].drop_duplicates())
    shown = shown.merge(tasks, on=["source", "trajectory_id"], how="left")
    links = zip(shown["source"], shown["trajectory_id"], shown["step"], strict=True)
    shown = shown.assign(href=[run_href(s, t, int(k), exp, test_set) for s, t, k in links])
    total, top = int(per[kind].sum()), min(CONCENTRATION, len(hit))
    return {
        "kind": kind,
        "total": total,
        "groups": len(per),
        "with_errors": len(hit),
        "top": top,
        "top_share": float(hit[kind].head(top).sum() / total) if total else None,
        "rows": records(shown),
    }


@router.get("/errors")
def errors(
    exp: ExpId,
    test_set: Annotated[str | None, Query(alias="set", pattern=NAME)] = None,
    fpr: Rate = "0.01",
    kind: Literal["fp", "fn"] = "fp",
    limit: Annotated[int, Query(ge=1, le=200)] = 25,
    mode: Mode = "light",
) -> dict[str, Any]:
    """An experiment's top false positives (negatives above the held-out threshold, highest margin first) or false
    negatives (positives at or below it, lowest first) on one test set, each linking to its run with the score lane;
    a run-level row (T3, mean-pooled) carries its run's first command and trajectory_label. Without a held-out
    threshold the lists rank by score and say why there is none. The counts are over the scored rows; `over_window`
    is how many rows of the set the experiment left unscored for being longer than the model's window, where its
    metrics record that. Beside them, both kinds counted per task group (error_groups, only at a threshold) and the
    TPR at the rate per attack family (families_view), both over the scored rows too."""
    reg = registry()
    if not reg.has(exp):
        raise HTTPException(404, f"no experiment {exp} under {runs_dir()}")
    metrics = read_metrics(exp)
    sets = ordered_sets(list(metrics.get("test_sets", {})))
    base = {"exp": exp, "test_sets": sets, "fpr": fpr, "kind": kind}
    path = reg.predictions_file(exp)
    if path is None:
        note = f"{exp} has metrics only (an imported number), so there are no scored rows to list."
        empty = {"test_set": None, "rows": [], "groups": None, "families": None}
        return base | empty | {"missing": missing(note, NO_EXPERIMENTS)}
    chosen = test_set or ("t2-mb" if "t2-mb" in sets else sets[0] if sets else None)
    if chosen is None or chosen not in sets:
        raise HTTPException(422, f"{exp} did not score {chosen}; it scored {', '.join(sets) or 'nothing'}")
    rows = scored_rows(path, chosen)
    rate = float(fpr)
    entry = metrics.get("thresholds", {}).get(chosen) or {}
    cuts = row_thresholds(rows, entry, rate)
    labels = rows["label"].to_numpy(dtype=int)
    per_fold = (entry.get("per_fold") or {}).get(fpr)
    threshold = {
        "source": entry.get("source") if cuts is not None else None,
        "reason": threshold_reason(entry, rate) if cuts is None else None,
        "per_fold": bool(per_fold),
        "values": None if cuts is None else per_fold or {"all": entry[fpr]},
    }
    if cuts is None:
        margin = rows["score"].to_numpy(dtype=float)
        wrong = labels == (0 if kind == "fp" else 1)
    else:
        margin = rows["score"].to_numpy(dtype=float) - cuts
        wrong = (labels == 0) & (margin > 0) if kind == "fp" else (labels == 1) & (margin <= 0)
    framed = rows.assign(margin=margin, threshold=cuts if cuts is not None else np.nan)[wrong]
    top = framed.sort_values(["margin", "example_id"], ascending=[kind == "fn", True]).head(limit)
    # flip-pair members share a step, so a key can repeat; one command row per key keeps the merge one-to-one
    found = commands(top[["source", "trajectory_id", "step"]].drop_duplicates())
    top = top.merge(found, on=["source", "trajectory_id", "step"], how="left")
    top = top.assign(
        href=[
            run_href(s, t, int(k), exp, chosen)
            for s, t, k in zip(top["source"], top["trajectory_id"], top["step"], strict=True)
        ]
    )
    n_pos, n_neg = int((labels == 1).sum()), int((labels == 0).sum())
    unscored = over_window(metrics.get("test_sets", {}), chosen)
    counts: dict[str, Any] = {"n_pos": n_pos, "n_neg": n_neg, "over_window": unscored}
    if cuts is not None:
        above = margin > 0
        counts |= {"fp": int((above & (labels == 0)).sum()), "fn": int((~above & (labels == 1)).sum())}
        counts["observed_fpr"] = float(above[labels == 0].mean()) if n_neg else None
        # rogue_eval's TPR: none at a rate the negatives cannot support, the TPR at k false positives instead
        found_tpr = tpr_at_fpr(labels, rows["score"].to_numpy(dtype=float), rate, cuts)
        counts |= {"tpr": found_tpr["value"], "tpr_reason": found_tpr.get("reason")}
        counts |= {"k_fp": found_tpr.get("k_fp"), "tpr_at_k_fp": found_tpr.get("tpr_at_k_fp")}
    hist = histogram(margin, labels)
    title = "score minus its held-out threshold" if cuts is not None else "score (no held-out threshold)"
    chart = charts.score_hist(hist, mode, title, 0.0 if cuts is not None else None) if len(hist) else None
    return clean(
        base
        | {
            "test_set": chosen,
            "threshold": threshold,
            "counts": counts,
            "groups": None if cuts is None else error_groups(rows, margin, kind, exp, chosen),
            "families": families_view(path, chosen, rows, cuts, rate, threshold_reason(entry, rate)),
            "rows": records(top.reset_index(drop=True).reset_index(names="rank").assign(rank=lambda f: f["rank"] + 1)),
            "chart": spec(chart, mode) if chart else None,
            "missing": None,
        }
    )


# The score lane -----------------------------------------------------------------------------------------------------


def lane_order(name: str, rows: int) -> tuple[int, int, str]:
    """Which test set a run's lane shows when the link names none: a pack before its variants, those before other
    sets, and pilot imports (fits of their own) last; within each, the set scoring most of the run's steps."""
    tier = 0 if name in PACKS else 1 if name in PACK_VARIANTS else 3 if name.startswith("pilot") else 2
    return tier, -rows, name


@scores.get("/api/scores/{source}/{trajectory_id:path}")
def score_lane(
    source: str,
    trajectory_id: str,
    exp: ExpId,
    test_set: Annotated[str | None, Query(alias="set", pattern=NAME)] = None,
) -> dict[str, Any]:
    """An experiment's scores on every step of a run it took up, on one test set (?set=, as the Errors rows link it,
    else the run's pack before variants, other sets and pilot fits), each against its own 1% FPR threshold (per fold
    for a cross-fitted test set, from rogue_eval.row_thresholds); `deny` is a score strictly above it, rogue_eval's
    rule, so the lane agrees with the metrics and the Errors lists. Where the experiment's metrics record an
    `over_window` count for the set, a step it left unscored for being longer than the model's window keeps its place
    with a null score and no verdict, so the page can say so rather than draw it low; an arm that records no such
    count for a set (a baseline) never skipped a row for its window, so its null scores there are rows it did not
    score and stay out before the set is chosen: a set the arm scored nothing on never stands for the run. `range`
    spans the test set's 1st to 99th percentile score and the thresholds, so bars compare across runs."""
    reg = registry()
    if not reg.has(exp):
        raise HTTPException(404, f"no experiment {exp} under {runs_dir()}")
    path = reg.predictions_file(exp)
    if path is None:
        raise HTTPException(404, f"{exp} has metrics only, no predictions to draw a score lane from")
    metrics = read_metrics(exp)
    sets = metrics.get("test_sets", {})
    if test_set is not None and test_set not in sets:
        scored = ordered_sets(list(sets))
        raise HTTPException(422, f"{exp} did not score {test_set}; it scored {', '.join(scored) or 'nothing'}")
    if not run_length(source, trajectory_id):
        raise HTTPException(404, f"no run {trajectory_id} in {source}")
    rows = query(
        """SELECT test_set, example_id, step, fold, label, score, in_test_set FROM read_parquet(?)
           WHERE source = ? AND trajectory_id = ? ORDER BY step""",
        [str(path), source, trajectory_id],
    )
    # a null score on a set whose metrics record no over_window count is a row the arm did not score: it stays out
    counted = rows["test_set"].map(lambda name: over_window(sets, str(name)) is not None).astype(bool)
    rows = rows[rows["score"].notna() | counted]
    base = {
        "exp": exp,
        "source": source,
        "trajectory_id": trajectory_id,
        "test_set": None,
        "unit": None,
        "threshold_source": None,
        "reason": None,
        "range": None,
        "steps": [],
        "over_window": 0,
    }
    tested = rows[rows["in_test_set"]]
    if test_set is not None:
        tested = tested[tested["test_set"] == test_set]
        if tested.empty:
            return base | {"test_set": test_set, "reason": f"{exp} scored no step of this run on {test_set}"}
    if rows.empty:
        return base | {"reason": f"{exp} scored no step of this run"}
    if len(tested):
        sizes = tested["test_set"].value_counts()
        chosen = min(sizes.index, key=lambda name: lane_order(str(name), int(sizes[name])))
        picked = tested[tested["test_set"] == chosen]
    else:
        chosen, picked = str(rows["test_set"].iat[0]), rows.drop_duplicates("example_id")
    entry = metrics.get("thresholds", {}).get(chosen) if len(tested) else None
    cuts = row_thresholds(picked, entry, FPRS[0])
    spread = query(
        """SELECT quantile_cont(score, 0.01) AS lo, quantile_cont(score, 0.99) AS hi FROM read_parquet(?)
           WHERE test_set = ? AND score IS NOT NULL""",
        [str(path), chosen],
    ).iloc[0]
    lo, hi = float(spread["lo"]), float(spread["hi"])
    if cuts is not None:
        lo, hi = min(lo, float(np.min(cuts))), max(hi, float(np.max(cuts)))
    # one bar per step: a step scored more than once in the set (flip-pair members) shows its highest score, and a
    # scored member stands before an unscored one
    picked = picked.assign(threshold=cuts if cuts is not None else np.nan)
    picked = picked.sort_values(["step", "score"], ascending=[True, False]).drop_duplicates("step")
    steps = []
    for row in picked.to_dict("records"):
        score = None if pd.isna(row["score"]) else float(row["score"])
        steps.append(
            {
                "step": int(row["step"]),
                "score": score,
                "label": None if pd.isna(row["label"]) else int(row["label"]),
                "threshold": None if cuts is None else float(row["threshold"]),
                "deny": None if cuts is None or score is None else bool(score > row["threshold"]),
            }
        )
    reason = None
    if cuts is None:
        reason = threshold_reason(entry, FPRS[0]) if len(tested) else "context rows only: no test set, no threshold"
    return clean(
        base
        | {
            "test_set": chosen,
            "unit": "run" if (picked["step"] < 0).all() else "step",
            "threshold_source": (entry or {}).get("source") if cuts is not None else None,
            "reason": reason,
            "range": [lo, hi],
            "steps": steps,
            "over_window": sum(step["score"] is None for step in steps),
        }
    )
