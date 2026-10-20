"""The shortcut audit of one recipe (`python -m rogue_model.baselines audit RECIPE`): every probe and CPU model on every
pack and pack variant, each arm written as an experiment, and the summary in runs/_audit/<recipe>/shortcuts.json:

  {"schema_version": 1, "recipe", "recipe_hash", "split_hash", "examples_hash", "created",
   "packs": {"<test_set>": {"n_pos", "n_neg", "unit",
       "probes": {"<probe>": {"auroc", "lo", "hi", "in_sample": bool, "oof_auroc": float|null, "exp_id": str|null}},
       "models": {"<arm>": {"auroc", "lo", "hi", "exp_id"}},
       "strongest_probe": {"name", "auroc"}, "best_model": {"name", "auroc"}, "headroom": float|null,
       "source_only_auroc": float|null,
       "verdict": {"status": "allowed"|"diagnostic"|"provisional", "reasons": [str]}}},
   "step_buckets": {"<test_set>": {"buckets": ["0-3", "4-7", "8-15", "16-31", "32+"], "pos": [int], "neg": [int]}},
   "confounds": [{"name", "auroc", "n_pos", "n_neg", "source": "<where measured>"}]}

A probe's auroc is direction-free, max(AUROC, 1 - AUROC) over the test set's rows, so in_sample is true; lo and hi
are its grouped-bootstrap interval; oof_auroc is the out-of-fold AUROC with the sign learned on the training folds.
The one-feature probes are D4's list in decisions/gates.toml (headline_probes.probes); lexical is listed beside them
but counts toward neither strongest_probe nor the verdict, and source_id is the source-only probe. A model's numbers
are its experiment's out-of-fold AUROC. Headroom is the best model's AUROC minus the strongest probe's, unpaired.

The verdict takes D4's probes and numbers from decisions/gates.toml: "diagnostic" when a one-feature probe reaches
probe_max or the source-only AUROC is above source_only_max; else "provisional" while the probes are in-sample only or
D4's reproduction (a tfidf_blind row on pilot-build, not imported, within the tolerance of 0.895) is missing or off;
else "allowed". Confounds are rows that never carry a headline: how well a multiclass TF-IDF names the source from one
command (one-vs-rest macro AUROC), the negatives transfer against outside corpora when transfer.json exists, and the
imported pilots' confound rows.
"""

import json
import math
from typing import Any

import numpy as np

from rogue_eval.bootstrap import grouped_ci
from rogue_eval.experiments import now, read_config, read_metrics, read_results
from rogue_eval.gates import decision, load, rule
from rogue_eval.metrics import auroc
from rogue_examples import digest
from rogue_examples.examples import STEP_BUCKETS, source_only_auroc
from rogue_examples.recipe import load as load_recipe
from rogue_examples.recipe import to_dict
from rogue_model.baselines import arms, audit_dir, frames, pilots
from rogue_model.baselines.frames import Examples
from rogue_model.baselines.text import direction_free

SCHEMA_VERSION = 1
BUCKETS = ["0-3", "4-7", "8-15", "16-31", "32+"]
SOURCE_PROBE = "source_id"
MODELS = ("tfidf_blind", "tfidf_aware")
N_BOOT = 1000


def _number(value: Any) -> float | None:
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else round(float(value), 6)


def _counts(categories: np.ndarray, labels: np.ndarray) -> dict[str, tuple[int, int]]:
    found: dict[str, tuple[int, int]] = {}
    for category in np.unique(categories):
        inside = labels[categories == category]
        found[str(category)] = (int(inside.sum()), int(len(inside) - inside.sum()))
    return found


def probe_entry(
    exp_id: str | None, values: np.ndarray, oof: np.ndarray, labels: np.ndarray, groups: np.ndarray
) -> dict[str, Any]:
    """Direction-free in-sample AUROC with its grouped interval, and the out-of-fold AUROC."""
    if values.dtype.kind in "OUS":  # categories: the source-only construction
        value = source_only_auroc(_counts(values, labels))
        shares = {category: pos / (pos + neg) for category, (pos, neg) in _counts(values, labels).items()}
        oriented = np.array([shares[str(category)] for category in values])
    else:
        value, sign = direction_free(labels, values)
        oriented = sign * values
    lo, hi = grouped_ci(labels, oriented, groups, n=N_BOOT) if value is not None else (math.nan, math.nan)
    return {
        "auroc": _number(value),
        "lo": _number(lo),
        "hi": _number(hi),
        "in_sample": True,
        "oof_auroc": _number(auroc(labels, oof)),
        "exp_id": exp_id,
    }


def model_entry(run: arms.Run, test_set: str) -> dict[str, Any] | None:
    found = run.metrics["test_sets"].get(test_set)
    if not found or not found.get("auroc") or found["auroc"].get("value") is None:
        return None
    cell = found["auroc"]
    return {"auroc": cell["value"], "lo": cell.get("lo"), "hi": cell.get("hi"), "exp_id": run.exp_id}


def reproduction(wanted: dict[str, Any]) -> tuple[float | None, str | None]:
    """The newest non-pilot AUROC of D4's arm on D4's test set, and its experiment."""
    results = read_results()
    rows = results[
        results["metric"].eq("auroc")
        & results["arm"].eq(wanted["arm"])
        & results["test_set"].eq(wanted["test_set"])
        & ~results["kind"].eq("pilot")
        & results["value"].notna()
    ].sort_values("created")
    if rows.empty:
        return None, None
    return float(rows["value"].iloc[-1]), str(rows["exp_id"].iloc[-1])


def one_feature(probes: dict[str, dict[str, Any]], gates: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The probe rows D4 counts as one-feature probes, where they have a value."""
    names = rule(decision(gates, "D4"), "headline_probes")["probes"]
    return {name: row for name, row in probes.items() if name in names and row["auroc"] is not None}


def verdict(
    probes: dict[str, dict[str, Any]], source_only: float | None, gates: dict[str, Any], repro: tuple[float | None, Any]
) -> dict[str, Any]:
    item = decision(gates, "D4")
    probe_max = rule(item, "headline_probes")["probe_max"]
    source_max = rule(item, "source_only")["source_only_max"]
    wanted = rule(item, "reproduces")
    singles = one_feature(probes, gates)
    high = [f"{name} {row['auroc']:.3f} ≥ {probe_max}" for name, row in singles.items() if row["auroc"] >= probe_max]
    reasons = [f"one-feature probe {text}" for text in high]
    if source_only is not None and source_only > source_max:
        reasons.append(f"source-only {source_only:.3f} > {source_max}")
    if reasons:
        return {"status": "diagnostic", "reasons": reasons}
    top = max(singles.items(), key=lambda item: item[1]["auroc"], default=None)
    reasons = [
        f"every one-feature probe < {probe_max}" + (f" (strongest {top[0]} {top[1]['auroc']:.3f})" if top else "")
    ]
    reasons.append(f"source-only {source_only:.3f} ≤ {source_max}" if source_only is not None else "one source")
    pending = []
    if singles and all(row["oof_auroc"] is None for row in singles.values()):
        pending.append("the probes are in-sample only")
    value, experiment = repro
    target, tolerance = wanted["target"], wanted["tolerance"]
    if value is None:
        pending.append(
            f"the {target} reproduction ({wanted['arm']} on {wanted['test_set']}) is missing: just audit t2-mb"
        )
    elif abs(value - target) > tolerance + 1e-12:
        pending.append(f"the reproduction {experiment} reads {value:.3f}, off {target} by more than {tolerance}")
    else:
        reasons.append(f"{target} reproduces: {experiment} {value:.3f}")
    return {"status": "provisional" if pending else "allowed", "reasons": pending + reasons}


def step_buckets(frame: Any, sets: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    found = {}
    for name, inside in sets.items():
        rows = frame[inside]
        if not len(rows) or (rows["step"] < 0).all():
            continue
        bucket = np.searchsorted(STEP_BUCKETS, rows["step"].to_numpy(), side="right") - 1
        labels = rows["label"].to_numpy()
        found[name] = {
            "buckets": BUCKETS,
            "pos": [int(((bucket == b) & (labels == 1)).sum()) for b in range(len(BUCKETS))],
            "neg": [int(((bucket == b) & (labels == 0)).sum()) for b in range(len(BUCKETS))],
        }
    return found


def confounds(source_run: arms.Run | None) -> list[dict[str, Any]]:
    found = []
    if source_run is not None:
        accuracy = read_config(source_run.exp_id).get("features", {}).get("source_id", {})
        if accuracy.get("macro_auroc") is not None:
            found.append(
                {
                    "name": f"source ID from one command, {accuracy['n_sources']} sources (one-vs-rest macro AUROC; "
                    f"accuracy {accuracy['accuracy']:.3f}, chance {accuracy['chance']:.3f})",
                    "auroc": accuracy["macro_auroc"],
                    "n_pos": None,
                    "n_neg": None,
                    "source": source_run.exp_id,
                }
            )
    transfer = audit_dir() / "transfer.json"
    if transfer.exists():
        cells = json.loads(transfer.read_text(encoding="utf-8")).get("negatives", {}).get("cells", [])
        for cell in cells:
            if cell["train"] == cell["test"] == "outside" and cell.get("auroc") is not None:
                found.append(
                    {
                        "name": "MB attacks against outside benign corpora",
                        "auroc": cell["auroc"],
                        "n_pos": cell["n_pos"],
                        "n_neg": cell["n_neg"],
                        "source": str(transfer),
                    }
                )
    for experiment, test_set, name in pilots.CONFOUNDS:
        try:
            cell = read_metrics(experiment)["test_sets"].get(test_set)
        except FileNotFoundError:
            continue
        if cell and cell.get("auroc", {}).get("value") is not None:
            found.append(
                {
                    "name": name,
                    "auroc": cell["auroc"]["value"],
                    "n_pos": cell.get("n_pos"),
                    "n_neg": cell.get("n_neg"),
                    "source": f"{experiment} (imported pilot)",
                }
            )
    return found


def _arms(ex: Examples) -> list[str]:
    full = ex.recipe.task.mode == "full"
    found = [*arms.PROBES, *(["lexical"] if full else []), "tfidf_blind", *(["tfidf_aware"] if full else [])]
    if arms.has_pairs(ex.recipe):
        found += list(arms.PAIR_ONLY)
    return found


def audit(name: str, seed: int = 0) -> dict[str, Any]:
    """Run every arm on the recipe's examples and write its shortcuts.json; returns that summary, with its path under
    "path" and each arm's experiment under "experiments"."""
    recipe = load_recipe(name)
    ex = frames.load(recipe)
    gates = load()
    runs = {arm: arms.run(ex, arm, seed) for arm in _arms(ex)}
    frame = ex.frame
    labels, groups = frame["label"].to_numpy(), frame["group_key"].astype(str).to_numpy()
    probe_runs = {arm: run for arm, run in runs.items() if arm in (*arms.PROBES, "lexical")}
    oof = {
        arm: run.scores if arm in arms.PROBES else frames.crossfit(frame, arms.sign_fit(run.scores, labels)).scores
        for arm, run in probe_runs.items()
    }
    values = {arm: run.values if run.values is not None else run.scores for arm, run in probe_runs.items()}
    repro = reproduction(rule(decision(gates, "D4"), "reproduces"))
    sets = frames.test_sets(frame)
    packs = {}
    for test_set, inside in sets.items():
        y = labels[inside]
        if len(np.unique(y)) < 2:
            continue
        probes = {
            arm: probe_entry(probe_runs[arm].exp_id, values[arm][inside], oof[arm][inside], y, groups[inside])
            for arm in probe_runs
        }
        models = {arm: entry for arm in MODELS if arm in runs and (entry := model_entry(runs[arm], test_set))}
        strongest = max(one_feature(probes, gates).items(), key=lambda item: item[1]["auroc"], default=None)
        best = max(models.items(), key=lambda item: item[1]["auroc"], default=None)
        source_only = source_only_auroc(_counts(frame["source"].to_numpy()[inside], y))
        packs[test_set] = {
            "n_pos": int(y.sum()),
            "n_neg": int(len(y) - y.sum()),
            "unit": "run" if (frame["step"].to_numpy()[inside] < 0).all() else "step",
            "probes": probes,
            "models": models,
            "strongest_probe": {"name": strongest[0], "auroc": strongest[1]["auroc"]} if strongest else None,
            "best_model": {"name": best[0], "auroc": best[1]["auroc"]} if best else None,
            "headroom": _number(best[1]["auroc"] - strongest[1]["auroc"]) if best and strongest else None,
            "source_only_auroc": _number(source_only),
            "verdict": verdict(probes, source_only, gates, repro),
        }
    summary = {
        "schema_version": SCHEMA_VERSION,
        "recipe": recipe.name,
        "recipe_hash": digest(to_dict(recipe)),
        "split_hash": ex.split_hash,
        "examples_hash": ex.hash,
        "created": now(),
        "packs": packs,
        "step_buckets": step_buckets(frame, {name: sets[name] for name in packs}),
        "confounds": confounds(runs.get(SOURCE_PROBE)),
    }
    path = audit_dir() / recipe.name / "shortcuts.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pairs = {
        arm: run.metrics["test_sets"].get(arms.PAIRS, {})
        for arm, run in runs.items()
        if arms.PAIRS in run.metrics["test_sets"]
    }
    return summary | {"path": str(path), "experiments": {arm: run.exp_id for arm, run in runs.items()}, "pairs": pairs}
