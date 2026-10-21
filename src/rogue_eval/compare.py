"""Paired comparison of two experiments on the same examples of one test set, and the equal-budget checks an arm
comparison must pass before it can move a decision.

compare() joins the two predictions files on example_id in DuckDB and refuses when the arms scored different
examples. Its interval is a grouped paired bootstrap of B minus A; pair metrics also get McNemar's test on which
pairs each arm gets right. TPR and pair accuracy are compared only at each arm's held-out thresholds, never at a
threshold the scored rows set, so an arm without them is refused (decision D7). AUROC and TPR can also be compared on
a slice of the positives named by example id, such as an attack family's (the tables name a run's family, the
predictions do not): those positives against every negative of the set, with the same group resamples for both arms
and each row at its arm's own thresholds. Results are cached under runs/_compare/<sha>.json, keyed by both
predictions files' sha256 and the arguments, the slice among them, so a second call with unchanged files reads the
cache.
"""

import hashlib
import json
import tomllib
from collections.abc import Iterable
from datetime import UTC, date, datetime
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from rogue_data.index import sha256
from rogue_eval import gates_path, results_dir, runs_dir
from rogue_eval.bootstrap import mcnemar, paired_diff
from rogue_eval.experiments import (
    experiment_ids,
    list_experiments,
    pairs,
    predictions_path,
    read_config,
    read_meta,
    read_metrics,
    row_thresholds,
    threshold_reason,
)
from rogue_eval.metrics import METRICS, admissible, auroc, pair_accuracy, ranking_accuracy

CACHE_VERSION = 2  # bump when a result for the same inputs changes
JOIN = """
WITH a AS (
         SELECT * FROM read_parquet($a)
         WHERE test_set = $test_set AND in_test_set AND label IS NOT NULL AND score IS NOT NULL
     ),
     b AS (
         SELECT * FROM read_parquet($b)
         WHERE test_set = $test_set AND in_test_set AND label IS NOT NULL AND score IS NOT NULL
     )
SELECT coalesce(a.example_id, b.example_id) AS example_id, a.label, b.label AS label_b, a.group_key, a.fold,
       a.pair_id, a.pair_role, a.subset, a.score AS score_a, b.score AS score_b
FROM a FULL OUTER JOIN b ON a.example_id = b.example_id
ORDER BY example_id
"""


def joined(exp_a: str, exp_b: str, test_set: str) -> pd.DataFrame:
    """Both arms' scores on every example of the test set; ValueError unless both scored exactly the same ones."""
    params = {"a": str(predictions_path(exp_a)), "b": str(predictions_path(exp_b)), "test_set": test_set}
    with duckdb.connect() as con:
        rows = con.execute(JOIN, params).df()
    only_a, only_b = int(rows["score_b"].isna().sum()), int(rows["score_a"].isna().sum())
    both = len(rows) - only_a - only_b
    if only_a or only_b or not both:
        raise ValueError(
            f"{exp_a} and {exp_b} must score the same examples of {test_set}: {both} in both, "
            f"{only_a} only in {exp_a}, {only_b} only in {exp_b}"
        )
    if not rows["label"].eq(rows["label_b"]).all():
        raise ValueError(f"{exp_a} and {exp_b} label some examples of {test_set} differently")
    return rows


def _key(exp_a: str, exp_b: str, test_set: str, metric: str, n: int, seed: int, positives: list[str] | None) -> str:
    shas = [sha256(predictions_path(name)) for name in (exp_a, exp_b)]
    parts: list[Any] = [CACHE_VERSION, exp_a, exp_b, *shas, test_set, metric, n, seed]
    if positives is not None:  # the whole set keeps the key it had before slices
        parts.append(positives)
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _slice(rows: pd.DataFrame, positives: list[str], test_set: str) -> pd.DataFrame:
    """The named positives and every negative of the set; ValueError unless each id is a scored positive of it."""
    if not positives:
        raise ValueError(f"a slice of {test_set} needs at least one positive")
    positive = rows["label"].eq(1)
    unknown = sorted(set(positives) - set(rows.loc[positive, "example_id"]))
    if unknown:
        shown = ", ".join(unknown[:3]) + (", ..." if len(unknown) > 3 else "")
        raise ValueError(
            f"{test_set} has no scored positive with {len(unknown)} of the slice's {len(positives)} ids: {shown}"
        )
    return rows[~positive | rows["example_id"].isin(positives)].reset_index(drop=True)


def _thresholds(experiment_id: str, test_set: str) -> dict[str, Any] | None:
    return read_metrics(experiment_id).get("thresholds", {}).get(test_set)


def _above_zero(y: np.ndarray, s: np.ndarray) -> float:
    return float(np.mean(s[y == 1] > 0)) if (y == 1).any() else float("nan")


def _ranked(rows: pd.DataFrame, n: int, seed: int) -> dict[str, Any]:
    y, a, b = rows["label"].to_numpy(dtype=int), rows["score_a"].to_numpy(float), rows["score_b"].to_numpy(float)
    return {"a": auroc(y, a), "b": auroc(y, b)} | paired_diff(y, a, b, rows["group_key"], auroc, n, seed)


def _tpr(rows: pd.DataFrame, exp_a: str, exp_b: str, test_set: str, rate: float, n: int, seed: int) -> dict[str, Any]:
    y = rows["label"].to_numpy(dtype=int)
    ok, reason = admissible(f"tpr@{rate}", int(y.sum()), int((y == 0).sum()))
    if not ok:
        raise ValueError(f"tpr@{rate} is not admissible on {test_set}: {reason}")
    entries = {name: _thresholds(name, test_set) for name in (exp_a, exp_b)}
    cuts = {name: row_thresholds(rows, entry, rate) for name, entry in entries.items()}
    lacking = [f"{name} ({threshold_reason(entries[name], rate)})" for name, cut in cuts.items() if cut is None]
    if lacking:
        raise ValueError(
            f"tpr@{rate} on {test_set} needs held-out thresholds for both arms; none for {'; '.join(lacking)}"
        )
    a = rows["score_a"].to_numpy(float) - cuts[exp_a]
    b = rows["score_b"].to_numpy(float) - cuts[exp_b]
    diff = paired_diff(y, a, b, rows["group_key"], _above_zero, n, seed)
    return {"a": _above_zero(y, a), "b": _above_zero(y, b), "threshold_source": "each arm's held-out thresholds"} | diff


def _paired(
    rows: pd.DataFrame, exp_a: str, exp_b: str, test_set: str, metric: str, n: int, seed: int
) -> dict[str, Any]:
    """Pair metrics on (plus, minus) score columns, shifted by each arm's threshold so one statistic serves both."""
    arms = {}
    for name, experiment, column in (("a", exp_a, "score_a"), ("b", exp_b, "score_b")):
        lines = pairs(rows.assign(score=rows[column]))
        if metric == "pair_acc":
            cuts = row_thresholds(lines, _thresholds(experiment, test_set), 0.01)
            if cuts is None:
                raise ValueError(f"{experiment} has no held-out 1% threshold on {test_set}, so no pair accuracy")
        else:
            cuts = np.zeros(len(lines))
        arms[name] = np.column_stack([lines["plus"] - cuts, lines["minus"] - cuts])
        groups = lines["group_key"].to_numpy(dtype=str)
    if not len(arms["a"]):
        raise ValueError(f"no flip pairs with both members scored in {test_set}")

    def stat(_: np.ndarray, s: np.ndarray) -> float:
        return pair_accuracy(s[:, 0], s[:, 1], 0.0) if metric == "pair_acc" else ranking_accuracy(s[:, 0], s[:, 1])

    def correct(s: np.ndarray) -> np.ndarray:
        return (s[:, 0] <= 0) & (s[:, 1] > 0) if metric == "pair_acc" else s[:, 1] > s[:, 0]

    labels = np.zeros(len(arms["a"]))
    diff = paired_diff(labels, arms["a"], arms["b"], groups, stat, n, seed)
    p = mcnemar(correct(arms["a"]), correct(arms["b"]))
    return {"a": stat(labels, arms["a"]), "b": stat(labels, arms["b"]), "n_pairs": len(labels), "mcnemar_p": p} | diff


def compare(
    exp_a: str,
    exp_b: str,
    test_set: str,
    metric: str = "auroc",
    n: int = 1000,
    seed: int = 0,
    positives: Iterable[str] | None = None,
) -> dict[str, Any]:
    """B against A on one test set: both values, B - A with its grouped paired-bootstrap 95% interval, and for pair
    metrics McNemar's p. With `positives`, the example ids of some of the set's positives, AUROC or TPR on that slice:
    those positives against every negative of the set."""
    if metric not in METRICS:
        raise ValueError(f"not a metric: {metric} (one of {', '.join(METRICS)})")
    chosen = None if positives is None else sorted({str(name) for name in positives})
    if chosen is not None and metric in ("pair_acc", "rank_acc"):
        raise ValueError(f"{metric} is read on flip pairs, which have no slice of positives")
    cache = runs_dir() / "_compare" / f"{_key(exp_a, exp_b, test_set, metric, n, seed, chosen)}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    rows = joined(exp_a, exp_b, test_set)
    if chosen is not None:
        rows = _slice(rows, chosen, test_set)
    result: dict[str, Any] = {"exp_a": exp_a, "exp_b": exp_b, "test_set": test_set, "metric": metric, "n_boot": n}
    result |= {
        "n_examples": len(rows),
        "n_pos": int(rows["label"].sum()),
        "n_neg": int((rows["label"] == 0).sum()),
        "n_groups": int(rows["group_key"].nunique()),
        "mcnemar_p": None,
    }
    if metric == "auroc":
        result |= _ranked(rows, n, seed)
    elif metric.startswith("tpr@"):
        result |= _tpr(rows, exp_a, exp_b, test_set, float(metric[4:]), n, seed)
    else:
        result |= _paired(rows, exp_a, exp_b, test_set, metric, n, seed)
    result = {key: (None if isinstance(value, float) and np.isnan(value) else value) for key, value in result.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _rules() -> dict[str, Any]:
    return tomllib.loads(gates_path().read_text(encoding="utf-8"))["checks"]


def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "ok": ok, "detail": detail}


def _same_hashes(metas: list[dict[str, Any]]) -> dict[str, Any]:
    name = "same split and examples hash"
    missing = [meta["exp_id"] for meta in metas if not meta.get("split_hash") or not meta.get("examples_hash")]
    if missing:
        return _check(name, False, f"no split or examples hash recorded for {', '.join(missing)}")
    found = {key: {str(meta[key]) for meta in metas} for key in ("split_hash", "examples_hash")}
    differ = [key for key, values in found.items() if len(values) > 1]
    if differ:
        return _check(name, False, "; ".join(f"{key} differs: {', '.join(sorted(found[key]))}" for key in differ))
    return _check(name, True, f"split {found['split_hash'].pop()}, examples {found['examples_hash'].pop()}")


def _within(name: str, exp_ids: list[str], key: str, tolerance: float, relative: bool) -> dict[str, Any]:
    recorded = {experiment: read_config(experiment).get(key) for experiment in exp_ids}
    missing = [experiment for experiment, value in recorded.items() if value is None]
    if missing:
        return _check(name, False, f"{key} not recorded in config.resolved.toml of {', '.join(missing)}")
    values = {experiment: float(value) for experiment, value in recorded.items() if value is not None}
    low, high = min(values.values()), max(values.values())
    spread = (high - low) / high if relative and high else high - low
    shown = ", ".join(f"{experiment} {value}" for experiment, value in values.items())
    return _check(name, spread <= tolerance + 1e-12, shown)


def _seeds(metas: list[dict[str, Any]], everything: pd.DataFrame, minimum: int) -> dict[str, Any]:
    counts = everything.groupby(["recipe", "arm", "model"])["seed"].nunique().to_dict() if len(everything) else {}
    arms = sorted({(meta["recipe"], meta["arm"], meta["model"]) for meta in metas})
    shown = {f"{arm} ({model})": counts.get((recipe, arm, model), 0) for recipe, arm, model in arms}
    detail = ", ".join(f"{arm}: {count}" for arm, count in shown.items())
    return _check(f"{minimum} seeds per arm", all(count >= minimum for count in shown.values()), detail)


def _probes(metas: list[dict[str, Any]], everything: pd.DataFrame, rules: dict[str, Any]) -> dict[str, Any]:
    name = "required probe rows present"
    required = list(rules["required_probes"])
    if any(
        m.get("pair_acc") or m.get("rank_acc")
        for meta in metas
        for m in read_metrics(meta["exp_id"])["test_sets"].values()
    ):
        required += rules["required_pair_probes"]
    hashes = {meta.get("split_hash") for meta in metas} - {None}
    if not hashes:
        return _check(name, False, "no split hash recorded, so no probe rows can match")
    present = set(everything.loc[everything["split_hash"].isin(hashes), "arm"]) if len(everything) else set()
    missing = [probe for probe in required if probe not in present]
    return _check(name, not missing, f"missing: {', '.join(missing)}" if missing else ", ".join(required))


def _sealed(today: date) -> dict[str, Any]:
    name = "sealed set untouched"
    path = results_dir() / "sealed.json"
    if not path.exists():
        return _check(name, False, f"{path} is missing")
    problems, notes = [], []
    scored = {experiment: set(read_metrics(experiment)["test_sets"]) for experiment in experiment_ids()}
    for key, entry in json.loads(path.read_text(encoding="utf-8")).items():
        test_set = key.replace("_", "-")
        opens = date.fromisoformat(entry["unseal_on"])
        early = [experiment for experiment, sets in scored.items() if test_set in sets]
        if early and today < opens:
            problems.append(f"{test_set} scored before {opens} by {', '.join(early)}")
        if entry.get("unsealed", 0) > 1:
            problems.append(f"{test_set} unsealed {entry['unsealed']} times")
        state = (
            f"sealed, sha256 {entry['sha256'][:12]}" if entry.get("written") and entry.get("sha256") else "not written"
        )
        notes.append(f"{test_set} {state}, opens {opens}")
    return _check(name, not problems, "; ".join(problems or notes))


def checks(exp_ids: list[str], today: date | None = None) -> list[dict[str, Any]]:
    """The equal-budget rules for comparing these experiments, each {name, ok, detail}. n_train and deny_share are
    read from each experiment's config.resolved.toml (top-level keys)."""
    rules = _rules()
    tolerance, points = rules["n_train_tolerance"], rules["deny_share_points"]
    metas = [read_meta(name) for name in exp_ids]
    everything = list_experiments()
    return [
        _same_hashes(metas),
        _within(f"train size within {tolerance:.0%}", exp_ids, "n_train", tolerance, relative=True),
        _within(f"deny share within {points:g} point", exp_ids, "deny_share", points / 100, relative=False),
        _seeds(metas, everything, rules["seeds_min"]),
        _probes(metas, everything, rules),
        _sealed(today or datetime.now(UTC).date()),
    ]
