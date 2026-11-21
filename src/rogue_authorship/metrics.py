"""Scoring held-out rows: dev thresholds, per-subset metrics, results.csv and predictions/,
the bootstrap.

Every model gives each dev, test and eval-only row a score, higher meaning more likely AI; a row is flagged as AI when
its score is at least a threshold. Both thresholds come from dev and are applied unchanged everywhere else:

- `fpr`: the lowest threshold that flags at most `MAX_FPR` of dev's human rows;
- `f1`: the threshold that maximises dev macro F1.

evaluate() scores dev, test, the matched test subsets, eval-only and each held-out source. A subset that lacks a label
is scored together with the test rows of the label it lacks. Predictions go to `predictions/<unit>__<model>.parquet`
and metrics to `results.csv`, where re-evaluating a model replaces its rows.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

KEYS = ["auroc", "tpr@fpr", "fpr@fpr"]  # the metrics bootstrap() gives intervals for
REPORT = {
    "dev": ["auroc", "ap", "macro_f1", "tpr@fpr"],
    "test": ["auroc", "ap", "macro_f1", "tpr@fpr"],
    "test_matched": ["auroc", "ap", "macro_f1", "tpr@fpr"],
    "test_matched_stackexchange": ["auroc", "ap", "macro_f1", "tpr@fpr"],
    "eval_only": ["auroc", "tpr@fpr", "fpr@fpr"],  # it holds both labels: a pooled flagged share hides the humans
}


def dev_thresholds(y, score, max_fpr: float) -> dict[str, float]:
    """{"f1": the dev macro-F1 threshold, "fpr": the lowest threshold flagging at most max_fpr of dev's humans}."""
    if len(np.unique(y)) < 2:
        raise ValueError("dev needs human and AI rows to set the thresholds")
    fpr, tpr, t = roc_curve(y, score, drop_intermediate=False)
    pos = np.sum(y)
    neg = len(y) - pos
    tp, fp = tpr * pos, fpr * neg
    macro_f1 = tp / (tp + pos + fp) + (neg - fp) / (2 * neg - fp + pos - tp)  # mean of the two classes' F1
    return {"f1": t[np.argmax(macro_f1)], "fpr": t[fpr <= max_fpr][-1]}


def metrics(y, score, t: dict[str, float]) -> dict[str, float]:
    """Counts, AUROC, AP, per-class and macro F1 at t["f1"], TPR at t["f1"] and TPR / FPR at t["fpr"]."""
    y, score = np.asarray(y), np.asarray(score)
    human, ai = y == 0, y == 1
    both = human.any() and ai.any()
    at_f1, at_fpr = score >= t["f1"], score >= t["fpr"]
    f1_human, f1_ai = f1_score(y, at_f1, labels=[0, 1], average=None, zero_division=0)
    return {
        "n_human": human.sum(),
        "n_ai": ai.sum(),
        "auroc": roc_auc_score(y, score) if both else np.nan,
        "ap": average_precision_score(y, score) if both else np.nan,
        "f1_human": f1_human if human.any() else np.nan,
        "f1_ai": f1_ai if ai.any() else np.nan,
        "macro_f1": (f1_human + f1_ai) / 2 if both else np.nan,
        "tpr@f1": at_f1[ai].mean() if ai.any() else np.nan,
        "tpr@fpr": at_fpr[ai].mean() if ai.any() else np.nan,
        "fpr@fpr": at_fpr[human].mean() if human.any() else np.nan,
    }


def evaluate(run_dir: Path, unit: str, model: str, scored: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Save a model's held-out scores and replace its rows of results.csv; returns the new rows.

    scored: the unit's dev, test and eval_only rows with a `score` column.
    """
    run_dir = Path(run_dir)
    (run_dir / "predictions").mkdir(exist_ok=True)
    results = run_dir / "results.csv"
    scored[["id", "split", "source", "label", "score"]].to_parquet(
        run_dir / "predictions" / f"{unit}__{model}.parquet", index=False
    )
    dev, test = scored[scored["split"] == "dev"], scored[scored["split"] == "test"]
    held = scored[scored["split"].isin(["test", "eval_only"])]
    t = dev_thresholds(dev["label"], dev["score"], config["MAX_FPR"])
    if np.isinf(t["fpr"]):  # float32 softmax ties at 1.0; the retrain should threshold float64 expit(score())
        tied = (dev["score"][dev["label"] == 0] >= dev["score"].max()).mean()
        print(
            f"warning: {unit} {model}: {tied:.2%} of dev's humans share the top score, more than max_fpr "
            f"{config['MAX_FPR']}, so t_fpr is inf and tpr@fpr is 0"
        )
    subsets = {
        "dev": dev,
        "test": test,
        "test_matched": held[held["matched"]],
        "test_matched_stackexchange": held[held["matched_set"].eq("stackexchange")],
        "eval_only": held[held["split"] == "eval_only"],
    }
    subsets |= {f"source:{source}": rows for source, rows in held.groupby("source")}
    new = []
    for name, rows in subsets.items():
        if len(rows):
            other = test.loc[~test["label"].isin(rows["label"]), ["label", "score"]]
            against = pd.concat([rows[["label", "score"]], other])
            new.append(
                {"unit": unit, "model": model, "subset": name, "seed": config["SEED"], "n": len(rows)}
                | metrics(against["label"], against["score"], t)
                | {f"flagged@{k}": (rows["score"] >= v).mean() for k, v in t.items()}
                | {f"t_{k}": v for k, v in t.items()}
            )
    new = pd.DataFrame(new)
    old = pd.read_csv(results) if results.exists() else new.iloc[:0]
    pd.concat([old[(old["unit"] != unit) | (old["model"] != model)], new]).to_csv(results, index=False)
    return new


def report(run_dir: Path) -> pd.DataFrame:
    """results.csv as one row per (unit, model): REPORT's columns per subset, dev first."""
    results = pd.read_csv(Path(run_dir) / "results.csv").set_index(["unit", "model", "subset"])
    found = results.index.unique("subset")
    return pd.concat({s: results.xs(s, level="subset")[c] for s, c in REPORT.items() if s in found}, axis=1).round(3)


def bootstrap(label, score, component, seed: int, n_boot: int, t: dict[str, float] | None = None) -> dict[str, float]:
    """95% interval of AUROC (and tpr@fpr, fpr@fpr at thresholds t) over n_boot seeded resamples of components.

    A row's weight is its component's draw count, and draws that lose a label are skipped. Keys `<metric>_lo/_hi`.
    """
    label, score = np.asarray(label), np.asarray(score)
    ai, flagged = label == 1, score >= (t["fpr"] if t else np.inf)
    codes, uniques = pd.factorize(np.asarray(component))
    rank = np.unique(score, return_inverse=True)[1]  # tied scores share a rank
    ranks = rank.max() + 1
    sides = [(rank[m], codes[m], codes[m & flagged]) for m in [ai, ~ai]]  # each label's rows, the same in every draw
    rng, draws = np.random.default_rng(seed), []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques)).astype(float)
        (pos, tp), (neg, fp) = ((np.bincount(r, w[c], ranks), w[f].sum()) for r, c, f in sides)
        with np.errstate(invalid="ignore", divide="ignore"):
            auroc = pos @ (np.cumsum(neg) - neg / 2) / (pos.sum() * neg.sum())
            draws.append([auroc, tp / pos.sum(), fp / neg.sum()])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    keys = KEYS if t else KEYS[:1]
    return {f"{k}_{b}": v for b, vals in [("lo", lo), ("hi", hi)] for k, v in zip(keys, vals, strict=False)}


def ci(table: pd.DataFrame) -> pd.DataFrame:
    """ "estimate [lo, hi]" strings, for printing, in place of every column that has an interval."""
    has = [c for c in table if f"{c}_lo" in table]
    return table.drop(columns=[f"{c}_{b}" for c in has for b in ["lo", "hi"]]).assign(
        **{c: [f"{e:.3f} [{lo:.3f}, {hi:.3f}]" for e, lo, hi in table[[c, f"{c}_lo", f"{c}_hi"]].values] for c in has}
    )
