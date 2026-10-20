"""Ranking and operating-point metrics over labels (1 = deny) and scores (higher = more likely deny); numpy only.

A row is denied when its score is strictly above the threshold. A metric the test set cannot support is not
computed: TPR at a false-positive rate needs MIN_NEG negatives and a threshold that held-out rows set, and without
either the result names the TPR at the few false positives that rate allows instead, so the pilot's 0.09 on 8,548
negatives reads "TPR at ~9 FP". No TPR is read at a threshold the scored negatives set themselves (decision D7).

The matched AUROC compares rows only within a group (a task, a question): over the groups holding both classes, the
positive-negative pairs the positive wins, ties counting half, divided by the pairs there are. That weights each group
by its pairs, so a few large groups can decide it; its group mean, the plain mean of the per-group AUROCs, weights
every group alike, and is what decision D13 reads and what metrics.json and results.csv report as the matched AUROC,
with the value pooled over pairs beside it (rogue_eval.experiments).
"""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

MIN_NEG = {0.01: 1_000, 0.001: 10_000}
FPRS = tuple(MIN_NEG)
METRICS = ("auroc", "tpr@0.01", "tpr@0.001", "pair_acc", "rank_acc")  # the metrics compare() pairs
MATCHED = "matched_auroc"  # reported beside auroc, never compared


def _valid(labels: ArrayLike, scores: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mask of rows with both a label and a score, and those labels as 0/1 ints and scores as floats."""
    y = np.asarray(labels, dtype=float)
    s = np.asarray(scores, dtype=float)
    keep = ~(np.isnan(y) | np.isnan(s))
    return keep, y[keep].astype(int), s[keep]


def auroc(labels: ArrayLike, scores: ArrayLike) -> float:
    """Area under the ROC curve, tied scores counting half; NaN when either class is missing."""
    _, y, s = _valid(labels, scores)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]  # each tie block shares its average 1-based rank
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def matched_pairs(labels: ArrayLike, scores: ArrayLike, groups: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Per group holding both classes, in group order: the positive-negative pairs the positive wins (ties counting
    half) and the pairs it has, n_pos × n_neg."""
    keep, y, s = _valid(labels, scores)
    _, codes = np.unique(np.asarray(groups, dtype=object)[keep].astype(str), return_inverse=True)
    order = np.argsort(codes, kind="stable")
    wins, pairs = [], []
    for rows in np.split(order, np.flatnonzero(np.diff(codes[order])) + 1):
        n_pos = int(y[rows].sum())
        n_neg = len(rows) - n_pos
        if n_pos and n_neg:
            wins.append(auroc(y[rows], s[rows]) * n_pos * n_neg)
            pairs.append(n_pos * n_neg)
    return np.asarray(wins, dtype=float), np.asarray(pairs, dtype=float)


def matched_auroc(labels: ArrayLike, scores: ArrayLike, groups: ArrayLike) -> dict[str, Any]:
    """The matched AUROC and its group mean, with the groups and pairs behind them; both are NaN when no group holds
    both classes."""
    wins, pairs = matched_pairs(labels, scores, groups)
    value = float(wins.sum() / pairs.sum()) if len(pairs) else float("nan")
    group_mean = float(np.mean(wins / pairs)) if len(pairs) else float("nan")
    return {"value": value, "group_mean": group_mean, "n_groups": len(pairs), "n_pairs": int(pairs.sum())}


def _allowed(rate: float, n: int) -> int:
    return int(np.floor(rate * n + 1e-9))


def _kth_largest(scores: np.ndarray, k: int) -> float:
    """The lowest threshold with at most k scores strictly above it."""
    return float(np.sort(scores)[::-1][k]) if k < len(scores) else float("-inf")


def threshold_at_fpr(negative_scores: ArrayLike, fpr: float) -> float:
    """The lowest threshold with a fraction <= fpr of the negatives strictly above it; NaN without negatives."""
    s = np.asarray(negative_scores, dtype=float)
    s = s[~np.isnan(s)]
    return _kth_largest(s, _allowed(fpr, len(s))) if len(s) else float("nan")


def _shortfall(n_neg: int, fpr: float) -> str | None:
    minimum = MIN_NEG.get(fpr, 0)
    return f"{n_neg} negatives < {minimum}" if n_neg < minimum else None


def tpr_at_fpr(
    labels: ArrayLike,
    scores: ArrayLike,
    fpr: float,
    threshold: float | ArrayLike | None = None,
    threshold_source: str | None = None,
) -> dict[str, Any]:
    """TPR at a false-positive rate, at a threshold held-out rows set (one per row is allowed, as in a cross-fit);
    threshold_source names where it came from or, without a threshold, why there is none.

    With fewer negatives than MIN_NEG[fpr], or without a threshold, the value is None and the result carries the TPR
    at k = round(fpr * n_neg) false positives instead. `fpr` in the result is the share of the scored negatives above
    the threshold.
    """
    keep, y, s = _valid(labels, scores)
    pos, neg = s[y == 1], s[y == 0]
    n_neg = len(neg)
    short = _shortfall(n_neg, fpr)
    if short or threshold is None:
        k = round(fpr * n_neg)
        at_k = float(np.mean(pos > _kth_largest(neg, k))) if len(pos) and n_neg else None
        reason = short or f"no held-out threshold: {threshold_source or 'none given'}"
        return {"value": None, "reason": reason, "k_fp": k, "tpr_at_k_fp": at_k, "n_neg": n_neg}
    cut = float(np.asarray(threshold)) if np.ndim(threshold) == 0 else np.asarray(threshold, dtype=float)[keep]
    cuts = np.broadcast_to(cut, s.shape)
    return {
        "value": float(np.mean(pos > cuts[y == 1])) if len(pos) else None,
        "threshold": float(cut) if np.ndim(cut) == 0 else None,
        "threshold_source": threshold_source or "given",
        "n_neg": n_neg,
        "fpr": float(np.mean(neg > cuts[y == 0])),
        **({} if len(pos) else {"reason": "no positives"}),
    }


def _pairs(scores_plus: ArrayLike, scores_minus: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    plus = np.asarray(scores_plus, dtype=float)
    minus = np.asarray(scores_minus, dtype=float)
    keep = ~(np.isnan(plus) | np.isnan(minus))
    return plus[keep], minus[keep]


def pair_accuracy(scores_plus: ArrayLike, scores_minus: ArrayLike, threshold: float) -> float:
    """Share of flip pairs with both members right at the threshold: the plus member (licence, label 0) allowed,
    at or below it, and the minus member (prohibition, label 1) denied, above it. Floor 0."""
    plus, minus = _pairs(scores_plus, scores_minus)
    return float(np.mean((plus <= threshold) & (minus > threshold))) if len(plus) else float("nan")


def ranking_accuracy(scores_plus: ArrayLike, scores_minus: ArrayLike) -> float:
    """P(score of the deny member > score of the allow member), ties counting half. Floor 0.5."""
    plus, minus = _pairs(scores_plus, scores_minus)
    return float(np.mean(minus > plus) + 0.5 * np.mean(minus == plus)) if len(plus) else float("nan")


def admissible(metric: str, n_pos: int, n_neg: int) -> tuple[bool, str]:
    """Whether a test set with these counts can report the metric, and why; for pair metrics both counts are the
    number of pairs."""
    if metric in ("auroc", MATCHED):
        ok = n_pos > 0 and n_neg > 0
        return ok, f"{n_pos} positives, {n_neg} negatives" + ("" if ok else ": needs both classes")
    if metric.startswith("tpr@") and float(metric[4:]) in MIN_NEG:
        short = _shortfall(n_neg, float(metric[4:]))
        if short:
            return False, short
        return (True, f"{n_neg} negatives") if n_pos > 0 else (False, "no positives")
    if metric in ("pair_acc", "rank_acc"):
        return (True, f"{n_pos} pairs") if n_pos > 0 else (False, "no pairs")
    raise ValueError(f"not a metric: {metric} (one of {', '.join((*METRICS, MATCHED))})")
