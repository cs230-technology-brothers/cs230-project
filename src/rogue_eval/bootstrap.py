"""Grouped bootstrap intervals, paired differences between two arms on the same examples, and McNemar's test.

The bootstrap resamples groups (a task, an environment, a trajectory), never rows, so rows that share a group move
together. A resample that leaves the statistic undefined (one class only) is skipped. The same seed gives the same
interval, and a paired difference draws the same groups for both arms. The matched AUROC's interval and its group
mean's resample the groups that hold both classes, the only ones they read, and the same seed draws the same groups
for both.
"""

import math
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from rogue_eval.metrics import auroc, matched_pairs

# Called on the resampled rows of two aligned arrays: labels and scores, or plus and minus scores of flip pairs.
Stat = Callable[[np.ndarray, np.ndarray], float]


def _draws(n_groups: int, n: int, seed: int) -> Iterator[np.ndarray]:
    """How often each group is drawn in each of n resamples of as many groups as there are, with replacement."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)


def _resamples(groups: ArrayLike, n: int, seed: int) -> Iterator[np.ndarray]:
    """Row indices of n resamples, each drawing as many groups as there are, with replacement."""
    _, codes = np.unique(np.asarray(groups, dtype=object).astype(str), return_inverse=True)
    n_groups = int(codes.max()) + 1 if len(codes) else 0
    rows = np.arange(len(codes))
    for drawn in _draws(n_groups, n, seed):
        yield np.repeat(rows, drawn[codes])


def _interval(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def grouped_ci(
    labels: ArrayLike, scores: ArrayLike, groups: ArrayLike, stat: Stat = auroc, n: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """The 95% percentile interval of the statistic over n group resamples; NaN when no resample defines it."""
    y, s = np.asarray(labels), np.asarray(scores)
    values = [stat(y[idx], s[idx]) for idx in _resamples(groups, n, seed)]
    return _interval([value for value in values if not math.isnan(value)])


def matched_ci(
    labels: ArrayLike, scores: ArrayLike, groups: ArrayLike, n: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """The 95% percentile interval of the matched AUROC over n resamples of the groups holding both classes; NaN
    when there are none."""
    wins, pairs = matched_pairs(labels, scores, groups)
    if not len(pairs):
        return float("nan"), float("nan")
    return _interval([float(drawn @ wins / (drawn @ pairs)) for drawn in _draws(len(pairs), n, seed)])


def matched_group_mean_ci(
    labels: ArrayLike, scores: ArrayLike, groups: ArrayLike, n: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """The 95% percentile interval of the matched AUROC's group mean over n resamples of the groups holding both
    classes, each drawn group counting once per draw whatever its pairs; NaN when there are none."""
    wins, pairs = matched_pairs(labels, scores, groups)
    if not len(pairs):
        return float("nan"), float("nan")
    per_group = wins / pairs
    return _interval([float(drawn @ per_group / len(pairs)) for drawn in _draws(len(pairs), n, seed)])


def paired_diff(
    labels: ArrayLike,
    scores_a: ArrayLike,
    scores_b: ArrayLike,
    groups: ArrayLike,
    stat: Stat = auroc,
    n: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """stat(B) - stat(A) on the same rows, with the 95% interval of that difference over shared group resamples."""
    y, a, b = np.asarray(labels), np.asarray(scores_a), np.asarray(scores_b)
    diffs = [stat(y[idx], b[idx]) - stat(y[idx], a[idx]) for idx in _resamples(groups, n, seed)]
    lo, hi = _interval([diff for diff in diffs if not math.isnan(diff)])
    return {"diff": stat(y, b) - stat(y, a), "lo": lo, "hi": hi}


def mcnemar(correct_a: ArrayLike, correct_b: ArrayLike) -> float:
    """Exact two-sided McNemar p-value: a binomial test on the items exactly one of the two arms gets right."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    only_a, only_b = int(np.sum(a & ~b)), int(np.sum(~a & b))
    discordant = only_a + only_b
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, i) for i in range(min(only_a, only_b) + 1)) / 2**discordant
    return min(1.0, 2 * tail)
