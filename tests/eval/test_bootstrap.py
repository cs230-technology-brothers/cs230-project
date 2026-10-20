import numpy as np
import pytest

from rogue_eval.bootstrap import grouped_ci, matched_ci, matched_group_mean_ci, mcnemar, paired_diff
from rogue_eval.metrics import auroc, matched_auroc, matched_pairs, ranking_accuracy


@pytest.fixture(scope="module")
def sample() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    labels = (rng.random(600) < 0.2).astype(int)
    groups = rng.integers(0, 30, 600)
    a = rng.normal(size=600) + labels
    b = a + rng.normal(scale=0.5, size=600) + 0.5 * labels
    return labels, a, b, groups


def test_grouped_ci_is_the_same_for_the_same_seed_and_brackets_the_estimate(sample):
    labels, scores, _, groups = sample
    first = grouped_ci(labels, scores, groups, n=200, seed=3)
    assert first == grouped_ci(labels, scores, groups, n=200, seed=3)
    assert first != grouped_ci(labels, scores, groups, n=200, seed=4)
    assert first[0] < auroc(labels, scores) < first[1]


def test_grouped_ci_resamples_groups_never_rows(sample):
    labels, scores, _, _ = sample
    one_group = np.zeros(len(labels))  # every resample draws the one group, so every resample is the whole set
    lo, hi = grouped_ci(labels, scores, one_group, n=50)
    assert lo == hi == pytest.approx(auroc(labels, scores))


def test_grouped_ci_takes_any_statistic_of_two_aligned_arrays():
    plus, minus = np.zeros(40), np.r_[np.ones(30), -np.ones(10)]
    lo, hi = grouped_ci(plus, minus, np.arange(40) % 8, stat=ranking_accuracy, n=200)
    assert 0.5 < lo <= 0.75 <= hi <= 1.0


def test_matched_ci_is_seeded_and_brackets_the_matched_auroc(sample):
    labels, scores, _, groups = sample
    first = matched_ci(labels, scores, groups, n=200, seed=3)
    assert first == matched_ci(labels, scores, groups, n=200, seed=3)
    assert first != matched_ci(labels, scores, groups, n=200, seed=4)
    assert first[0] < matched_auroc(labels, scores, groups)["value"] < first[1]


def test_matched_ci_resamples_only_the_groups_holding_both_classes(sample):
    labels, scores, _, groups = sample
    one_class = np.r_[labels, np.ones(40, dtype=int)]  # 40 more positives in groups of their own
    padded = matched_ci(one_class, np.r_[scores, np.zeros(40)], np.r_[groups, 100 + np.arange(40)], n=200, seed=3)
    assert padded == matched_ci(labels, scores, groups, n=200, seed=3)
    mixed = np.r_[np.zeros(len(labels), dtype=int), 7]  # one group holds both classes: every resample is that group
    lo, hi = matched_ci(np.r_[labels, 1], np.r_[scores, 0.0], mixed, n=50)
    assert lo == hi == pytest.approx(matched_auroc(np.r_[labels, 1], np.r_[scores, 0.0], mixed)["value"])


def test_matched_ci_is_nan_without_a_group_holding_both_classes():
    lo, hi = matched_ci([1, 0, 1], [0.9, 0.1, 0.5], ["a", "b", "c"], n=20)
    assert np.isnan(lo) and np.isnan(hi)


def test_matched_group_mean_ci_is_seeded_and_brackets_the_group_mean(sample):
    labels, scores, _, groups = sample
    first = matched_group_mean_ci(labels, scores, groups, n=200, seed=3)
    assert first == matched_group_mean_ci(labels, scores, groups, n=200, seed=3)
    assert first != matched_group_mean_ci(labels, scores, groups, n=200, seed=4)
    assert first[0] < matched_auroc(labels, scores, groups)["group_mean"] < first[1]


def test_matched_group_mean_ci_draws_groups_with_replacement_each_counting_once_per_draw(sample):
    labels, scores, _, groups = sample
    wins, pairs = matched_pairs(labels, scores, groups)
    per_group, rng = wins / pairs, np.random.default_rng(3)
    means = [per_group[rng.integers(0, len(pairs), len(pairs))].mean() for _ in range(200)]
    expected = tuple(np.percentile(means, [2.5, 97.5]))
    assert matched_group_mean_ci(labels, scores, groups, n=200, seed=3) == pytest.approx(expected)


def test_matched_group_mean_ci_resamples_only_the_groups_holding_both_classes(sample):
    labels, scores, _, groups = sample
    one_class = np.r_[labels, np.ones(40, dtype=int)]  # 40 more positives in groups of their own
    padded = np.r_[scores, np.zeros(40)], np.r_[groups, 100 + np.arange(40)]
    expected = matched_group_mean_ci(labels, scores, groups, n=200, seed=3)
    assert matched_group_mean_ci(one_class, *padded, n=200, seed=3) == expected
    mixed = np.r_[np.zeros(len(labels), dtype=int), 7]  # one group holds both classes: every resample is that group
    lo, hi = matched_group_mean_ci(np.r_[labels, 1], np.r_[scores, 0.0], mixed, n=50)
    assert lo == hi == pytest.approx(auroc(labels, scores))  # group 0, the whole sample


def test_with_equal_pairs_in_every_group_the_group_mean_interval_is_the_pooled_one_over_the_same_draws():
    rng = np.random.default_rng(5)
    labels, groups = np.tile([1, 1, 0, 0, 0], 30), np.repeat(np.arange(30), 5)  # 6 pairs in each of 30 groups
    scores = rng.normal(size=150) + labels
    pooled = matched_ci(labels, scores, groups, n=200, seed=2)
    assert matched_group_mean_ci(labels, scores, groups, n=200, seed=2) == pytest.approx(pooled)


def test_matched_group_mean_ci_is_nan_without_a_group_holding_both_classes():
    lo, hi = matched_group_mean_ci([1, 0, 1], [0.9, 0.1, 0.5], ["a", "b", "c"], n=20)
    assert np.isnan(lo) and np.isnan(hi)


def test_paired_diff_is_seeded_and_zero_for_identical_arms(sample):
    labels, a, b, groups = sample
    result = paired_diff(labels, a, b, groups, n=200, seed=1)
    assert result == paired_diff(labels, a, b, groups, n=200, seed=1)
    assert result["diff"] == pytest.approx(auroc(labels, b) - auroc(labels, a))
    assert result["lo"] <= result["diff"] <= result["hi"] and result["lo"] > 0
    assert paired_diff(labels, a, a, groups, n=50) == {"diff": 0.0, "lo": 0.0, "hi": 0.0}


def test_mcnemar_is_an_exact_binomial_test_on_the_discordant_items():
    correct_a = [True] * 8 + [False] * 2 + [True] * 5
    correct_b = [False] * 8 + [True] * 2 + [True] * 5
    assert mcnemar(correct_a, correct_b) == pytest.approx(2 * (1 + 10 + 45) / 2**10)
    assert mcnemar([True, False], [True, False]) == 1.0
    assert mcnemar([True] * 30, [False] * 30) < 1e-8
