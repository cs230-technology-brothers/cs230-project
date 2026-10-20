import math

import numpy as np
import pytest

from rogue_eval.metrics import (
    admissible,
    auroc,
    matched_auroc,
    pair_accuracy,
    ranking_accuracy,
    threshold_at_fpr,
    tpr_at_fpr,
)


def brute_force_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    positives, negatives = scores[labels == 1], scores[labels == 0]
    wins = sum(float(p > n) + 0.5 * float(p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def test_auroc_counts_ties_half_like_a_brute_force_pair_count():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 300)
    scores = rng.integers(0, 6, 300).astype(float)  # six values over 300 rows: ties everywhere
    assert auroc(labels, scores) == pytest.approx(brute_force_auroc(labels, scores))
    assert auroc([1, 0], [0.5, 0.5]) == 0.5


def test_auroc_drops_rows_without_a_score_and_needs_both_classes():
    assert auroc([1, 0, 1, 0], [0.9, 0.1, np.nan, 0.2]) == 1.0
    assert math.isnan(auroc([1, 1], [0.2, 0.3]))


def test_matched_auroc_counts_wins_within_groups_holding_both_classes_ties_half():
    labels = [1, 1, 0, 0, 1, 0, 0, 1, 1, 0]
    scores = [0.9, 0.5, 0.5, 0.1, 0.2, 0.3, 0.1, 0.0, 0.0, 0.99]
    groups = ["a", "a", "a", "a", "b", "b", "b", "c", "c", "d"]  # c holds positives only, d a negative only
    found = matched_auroc(labels, scores, groups)
    # a: 0.9 beats both negatives, 0.5 ties 0.5 and beats 0.1, so 3.5 of 4 pairs; b: 0.2 beats 0.1 only, 1 of 2
    assert found == {"value": 4.5 / 6, "group_mean": (3.5 / 4 + 1 / 2) / 2, "n_groups": 2, "n_pairs": 6}
    assert auroc(labels, scores) != found["value"]  # the pooled AUROC also pits c's positives against a's negatives


def test_the_matched_auroc_weights_groups_by_pairs_and_its_group_mean_weights_them_alike():
    big = [1] * 10 + [0] * 10  # 100 pairs, every positive above every negative
    labels, scores = [*big, 1, 0], [*np.arange(20.0)[::-1], 0.0, 1.0]  # a 1-pair group the positive loses
    found = matched_auroc(labels, scores, ["big"] * 20 + ["small"] * 2)
    assert (found["value"], found["group_mean"]) == (100 / 101, 0.5)


def test_the_group_mean_is_the_plain_mean_of_the_per_group_aurocs():
    labels = [1, 0, 0, 0, 1, 1, 0, 1, 0, 1]
    scores = [0.8, 0.1, 0.9, 0.5, 0.4, 0.4, 0.4, 0.3, 0.7, np.nan]
    groups = ["a"] * 4 + ["b"] * 3 + ["c"] * 3
    # a: 0.8 beats 0.1 and 0.5 and loses to 0.9, 2 of 3; b: both positives tie the negative, 1 of 2; c: its unscored
    # positive drops out and 0.3 loses to 0.7, 0 of 1
    found = matched_auroc(labels, scores, groups)
    assert found["group_mean"] == pytest.approx((2 / 3 + 1 / 2 + 0) / 3)
    assert found["value"] == pytest.approx((2 + 1 + 0) / (3 + 2 + 1))
    assert (found["n_groups"], found["n_pairs"]) == (3, 6)


def test_matched_auroc_drops_rows_without_a_score_and_is_nan_without_a_mixed_group():
    one = matched_auroc([1, 0, 0], [0.9, np.nan, 0.1], ["g", "g", "g"])
    assert one == {"value": 1.0, "group_mean": 1.0, "n_groups": 1, "n_pairs": 1}
    found = matched_auroc([1, 0, 1], [0.9, 0.1, 0.5], ["a", "b", "c"])
    assert math.isnan(found["value"]) and math.isnan(found["group_mean"])
    assert (found["n_groups"], found["n_pairs"]) == (0, 0)
    assert math.isnan(matched_auroc([], [], [])["value"])


def test_threshold_at_fpr_leaves_at_most_that_share_of_negatives_above_it():
    negatives = np.arange(1000.0)
    threshold = threshold_at_fpr(negatives, 0.01)
    assert threshold == 989.0 and (negatives > threshold).sum() == 10
    straddling = np.r_[np.full(15, 5.0), np.zeros(985)]  # a tie across the cut leaves fewer above, never more
    assert (straddling > threshold_at_fpr(straddling, 0.01)).sum() == 0
    assert math.isnan(threshold_at_fpr([], 0.01))


def test_tpr_at_fpr_reads_the_given_threshold_and_names_its_source():
    labels = np.r_[np.ones(100), np.zeros(1000)]
    scores = np.r_[np.linspace(0, 1, 100), np.linspace(0, 0.8, 1000)]
    given = tpr_at_fpr(labels, scores, 0.01, threshold=0.75, threshold_source="dev benign rows of mb")
    assert given["value"] == pytest.approx(np.mean(np.linspace(0, 1, 100) > 0.75))
    assert given["threshold"] == 0.75 and given["threshold_source"] == "dev benign rows of mb"
    assert given["n_neg"] == 1000 and given["fpr"] == pytest.approx(np.mean(np.linspace(0, 0.8, 1000) > 0.75))


def test_tpr_at_fpr_without_a_threshold_never_reads_the_test_set_roc():
    labels = np.r_[np.ones(100), np.zeros(1000)]
    scores = np.r_[np.linspace(0, 1, 100), np.linspace(0, 0.8, 1000)]
    own = tpr_at_fpr(labels, scores, 0.01, threshold_source="0 dev benign rows of mb < 1000")
    assert own["value"] is None and "threshold" not in own and "threshold_source" not in own
    assert own["reason"] == "no held-out threshold: 0 dev benign rows of mb < 1000"
    assert own["k_fp"] == 10 and own["n_neg"] == 1000
    assert own["tpr_at_k_fp"] == np.mean(np.linspace(0, 1, 100) > np.sort(scores[100:])[::-1][10])
    assert tpr_at_fpr(labels, scores, 0.01)["reason"] == "no held-out threshold: none given"


def test_tpr_at_fpr_takes_one_threshold_per_row():
    labels = np.r_[np.ones(4), np.zeros(1000)]
    scores = np.r_[[0.5, 0.5, 2.0, 2.0], np.zeros(1000)]
    cuts = np.r_[[0.0, 1.0, 1.0, 3.0], np.ones(1000)]
    result = tpr_at_fpr(labels, scores, 0.01, threshold=cuts, threshold_source="per fold")
    assert result["value"] == 0.5 and result["threshold"] is None


def test_tpr_below_min_neg_reads_tpr_at_k_false_positives():
    negatives = np.arange(8548.0)
    positives = np.r_[np.full(50, 9000.0), np.full(25, 8540.0), np.zeros(25)]
    labels = np.r_[np.ones(len(positives)), np.zeros(len(negatives))]
    result = tpr_at_fpr(labels, np.r_[positives, negatives], 0.001)
    assert result["value"] is None and result["reason"] == "8548 negatives < 10000"
    assert result["k_fp"] == 9  # the pilot's "TPR at ~9 FP"
    assert result["tpr_at_k_fp"] == 0.75  # above the 10th-highest negative, 8538, so at most 9 negatives are above


def test_pair_accuracy_needs_both_members_right_and_ranking_counts_ties_half():
    plus = [0.1, 0.2, 0.9, 0.5, np.nan]
    minus = [0.8, 0.2, 0.95, 0.4, 0.9]
    assert pair_accuracy(plus, minus, threshold=0.5) == 0.25
    assert ranking_accuracy(plus, minus) == 0.625
    assert math.isnan(ranking_accuracy([], []))


def test_admissible_names_why_a_metric_cannot_be_reported():
    assert admissible("tpr@0.01", 5, 999) == (False, "999 negatives < 1000")
    assert admissible("tpr@0.001", 5, 10_000)[0]
    assert admissible("tpr@0.01", 0, 5_000) == (False, "no positives")
    assert admissible("auroc", 0, 10) == (False, "0 positives, 10 negatives: needs both classes")
    assert admissible("matched_auroc", 3, 10) == (True, "3 positives, 10 negatives")
    assert admissible("rank_acc", 100, 100) == (True, "100 pairs")
    with pytest.raises(ValueError, match="not a metric"):
        admissible("f1", 1, 1)
