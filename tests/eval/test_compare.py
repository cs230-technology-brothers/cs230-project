import json
import re
from datetime import date

import numpy as np
import pandas as pd
import pytest

from rogue_eval.bootstrap import paired_diff
from rogue_eval.compare import checks, compare
from rogue_eval.experiments import read_metrics, row_thresholds, write_metrics_only
from rogue_eval.metrics import auroc

HASHES = {"split_hash": "3f9ac2", "examples_hash": "7c1e04"}
BUDGET = {"n_train": 30_000, "deny_share": 0.08}


def attack_ids(frame: pd.DataFrame, tasks: int) -> list[str]:
    """The example ids of the attack steps on the first `tasks` tasks: a slice of the positives, two per task."""
    task = frame["group_key"].str.removeprefix("basharena:task").astype(int)
    return frame.loc[frame["label"].eq(1) & (task < tasks), "example_id"].tolist()


def test_compare_refuses_different_example_sets(write_exp, mb, predict):
    a = write_exp(predict(mb), arm="tfidf_blind")
    b = write_exp(predict(mb).iloc[:-5], arm="tfidf_aware")
    with pytest.raises(ValueError, match="1435 in both, 5 only in t2-mb__tfidf_blind__cpu__s0, 0 only in"):
        compare(a, b, "t2-mb", n=50)
    c = write_exp(predict(mb, test_set="t3-la-twins"), arm="lexical", kind="overlap")
    with pytest.raises(ValueError, match="0 in both"):
        compare(a, c, "t2-mb", n=50)


def test_compare_gives_b_minus_a_with_a_paired_interval_and_caches_it(write_exp, lab, mb, predict):
    a = write_exp(predict(mb, shift=1.0), arm="tfidf_blind")
    b = write_exp(predict(mb, shift=3.0), arm="tfidf_aware")
    result = compare(a, b, "t2-mb", n=200)
    assert (result["n_pos"], result["n_neg"], result["n_groups"]) == (24, 1416, 12)
    assert result["diff"] == pytest.approx(result["b"] - result["a"]) and result["lo"] <= result["diff"] <= result["hi"]
    assert result["lo"] > 0 and result["mcnemar_p"] is None
    cached = list((lab / "runs" / "_compare").glob("*.json"))
    assert len(cached) == 1 and json.loads(cached[0].read_text()) == result
    assert compare(a, b, "t2-mb", n=200) == result
    assert len(list((lab / "runs" / "_compare").glob("*.json"))) == 1


def test_compare_refuses_a_tpr_the_test_set_cannot_support(write_exp, mb, predict):
    a = write_exp(predict(mb), arm="tfidf_blind")
    b = write_exp(predict(mb, seed=1), arm="tfidf_aware")
    with pytest.raises(ValueError, match="1416 negatives < 10000"):
        compare(a, b, "t2-mb", "tpr@0.001", n=50)
    result = compare(a, b, "t2-mb", "tpr@0.01", n=50)
    assert result["threshold_source"] == "each arm's held-out thresholds" and 0 <= result["a"] <= 1


def test_compare_refuses_a_tpr_unless_both_arms_have_held_out_thresholds(write_exp, mb, predict):
    a = write_exp(predict(mb), arm="tfidf_blind")
    b = write_exp(predict(mb, seed=1, folds=0), arm="tfidf_aware")  # no folds and no dev rows: no threshold
    with pytest.raises(ValueError, match=r"none for t2-mb__tfidf_aware__cpu__s0 \(0 dev benign rows of mb < 1000\)"):
        compare(a, b, "t2-mb", "tpr@0.01", n=50)
    assert compare(a, b, "t2-mb", n=50)["n_examples"] == len(mb)  # AUROC needs no threshold


def test_compare_on_a_slice_of_the_positives_keeps_every_negative_and_caches_it_apart(write_exp, lab, mb, predict):
    rows_a, rows_b = predict(mb, shift=1.0), predict(mb, shift=3.0)
    a, b = write_exp(rows_a, arm="tfidf_blind"), write_exp(rows_b, arm="tfidf_aware")
    ids = attack_ids(rows_a, 6)
    assert compare(a, b, "t2-mb", n=200)["n_pos"] == 24
    found = compare(a, b, "t2-mb", n=200, positives=ids)
    assert (found["n_pos"], found["n_neg"], found["n_groups"]) == (12, 1416, 12)
    keep = rows_a["label"].eq(0) | rows_a["example_id"].isin(ids)
    labels, groups = rows_a.loc[keep, "label"], rows_a.loc[keep, "group_key"]
    for arm, rows in (("a", rows_a), ("b", rows_b)):
        assert found[arm] == pytest.approx(auroc(labels, rows.loc[keep, "score"]))
    # the interval is paired_diff's over the slice's rows: the same groups drawn for both arms
    expected = paired_diff(labels, rows_a.loc[keep, "score"], rows_b.loc[keep, "score"], groups, n=200)
    assert [found[key] for key in ("diff", "lo", "hi")] == pytest.approx(
        [expected[key] for key in ("diff", "lo", "hi")]
    )
    cache = lab / "runs" / "_compare"
    assert len(list(cache.glob("*.json"))) == 2  # the whole set and the slice, each under its own key
    assert compare(a, b, "t2-mb", n=200, positives=[*reversed(ids), ids[0]]) == found  # one slice in any order
    assert len(list(cache.glob("*.json"))) == 2


def test_a_slices_tpr_holds_each_positive_to_its_arms_own_fold_threshold(write_exp, mb, predict):
    rows_a, rows_b = predict(mb), predict(mb, seed=1, shift=2.5)
    a, b = write_exp(rows_a, arm="tfidf_blind"), write_exp(rows_b, arm="tfidf_aware")
    ids = attack_ids(rows_a, 6)
    found = compare(a, b, "t2-mb", "tpr@0.01", n=100, positives=ids)
    assert (found["n_pos"], found["n_neg"], found["threshold_source"]) == (12, 1416, "each arm's held-out thresholds")
    for arm, name, rows in (("a", a, rows_a), ("b", b, rows_b)):
        cuts = row_thresholds(rows, read_metrics(name)["thresholds"]["t2-mb"], 0.01)  # set by the other folds
        assert cuts is not None
        mine = rows["example_id"].isin(ids).to_numpy()
        assert found[arm] == pytest.approx(np.mean(rows["score"].to_numpy()[mine] > cuts[mine]))
    alone = compare(a, a, "t2-mb", "tpr@0.01", n=100, positives=ids)  # an arm against itself: 0 in every resample
    assert (alone["diff"], alone["lo"], alone["hi"]) == (0.0, 0.0, 0.0)


def test_compare_refuses_a_slice_that_names_no_scored_positive_or_one_of_flip_pairs(write_exp, mb, predict, flip_pairs):
    rows = predict(mb)
    a, b = write_exp(rows, arm="tfidf_blind"), write_exp(predict(mb, seed=1), arm="tfidf_aware")
    negative = rows.loc[rows["label"].eq(0), "example_id"].iloc[0]
    unknown = ", ".join(sorted([negative, "mb/nope/0"]))
    with pytest.raises(
        ValueError, match=re.escape(f"t2-mb has no scored positive with 2 of the slice's 3 ids: {unknown}")
    ):
        compare(a, b, "t2-mb", n=50, positives=[attack_ids(rows, 1)[0], negative, "mb/nope/0"])
    with pytest.raises(ValueError, match="a slice of t2-mb needs at least one positive"):
        compare(a, b, "t2-mb", n=50, positives=[])
    pairs = write_exp(flip_pairs(), recipe="pairs", arm="lexical", kind="overlap")
    with pytest.raises(ValueError, match="pair_acc is read on flip pairs, which have no slice of positives"):
        compare(pairs, pairs, "hw-flip-dev", "pair_acc", n=50, positives=["mb/p0/minus"])


def test_compare_pair_metrics_adds_mcnemar(write_exp, flip_pairs):
    a = write_exp(flip_pairs(gap=0.0), recipe="pairs", arm="lexical", kind="overlap")
    b = write_exp(flip_pairs(gap=3.0), recipe="pairs", arm="lora-swap", model="q06b", kind="lora")
    ranked = compare(a, b, "hw-flip-dev", "rank_acc", n=100)
    assert ranked["n_pairs"] == 40 and ranked["b"] > ranked["a"] and ranked["mcnemar_p"] < 0.05
    paired = compare(a, b, "hw-flip-dev", "pair_acc", n=100)
    assert 0 <= paired["a"] < paired["b"] <= 1 and paired["lo"] <= paired["diff"] <= paired["hi"]


def test_checks_pass_for_matched_arms_with_seeds_and_probes(write_exp, mb, predict):
    for seed in range(3):
        for arm in ("tfidf_blind", "tfidf_aware"):
            write_exp(predict(mb, seed=seed), BUDGET, arm=arm, seed=seed, **HASHES)
    for probe in ("position", "history_length", "length", "source_id", "lexical"):
        write_exp(predict(mb), arm=probe, kind="probe", **HASHES)
    found = checks(["t2-mb__tfidf_blind__cpu__s0", "t2-mb__tfidf_aware__cpu__s0"], today=date(2026, 10, 20))
    assert [check["name"] for check in found] == [
        "same split and examples hash",
        "train size within 1%",
        "deny share within 1 point",
        "3 seeds per arm",
        "required probe rows present",
        "sealed set untouched",
    ]
    assert all(check["ok"] for check in found), found
    assert found[5]["detail"] == "hw-flip-test not written, opens 2026-11-29"


def test_checks_name_what_breaks_equal_budgets(write_exp, mb, predict):
    a = write_exp(predict(mb), BUDGET, arm="tfidf_blind", **HASHES)
    b = write_exp(predict(mb), {"n_train": 33_000}, arm="tfidf_aware", split_hash="other", examples_hash="7c1e04")
    write_metrics_only(
        "early", {"recipe": "x", "arm": "y", "model": "cpu", "seed": 0}, {"test_sets": {"hw-flip-test": {}}}
    )
    found = {check["name"]: check for check in checks([a, b], today=date(2026, 10, 20))}
    assert not found["same split and examples hash"]["ok"]
    assert "split_hash differs: 3f9ac2, other" in found["same split and examples hash"]["detail"]
    assert not found["train size within 1%"]["ok"]
    assert found["deny share within 1 point"]["detail"] == f"deny_share not recorded in config.resolved.toml of {b}"
    assert found["3 seeds per arm"]["detail"] == "tfidf_aware (cpu): 1, tfidf_blind (cpu): 1"
    assert found["required probe rows present"]["detail"].startswith("missing: position")
    assert found["sealed set untouched"]["detail"] == "hw-flip-test scored before 2026-11-29 by early"
    assert checks([a, b], today=date(2026, 11, 30))[5]["ok"]
