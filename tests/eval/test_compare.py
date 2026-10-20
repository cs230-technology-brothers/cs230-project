import json
from datetime import date

import pytest

from rogue_eval.compare import checks, compare
from rogue_eval.experiments import write_metrics_only

HASHES = {"split_hash": "3f9ac2", "examples_hash": "7c1e04"}
BUDGET = {"n_train": 30_000, "deny_share": 0.08}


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
