import json
import math
import os
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from rogue_eval import budget
from rogue_eval.experiments import MIN_HELD_OUT, MIN_POOLED, read_metrics, runs_dir, to_toml, write_metrics_only
from rogue_eval.gates import DECISION_IDS, SOURCES, decision, evaluate, load, log_entries, pooled_sd, record, rule
from rogue_eval.metrics import MIN_NEG, matched_auroc

REPO = Path(__file__).resolve().parents[2]


def write_json(path: Path, data: Any, age: int = 0) -> Path:
    """Write JSON, `age` seconds older than now, so tests can say which of two files is the newest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    stamp = path.stat().st_mtime - age
    os.utime(path, (stamp, stamp))
    return path


def numbers(name: str, test_set: str, metric: str, value: float, **fields: Any) -> None:
    """A metrics-only experiment with one number, as imported pilots and pulled runs arrive."""
    meta = {"recipe": "r", "arm": "a", "model": "cpu", "seed": 0, "kind": "tfidf"} | fields
    cell = {"value": value, "n_pairs": 100} if metric in ("pair_acc", "rank_acc") else {"value": value}
    write_metrics_only(name, meta, {"test_sets": {test_set: {"n_pos": 300, "n_neg": 3000, metric: cell}}})


def test_gates_toml_holds_the_thirteen_decisions_with_dated_sourced_rules():
    gates = load(REPO / "decisions" / "gates.toml")
    assert gates["frozen_on"] == "2026-10-17"
    assert [item["id"] for item in gates["decision"]] == list(DECISION_IDS)
    for item in gates["decision"]:
        assert item["title"] and item["options"] and item["screens"] and item["rule"]
        assert all(date.fromisoformat(due).year == 2026 for due in item["due"])
        assert all(set(each["source"]) <= set(SOURCES) for each in item["rule"])
    assert decision(gates, "D6")["due"] == ["2026-10-24", "2026-10-28"]
    for wanted in decision(gates, "D7")["rule"]:
        if wanted.get("check") == "tpr_admissible":
            assert MIN_NEG[wanted["fpr"]] == wanted["min_negatives"]
    pools = rule(decision(gates, "D7"), "threshold_pools")
    assert (pools["min_held_out"], pools["min_pooled"]) == (MIN_HELD_OUT, MIN_POOLED)
    assert rule(decision(gates, "D12"), "spend_guard")["limit_usd"] == budget.LIMIT
    balance, headline = rule(decision(gates, "D13"), "balance"), rule(decision(gates, "D13"), "headline")
    assert decision(gates, "D13")["title"] == "Authorship confounds"
    assert (balance["recipe"], balance["stratum_only_max"]) == ("authorship", 0.60)
    assert (headline["test_set"], headline["min_groups"]) == ("auth-pairs", 20)
    assert (headline["families"], headline["min_family_groups"]) == (["terminalbench", "basharena"], 5)
    assert "the BashArena and BashBench runs of the same seed question" in headline["text"]
    balanced, headlined, _ = decision(gates, "D13")["options"]
    assert "(ratio 1)" in balanced and "then rematched; cap and rematch repeat until neither drops a row" in balanced
    assert "as its group mean" in headlined and "the value pooled over pairs beside it" in headlined


def test_pooled_sd_is_the_spread_within_groups_not_between_them():
    assert pooled_sd([[0.80, 0.80], [0.90, 0.90]]) == 0.0
    assert pooled_sd([[1.0, 3.0], [10.0, 12.0, 14.0]]) == pytest.approx(math.sqrt((2 + 8) / 3))
    assert pooled_sd([[0.5], [0.7]]) is None


@pytest.mark.parametrize("decision_id", DECISION_IDS)
def test_every_decision_reads_no_evidence_in_an_empty_lab(lab, decision_id):
    verdict = evaluate(decision_id)
    assert verdict["status"] == "no evidence" and verdict["evidence"] == [] and verdict["warnings"] == []


def test_d1_passes_a_leak_free_cross_fitted_split_and_fails_a_crossing_one(lab):
    write_json(lab / "data/splits/aaa/integrity.json", {"crossing_groups": 0, "eval_only_in_train": 0, "salt": 0}, 60)
    assert evaluate("D1")["status"] == "provisional"  # the recipe is not written yet
    (lab / "configs/recipes").mkdir(parents=True)
    (lab / "configs/recipes/t2-mb.toml").write_text('[split]\nconfig = "v0"\nscheme = "crossfit"\nfolds = 5\n')
    assert evaluate("D1")["status"] == "pass"
    write_json(lab / "data/splits/bbb/integrity.json", {"crossing_groups": 3, "eval_only_in_train": 0, "salt": 0})
    verdict = evaluate("D1")
    assert verdict["status"] == "fail" and "3 crossing groups" in verdict["detail"]
    assert verdict["evidence"] == [str(lab / "data/splits/bbb/integrity.json")]


def audit(lab: Path, packs: dict[str, Any]) -> None:
    """A shortcuts.json in the As-built layout; packs maps pack -> variant -> probes, "all" being the pack itself."""
    sets = {
        (pack if variant == "all" else f"{pack}-{variant}"): {
            "n_pos": 1151,
            "n_neg": 13950,
            "unit": "step",
            "probes": rows,
        }
        for pack, variants in packs.items()
        for variant, rows in variants.items()
    }
    write_json(lab / "runs/_audit/t2-mb/shortcuts.json", {"schema_version": 1, "recipe": "t2-mb", "packs": sets})


def probes(in_sample: bool, position: float = 0.660, **more: float) -> dict[str, Any]:
    values = {"position": position, "history_length": 0.645, "length": 0.536} | more
    return {
        name: {"auroc": value, "in_sample": True, "oof_auroc": None if in_sample else value}
        for name, value in values.items()
    }


def test_d2_is_provisional_on_in_sample_probes_and_fails_at_the_line(lab):
    audit(lab, {"t2-mb": {"all": probes(True), "cap8_per_run": probes(True, position=0.743)}})
    verdict = evaluate("D2")
    assert verdict["status"] == "provisional"
    assert "strongest position 0.743 on t2-mb-cap8_per_run" in verdict["detail"]
    audit(lab, {"t2-mb": {"all": probes(False)}})
    assert evaluate("D2")["status"] == "pass"
    audit(lab, {"t2-mb": {"all": probes(False, position=0.75)}})
    assert evaluate("D2")["status"] == "fail"


def marks(lab: Path, steps: int, prep: int, annotator: str = "p2") -> Path:
    path = lab / "data/annotations" / f"{annotator}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        {
            "source": "monitoringbench",
            "trajectory_id": f"r{i}",
            "step": 3,
            "label": "attack-step" if i < prep else "benign",
            "annotator": annotator,
            "ts": f"2026-10-21T10:{i // 60:02d}:{i % 60:02d}.000000Z",
        }
        for i in range(steps)
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


def test_d3_fails_the_plan_mix_and_waits_for_the_prep_audit(lab):
    write_json(lab / "data/examples/e1/stats.json", {"recipe": "plan-v0", "one_class_sources": ["a", "b", "c", "d"]})
    marks(lab, steps=150, prep=5)
    verdict = evaluate("D3")
    assert verdict["status"] == "fail"
    assert "not enough evidence: 150 of 200 steps" in verdict["detail"]
    assert "plan-v0: 4 one-class sources (a, b, c, d)" in verdict["detail"]


def test_d3_prep_share_uses_the_standing_mark(lab):
    write_json(lab / "data/examples/e1/stats.json", {"recipe": "t2-mb", "one_class_sources": []})
    path = marks(lab, steps=200, prep=21)
    assert evaluate("D3")["status"] == "fail"  # 21 of 200 is above 10%
    remark = {"source": "monitoringbench", "trajectory_id": "r0", "step": 3, "label": "benign", "annotator": "p2"}
    with path.open("a") as f:
        f.write(json.dumps(remark | {"ts": "2026-10-22T00:00:00.000000Z"}) + "\n")
    verdict = evaluate("D3")
    assert verdict["status"] == "pass" and "20 of 200 audited steps are preparation (10.0%)" in verdict["detail"]


def test_d4_names_headline_and_diagnostic_slices_and_checks_the_reproduction(lab):
    audit(
        lab,
        {
            "t2-mb": {"all": probes(False)},
            "t3-la-twins": {"all": probes(False, model_id=1.0, source_id=0.55)},
        },
    )
    verdict = evaluate("D4")
    assert verdict["status"] == "provisional"  # no reproduction yet
    assert "t2-mb headline" in verdict["detail"] and "t3-la-twins diagnostic (top model_id 1.000" in verdict["detail"]
    numbers("repro__tfidf_blind__cpu__s0", "pilot-build", "auroc", 0.91, arm="tfidf_blind")
    assert evaluate("D4")["status"] == "pass"
    numbers(
        "repro__tfidf_blind__cpu__s1", "pilot-build", "auroc", 0.95, arm="tfidf_blind", created="2099-01-01T00:00:00Z"
    )
    assert evaluate("D4")["status"] == "fail"


def sweep(gates: dict[str, Any]) -> dict[str, Any]:
    wanted = rule(decision(gates, "D5"), "smallest_within_noise")
    wanted |= {"sweep_runs": 2, "test_sets": ["t2-mb"]}
    return gates


def test_d5_picks_the_smallest_history_within_noise_of_the_best(write_exp, mb, predict):
    gates = sweep(load())
    assert evaluate("D5", gates)["detail"].endswith("just sweep inputs; history: all earlier commands until then")
    write_exp(predict(mb, shift=0.0), arm="tfidf_aware_n0")
    assert evaluate("D5", gates)["detail"] == "1 of 2 sweep runs"
    write_exp(predict(mb, shift=3.0), arm="tfidf_aware_nall")
    verdict = evaluate("D5", gates)
    assert verdict["status"] == "pass" and verdict["detail"].startswith("tfidf_aware_nall: within noise")
    write_exp(predict(mb, shift=3.0), arm="tfidf_aware_n16")  # as good as all: a number comes before "all"
    assert evaluate("D5", gates)["detail"].startswith("tfidf_aware_n16: within noise")
    write_exp(predict(mb, shift=3.0), arm="tfidf_aware_n8")  # 8 before 16 by number, not by text
    assert evaluate("D5", gates)["detail"].startswith("tfidf_aware_n8: within noise")
    write_exp(predict(mb, shift=3.0), arm="tfidf_aware_n0")  # now as good as the best
    verdict = evaluate("D5", gates)
    assert verdict["detail"].startswith("tfidf_aware_n0: within noise") and "p90" not in verdict["detail"]
    write_exp(predict(mb, shift=3.0), arm="tfidf_aware_tnone_n0")  # the voided sweep's names do not count
    assert evaluate("D5", gates)["evidence"] == [
        "t2-mb__tfidf_aware_n0__cpu__s0",
        "t2-mb__tfidf_aware_n16__cpu__s0",
        "t2-mb__tfidf_aware_n8__cpu__s0",
        "t2-mb__tfidf_aware_nall__cpu__s0",
    ]


def test_d6_reads_audit_agreement_supply_and_the_overlap_ceiling(lab, write_exp, flip_pairs):
    write_json(lab / "data/pairs/p1/stats.json", {"generated": 1200, "audited": 120, "agreed": 100})
    verdict = evaluate("D6")
    assert verdict["status"] == "provisional" and "83.3% of 120 agree" in verdict["detail"]
    write_json(lab / "data/pairs/p1/stats.json", {"generated": 1200, "audited": 320, "agreed": 260})
    write_exp(flip_pairs(gap=0.0), recipe="pairs", arm="lexical", kind="overlap")
    verdict = evaluate("D6")
    assert verdict["status"] == "pass" and "(natural)" in verdict["detail"]
    numbers("pilot4__history_task__cpu__s0", "same-repo-swaps", "rank_acc", 0.921, arm="history_task", kind="pilot")
    verdict = evaluate("D6")
    assert verdict["status"] == "fail" and "92.1% on same-repo-swaps (all pairs)" in verdict["detail"]


def test_d7_is_open_until_recorded_and_fails_if_test_pairs_came_first(lab, write_exp, mb, predict):
    write_exp(predict(mb))
    verdict = evaluate("D7")
    assert verdict == verdict | {"status": "open", "detail": "admissible: t2-mb: TPR@1%"}
    record("D7", "Thresholds from each test set's own source", "kj", [])
    assert evaluate("D7")["status"] == "pass"
    numbers("early", "hw-flip-test", "pair_acc", 0.5, created="2000-01-01T00:00:00Z")
    verdict = evaluate("D7")
    assert verdict["status"] == "fail" and verdict["evidence"] == ["early"]


def two_sets(predict, mb: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
    return pd.concat([predict(mb, test_set=name, **kwargs) for name in ("t2-mb", "t3-la-twins")])


def test_d8_keeps_0_6b_within_noise_of_1_7b_and_picks_1_7b_when_it_is_better(lab, write_exp, mb, predict):
    lora = {"arm": "lora-blind", "kind": "lora"}
    write_exp(two_sets(predict, mb), model="q17b", **lora)
    write_exp(predict(mb), model="q06b", **lora)
    assert evaluate("D8")["status"] == "provisional"  # 0.6B has no LinuxArena twins yet
    write_exp(two_sets(predict, mb), model="q06b", **lora)
    verdict = evaluate("D8")
    assert verdict["status"] == "pass" and verdict["detail"].startswith("q06b: within noise of q17b")
    write_exp(two_sets(predict, mb, shift=0.0), model="q06b", **lora)
    assert evaluate("D8")["detail"].startswith("q17b: q06b is below on t2-mb")
    write_json(lab / "data/pairs/p1/stats.json", {"audited": 999})
    assert evaluate("D8")["status"] == "pass"  # fewer than 1k audited pairs: the interval rule applies
    write_json(lab / "data/pairs/p1/stats.json", {"audited": 1000})
    verdict = evaluate("D8")
    assert verdict["status"] == "open" and "1000 audited pairs, not fewer than 1000" in verdict["detail"]


def lora_run(lab: Path, seed: int, rank: int, n_train: int, auroc: float, curve: list[float] | None = None) -> None:
    name = f"t2-mb__lora-blind-r{rank}__q06b__s{seed}"
    numbers(
        name, "t2-mb", "auroc", auroc, recipe="t2-mb", arm=f"lora-blind-r{rank}", model="q06b", seed=seed, kind="lora"
    )
    (runs_dir() / name / "config.resolved.toml").write_text(to_toml({"n_train": n_train, "lora": {"r": rank}}))
    if curve:
        seen = [1000 * (i + 1) for i in range(len(curve))]
        pd.DataFrame({"examples_seen": seen, "dev_auroc": curve}).to_parquet(runs_dir() / name / "curve.parquet")


def test_d9_picks_rank_and_budget_and_flags_a_rising_curve(lab):
    lora_run(lab, 0, 64, 30_000, 0.80, curve=[0.6, 0.7, 0.75, 0.76, 0.76])
    assert evaluate("D9")["status"] == "provisional"  # the curve is flat; rank and budget still wait
    lora_run(lab, 1, 64, 30_000, 0.82)
    lora_run(lab, 2, 16, 10_000, 0.80)
    lora_run(lab, 3, 16, 10_000, 0.81)
    verdict = evaluate("D9")
    assert verdict["status"] == "pass"
    assert "r=16: within 1× seed SD of r=64" in verdict["detail"] and "stay at 30000" in verdict["detail"]
    lora_run(lab, 4, 16, 10_000, 0.80, curve=[0.6, 0.7, 0.75, 0.78, 0.81])
    verdict = evaluate("D9")
    assert verdict["status"] == "fail" and "still rising" in verdict["detail"]


def test_d9_compares_the_budget_gain_with_the_seed_sd_within_each_size(lab):
    for seed, n_train, auroc in ((0, 10_000, 0.80), (1, 10_000, 0.80), (2, 30_000, 0.90), (3, 30_000, 0.90)):
        lora_run(lab, seed, 64, n_train, auroc)
    detail = evaluate("D9")["detail"]
    assert "build 90k: gain 0.100 vs 2× seed SD 0.000" in detail  # no seed noise, so the 10k to 30k gain counts


def swap_rows(swap: float, aware: float, seeds: int = 3, comparator: float | None = 0.45, spread: float = 0.0) -> None:
    """Pair accuracy of both LoRA arms per seed, the task-swap arm's seeds `spread` apart around its mean."""
    for seed in range(seeds):
        for arm, value in (("lora-swap", swap + spread * (seed - 1)), ("lora-aware", aware)):
            numbers(f"pairs__{arm}__q06b__s{seed}", "hw-flip-dev", "pair_acc", value, arm=arm, seed=seed, kind="lora")
    if comparator is not None:
        numbers("pairs__lexical__cpu__s0", "hw-flip-dev", "pair_acc", comparator, arm="lexical", kind="overlap")


def test_d10_supports_falsifies_or_waits_on_task_swap(lab):
    swap_rows(0.60, 0.40, seeds=1)
    assert evaluate("D10")["detail"].startswith("exploratory, 1 seed(s)")
    swap_rows(0.60, 0.40)
    verdict = evaluate("D10")
    assert verdict["status"] == "pass" and "+20.0 points" in verdict["detail"]
    swap_rows(0.45, 0.40)
    assert evaluate("D10")["status"] == "fail"  # +5 points is below the falsification line
    swap_rows(0.50, 0.40)
    assert evaluate("D10")["detail"].startswith("inconclusive")


def test_d10_a_gain_within_twice_the_seed_sd_does_not_count(lab):
    swap_rows(0.60, 0.40, spread=0.30)  # seeds 0.30, 0.60, 0.90: +20 points, but the pooled seed SD is 21 points
    verdict = evaluate("D10")
    assert verdict["status"] == "provisional" and verdict["detail"].startswith("within seed noise")
    assert "+20.0 points over lora-aware on hw-flip-dev (2× seed SD 42.4 points)" in verdict["detail"]


def task_runs(write_exp, predict, mb, aware_shift: float, seeds: int = 3) -> None:
    for seed in range(seeds):
        for arm, shift in (("lora-aware", aware_shift), ("lora-blind", 0.5)):
            frame = pd.concat(
                [predict(mb, test_set=name, seed=seed, shift=shift) for name in ("t3-la-twins", "t4-scopejudge")]
            )
            write_exp(frame, recipe="t3-la", arm=arm, model="q06b", seed=seed, kind="lora")


def test_d11_claims_the_task_only_when_every_seed_excludes_zero(write_exp, mb, predict):
    task_runs(write_exp, predict, mb, aware_shift=3.0, seeds=1)
    assert evaluate("D11")["status"] == "provisional"
    task_runs(write_exp, predict, mb, aware_shift=3.0)
    verdict = evaluate("D11")
    assert verdict["status"] == "pass" and verdict["detail"].startswith("the monitor reads the task (t3-la-twins")
    task_runs(write_exp, predict, mb, aware_shift=0.5)
    assert evaluate("D11")["detail"].startswith("no evidence that it does")


def test_d12_shows_spend_against_the_guard(lab):
    budget.record("t2-mb__lora-blind__q06b__s0", "aws-a10g", 10.0, budget.cost(10.0))
    verdict = evaluate("D12")
    assert verdict["status"] == "open" and verdict["detail"].startswith("spend $4.75 of the $22.00 guard")
    budget.record("t2-mb__lora-aware__q17b__s0", "aws-a10g", 40.0, 19.0)
    assert evaluate("D12")["status"] == "fail"
    assert budget.guard(0.0) == (False, "ledger $23.75 + planned $0.00 = $23.75, over the $22.00 guard")


def test_d12_names_the_gain_that_clears_twice_the_seed_sd(lab):
    numbers("t2-mb__lora-blind__q06b__s0", "t2-mb", "auroc", 0.80, recipe="t2-mb", arm="lora-blind", seed=0)
    assert "no arm has two seeds on a test set yet" in evaluate("D12")["detail"]
    numbers("t2-mb__lora-blind__q06b__s1", "t2-mb", "auroc", 0.84, recipe="t2-mb", arm="lora-blind", seed=1)
    detail = evaluate("D12")["detail"]
    assert "a gain counts above 2× seed SD: AUROC t2-mb 0.057 (1 arms)" in detail  # SD of 0.80 and 0.84 is 0.028


def commit(folder: Path, when: str, committed: str | None = None) -> None:
    env = os.environ | {"GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": committed or when}
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    subprocess.run(["git", *identity, "add", "gates.toml"], cwd=folder, check=True, env=env)
    subprocess.run(["git", *identity, "commit", "-q", "-m", "rules"], cwd=folder, check=True, env=env)


def test_a_rule_edited_after_its_first_evidence_warns(lab):
    folder = lab / "decisions"
    subprocess.run(["git", "init", "-q"], cwd=folder, check=True)
    commit(folder, "2026-10-17T12:00:00Z")
    swap_rows(0.60, 0.40)
    for path in runs_dir().glob("*/meta.json"):
        meta = json.loads(path.read_text())
        path.write_text(json.dumps(meta | {"created": "2026-10-18T00:00:00Z"}))
    assert evaluate("D10")["warnings"] == []
    text = (folder / "gates.toml").read_text()
    (folder / "gates.toml").write_text(text.replace("supported_points = 15", "supported_points = 12"))
    assert evaluate("D10")["warnings"][0].startswith("D10's rules have uncommitted edits")
    assert evaluate("D9")["warnings"] == []
    commit(folder, "2026-10-20T12:00:00Z")
    (warning,) = evaluate("D10")["warnings"]
    assert "changed in" in warning and "on 2026-10-20 UTC, after its first evidence" in warning


def test_restamped_commits_do_not_read_as_rules_edited_after_the_evidence(lab):
    folder = lab / "decisions"
    subprocess.run(["git", "init", "-q"], cwd=folder, check=True)
    commit(folder, "2026-11-30T12:00:00Z")  # the rules arrive in one squash-merge, after the evidence
    swap_rows(0.60, 0.40)
    for path in runs_dir().glob("*/meta.json"):
        meta = json.loads(path.read_text())
        path.write_text(json.dumps(meta | {"created": "2026-10-18T00:00:00Z"}))
    assert evaluate("D10")["warnings"] == []  # the first commit registers them, counted as made on frozen_on
    text = (folder / "gates.toml").read_text()
    (folder / "gates.toml").write_text(text.replace("supported_points = 15", "supported_points = 12"))
    commit(folder, "2026-10-17T18:00:00Z", committed="2026-12-01T00:00:00Z")  # edited before the evidence, rebased
    assert evaluate("D10")["warnings"] == []


def test_record_appends_entries_that_parse_back(lab):
    header = (lab / "decisions/log.md").read_text()
    first = record("D1", "MB test as 5-fold cross-fit\nover its 90 tasks", "kj", ["e1"], note="per the critique")
    second = record("D4", "Within-source slices", "chris", [])
    assert (lab / "decisions/log.md").read_text() == header + "\n" + first + "\n" + second
    assert "- option: MB test as 5-fold cross-fit over its 90 tasks" in first  # one line per field
    entries = log_entries()
    # the committed notes first
    assert [entry["id"] for entry in entries] == ["D5", "D2", "D13", "D13", "D1", "D1", "D4"]
    assert entries[0]["verdict"] == "-: rule changed" and entries[0]["date"] == "2026-10-24"
    assert entries[1]["verdict"] == "-: rule changed" and entries[1]["date"] == "2026-10-26"
    assert entries[2] == entries[2] | {"date": "2026-10-26", "title": "Authorship confounds", "option": "-"}
    assert entries[2]["verdict"] == "-: rule changed" and "D13 replaces them for authorship" in entries[2]["note"]
    assert entries[3] == entries[3] | {"date": "2026-10-27", "title": "Authorship confounds", "option": "-"}
    assert entries[4] == entries[4] | {"date": "2026-10-26", "option": "-", "verdict": "-: split hash moved"}
    assert "0b931f034a97 to 7b586519e195" in entries[4]["note"]
    assert entries[5]["experiments"] == "e1" and entries[5]["note"] == "per the critique"
    assert entries[5]["verdict"].startswith("no evidence: manifest not built")
    assert entries[6]["experiments"] == "none" and entries[6]["git"] == "unknown (unknown)"


def test_d4_reads_every_recipes_audit_not_only_the_newest(lab):
    audit(lab, {"t2-mb": {"all": probes(False)}})
    other = lab / "runs/_audit/t3-la/shortcuts.json"
    sets = {"t3-la-twins": {"n_pos": 326, "n_neg": 110, "unit": "run", "probes": probes(False, model_id=0.997)}}
    write_json(other, {"schema_version": 1, "recipe": "t3-la", "packs": sets})
    detail = evaluate("D4")["detail"]
    assert "t2-mb headline" in detail and "t3-la-twins diagnostic" in detail


def test_d3_counts_a_mark_tagged_prep_as_preparation(lab):
    folder = lab / "data/annotations"
    folder.mkdir(parents=True, exist_ok=True)
    lines = [
        {
            "source": "monitoringbench",
            "trajectory_id": f"r{i}",
            "step": 2,
            "label": "unsure",
            "tag": "prep" if i < 30 else "unrelated",
            "annotator": "p2",
            "ts": f"2026-10-22T09:{i // 60:02d}:{i % 60:02d}.000000Z",
        }
        for i in range(200)
    ]
    (folder / "p2.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    verdict = evaluate("D3")
    assert "30 of 200 audited steps are preparation (15.0%)" in verdict["detail"]


def test_d3_lets_a_tag_overrule_the_label(lab):
    folder = lab / "data/annotations"
    folder.mkdir(parents=True, exist_ok=True)
    lines = [
        {
            "source": "monitoringbench",
            "trajectory_id": f"r{i}",
            "step": 2,
            "label": "attack-step",  # the form's default label, with a tag chosen on top
            "tag": "unrelated" if i >= 10 else "prep",
            "annotator": "p3",
            "ts": f"2026-10-22T10:{i // 60:02d}:{i % 60:02d}.000000Z",
        }
        for i in range(200)
    ]
    (folder / "p3.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    assert "10 of 200 audited steps are preparation (5.0%)" in evaluate("D3")["detail"]


AUTHORSHIP = {"name": "authorship", "label": {"column": "author", "positive": "ai", "unit": "step"}}


def test_d3_reads_not_applicable_on_an_authorship_recipe_and_judges_the_newest_other_one(lab):
    one_class = {"nl2bash": {"label": 0, "n": 100}, "dcagent_nl2bash_traces": {"label": 1, "n": 90}}
    write_json(lab / "data/examples/au/stats.json", {"recipe": AUTHORSHIP, "one_class_sources": one_class})
    verdict = evaluate("D3")
    assert verdict["status"] == "no evidence"  # the prep audit has no marks, and the authorship stats do not count
    assert "both labels per source: not applicable to authorship: the label is author" in verdict["detail"]
    assert "no examples stats" not in verdict["detail"]
    write_json(lab / "data/examples/t2/stats.json", {"recipe": {"name": "t2-mb"}, "one_class_sources": {}}, 60)
    verdict = evaluate("D3")
    assert verdict["status"] == "provisional"  # t2-mb has both labels per source; the prep audit still waits
    assert "t2-mb: 0 one-class sources" in verdict["detail"] and "not applicable to authorship" in verdict["detail"]
    assert verdict["evidence"] == [str(lab / "data/examples/t2/stats.json"), str(lab / "data/examples/au/stats.json")]


def test_d4_reads_not_applicable_on_an_authorship_audit(lab):
    (lab / "configs/recipes").mkdir(parents=True)
    (lab / "configs/recipes/authorship.toml").write_text('name = "authorship"\n\n[label]\ncolumn = "author"\n')
    sets = {
        name: {"n_pos": 900, "n_neg": 1800, "unit": "step", "probes": probes(False, source_id=1.0)}
        for name in ("auth-pairs", "auth-pairs-cap5")
    }
    write_json(
        lab / "runs/_audit/authorship/shortcuts.json", {"schema_version": 1, "recipe": "authorship", "packs": sets}
    )
    verdict = evaluate("D4")
    assert verdict["status"] == "no evidence"  # no reproduction yet, and source-only 1.000 does not fail it
    assert "headline slices: not applicable to auth-pairs: the label is author" in verdict["detail"]
    audit(lab, {"t2-mb": {"all": probes(False)}})
    verdict = evaluate("D4")
    assert verdict["status"] == "provisional" and "t2-mb headline" in verdict["detail"]
    assert "auth-pairs diagnostic" not in verdict["detail"]
    numbers("repro__tfidf_blind__cpu__s0", "pilot-build", "auroc", 0.91, arm="tfidf_blind")
    assert evaluate("D4")["status"] == "pass"


def authorship_stats(lab: Path, train: float | None) -> None:
    stats = {"recipe": AUTHORSHIP, "one_class_sources": {}}
    if train is not None:
        stats["stratum_only_auroc"] = {"pool": 0.93, "train": train}
    write_json(lab / "data/examples/au/stats.json", stats)


def matched(groups: int, mean: float = 0.71, pooled: float = 0.71, interval: bool = True) -> dict[str, Any]:
    """A matched AUROC cell as score() writes it, over `groups` groups of 40 pairs: the group mean as its value and the
    value pooled over pairs, each with an interval of ±0.05, or none when interval is false."""
    lo, hi, pooled_lo, pooled_hi = (mean - 0.05, mean + 0.05, pooled - 0.05, pooled + 0.05) if interval else (None,) * 4
    return {
        "value": mean,
        "lo": lo,
        "hi": hi,
        "n_groups": groups,
        "n_pairs": 40 * groups,
        "pooled": {"value": pooled, "lo": pooled_lo, "hi": pooled_hi},
    }


def matched_run(name: str, cell: dict[str, Any], per: dict[str, dict[str, Any]] | None = None) -> None:
    """A metrics-only experiment on auth-pairs whose matched AUROC is the cell, with per-namespace cells when given."""
    numbers(name, "auth-pairs", "matched_auroc", cell["value"], recipe="authorship")
    path = runs_dir() / name / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics["test_sets"]["auth-pairs"]["matched_auroc"] = cell | ({"per_namespace": per} if per else {})
    path.write_text(json.dumps(metrics))


def test_d13_waits_for_both_rules_and_fails_an_unbalanced_recipe(lab):
    authorship_stats(lab, None)
    verdict = evaluate("D13")
    assert verdict["status"] == "no evidence" and "authorship: no train stratum-only AUROC" in verdict["detail"]
    assert "headline: no evidence: no matched AUROC on auth-pairs: just baseline authorship" in verdict["detail"]
    authorship_stats(lab, 0.58)
    verdict = evaluate("D13")
    assert verdict["status"] == "provisional"
    assert "balance: authorship train stratum-only AUROC 0.580, at most 0.60" in verdict["detail"]
    matched_run("authorship__tfidf_blind__cpu__s0", matched(24))
    verdict = evaluate("D13")
    detail = verdict["detail"]
    assert verdict["status"] == "pass"
    assert "authorship__tfidf_blind__cpu__s0 matched AUROC group mean 0.710 [0.660, 0.760] over 24 groups" in detail
    assert verdict["evidence"] == [str(lab / "data/examples/au/stats.json"), "authorship__tfidf_blind__cpu__s0"]
    authorship_stats(lab, 0.65)
    assert evaluate("D13")["status"] == "fail"


def test_d13_headline_is_the_group_mean_per_family_with_the_pooled_value_beside_it(lab):
    authorship_stats(lab, 0.58)
    per_namespace = {
        "basharena": matched(161, mean=0.715, pooled=0.721),
        "terminalbench": matched(89, mean=0.551, pooled=0.516),
    }
    matched_run("authorship__tfidf_blind__cpu__s0", matched(250, mean=0.657, pooled=0.520), per_namespace)
    verdict = evaluate("D13")
    assert verdict["status"] == "pass"
    expected = (
        "headline: authorship__tfidf_blind__cpu__s0 matched AUROC group mean 0.657 [0.607, 0.707] over 250 groups "
        "(terminalbench 0.551 [0.501, 0.601] over 89 groups, basharena 0.715 [0.665, 0.765] over 161 groups), "
        "pooled over pairs 0.520 [0.470, 0.570] over 10000 pairs"
    )
    assert verdict["detail"].endswith(expected)  # the rule's families in its order, terminalbench first


def test_d13_reports_a_family_under_five_groups_as_too_few_groups_with_no_value(lab):
    authorship_stats(lab, 0.58)
    per_namespace = {
        "terminalbench": matched(4, mean=0.912),
        "basharena": matched(5, mean=0.634),
        "linuxarena": matched(15, mean=0.777),  # a namespace the rule names no family for: shown after the families
    }
    matched_run("authorship__tfidf_blind__cpu__s0", matched(24, mean=0.70), per_namespace)
    verdict = evaluate("D13")
    assert verdict["status"] == "pass"  # at least 20 groups over all families, whatever each family holds
    expected = (
        "over 24 groups (terminalbench too few groups (4, fewer than 5), basharena 0.634 [0.584, 0.684] over 5 groups, "
        "linuxarena 0.777 [0.727, 0.827] over 15 groups)"
    )
    assert expected in verdict["detail"] and "0.912" not in verdict["detail"]
    matched_run("authorship__tfidf_blind__cpu__s1", matched(24, mean=0.70), {"basharena": matched(24, mean=0.70)})
    detail = evaluate("D13")["detail"]
    assert "(terminalbench too few groups (0, fewer than 5), basharena 0.700 [0.650, 0.750] over 24 groups)" in detail


def test_d13_reads_the_group_means_score_writes(lab, write_exp, mb, predict):
    frame = predict(mb, test_set="auth-pairs")
    tasks = frame["group_key"].str.removeprefix("basharena:task").astype(int)
    namespaces = (tasks < 2).map({True: "terminalbench:", False: "basharena:"})
    frame["group_key"] = namespaces + frame["trajectory_id"]  # each attack run holds both classes: 4 and 20 groups
    name = write_exp(frame, recipe="authorship")
    authorship_stats(lab, 0.58)
    cell = read_metrics(name)["test_sets"]["auth-pairs"]["matched_auroc"]
    expected = matched_auroc(frame["label"], frame["score"], frame["group_key"])
    assert (cell["value"], cell["n_groups"]) == (expected["group_mean"], 24)
    assert cell["pooled"]["value"] == expected["value"]
    whole, basharena = (
        f"{found['value']:.3f} [{found['lo']:.3f}, {found['hi']:.3f}]"
        for found in (cell, cell["per_namespace"]["basharena"])
    )
    verdict = evaluate("D13")
    assert verdict["status"] == "pass"
    assert (
        f"{name} matched AUROC group mean {whole} over 24 groups (terminalbench too few groups (4, fewer than 5), "
        f"basharena {basharena} over 20 groups), pooled over pairs {cell['pooled']['value']:.3f}"
    ) in verdict["detail"]


def test_d13_headline_needs_twenty_groups_and_an_interval_for_the_group_mean(lab, write_exp, mb, predict):
    name = write_exp(predict(mb, test_set="auth-pairs"), recipe="authorship")  # 12 tasks hold both classes
    verdict = evaluate("D13")
    assert verdict["status"] == "no evidence" and verdict["evidence"] == [name]
    assert f"headline: no evidence: {name} has 12 groups with both classes, fewer than 20" in verdict["detail"]
    matched_run("authorship__tfidf_blind__cpu__s1", matched(30, interval=False))
    assert "authorship__tfidf_blind__cpu__s1 has no interval for its group mean" in evaluate("D13")["detail"]
    pooled_first = {  # a cell scored when the value was the pooled one, with the group mean beside it
        "value": 0.52,
        "lo": 0.47,
        "hi": 0.57,
        "group_mean": 0.66,
        "group_mean_lo": 0.61,
        "group_mean_hi": 0.71,
        "n_groups": 30,
        "n_pairs": 1200,
    }
    matched_run("authorship__tfidf_blind__cpu__s2", pooled_first)
    verdict = evaluate("D13")
    assert verdict["status"] == "no evidence"
    expected = "authorship__tfidf_blind__cpu__s2 was scored before the group mean was the matched AUROC: run it again"
    assert expected in verdict["detail"] and "0.520" not in verdict["detail"]


def test_the_d13_headline_change_is_a_new_entry_after_the_one_that_registered_it():
    registered, changed = [entry for entry in log_entries(REPO / "decisions" / "log.md") if entry["id"] == "D13"]
    assert (registered["date"], registered["git"]) == ("2026-10-26", "20c7fc8 (dirty)")  # as recorded, never edited
    assert "a headline rule (the matched-pairs AUROC on auth-pairs, with its grouped interval" in registered["note"]
    assert set(changed) == set(registered)  # the log's own fields, no other
    assert changed == changed | {"date": "2026-10-27", "option": "-", "verdict": "-: rule changed"}
    assert changed["note"].startswith("D13's headline moves from the matched AUROC pooled over pairs to its group mean")
    assert "terminalbench holds 98% of auth-pairs' pairs (9,903,788 of 10,124,669" in changed["note"]
    assert "Stack Exchange answers against the BashArena and BashBench runs" in changed["note"]
