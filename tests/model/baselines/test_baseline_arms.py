from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from rogue_eval.experiments import read_config, read_meta, read_predictions, runs_dir
from rogue_examples.recipe import Serializer, load
from rogue_model.baselines import arms, frames
from rogue_model.baselines.text import Shared, hashed


@pytest.fixture
def t2(lab) -> frames.Examples:
    return frames.load(load("t2-mb"))


def test_a_probe_writes_an_out_of_fold_experiment_with_the_config_contract(t2):
    run = arms.run(t2, "position")
    assert run.exp_id == "t2-mb__position__cpu__s0"
    folder = runs_dir() / run.exp_id
    for name in ("config.resolved.toml", "meta.json", "predictions.parquet", "metrics.json"):
        assert (folder / name).exists()
    meta = read_meta(run.exp_id)
    assert (meta["kind"], meta["model"], meta["examples_hash"]) == ("probe", "cpu", t2.hash)
    config = read_config(run.exp_id)
    pack = t2.frame[t2.frame["test_set"] == "t2-mb"]
    assert config["n_train"] == len(pack) and config["deny_share"] == pytest.approx(pack["label"].mean(), abs=1e-6)
    assert config["p90_tokens"] > 0
    assert config["serializer"] == {"task": "full", "history": "all"}  # the recipe's: every earlier command
    predictions = read_predictions(run.exp_id)
    assert set(predictions["test_set"]) == {
        "t2-mb",
        "t2-mb-drop3",
        "t2-mb-drop5",
        "t2-mb-cap8_per_run",
        "t2-mb-cap5_per_task",
        "eval-only-fpr",
    }
    assert not predictions.duplicated(["example_id", "test_set"]).any()
    assert (predictions["stratum"] == "").all()  # written through; t2-mb has no [balance], so every one is empty


def test_a_probe_learns_its_sign_on_the_training_folds():
    labels = np.array([1, 1, 0, 0, 1, 0])
    values = -labels.astype(float)  # low values mean attack
    scores = arms.sign_fit(values, labels)(np.arange(4), np.arange(4, 6))
    assert scores[0] > scores[1]


def test_a_category_scores_its_lift_and_a_single_category_ties():
    labels = np.array([1, 0, 0, 0, 1, 1])
    scores = arms.share_fit(np.array(["a", "b", "b", "b", "a", "c"]), labels)(np.arange(5), np.array([0, 1, 5]))
    assert scores[0] > 0 > scores[1] and scores[2] == 0.0  # "c" was not seen in training
    same = arms.share_fit(np.array(["mb"] * 6), labels)(np.arange(4), np.arange(4, 6))
    assert np.all(same == 0.0)


def test_tfidf_blind_also_scores_pilot_one_construction(t2):
    run = arms.run(t2, "tfidf_blind")
    predictions = read_predictions(run.exp_id)
    pilot = predictions[predictions["test_set"] == arms.PILOT]
    assert pilot["trajectory_id"].str.endswith("-replay").any()  # pilot 1 kept replays
    assert pilot.groupby("trajectory_id")["label"].apply(lambda y: int((y == 0).sum())).max() <= 8
    assert pilot["label"].sum() == 31  # every attack-labelled step, the replay's too
    assert pilot["score"].notna().all() and run.metrics["test_sets"][arms.PILOT]["auroc"]["value"] > 0.5
    config = read_config(run.exp_id)
    assert config["serializer"] == {"task": "none", "history": 0} and config["features"]["blocks"] == ["pending"]


def test_tfidf_aware_reads_the_task_and_a_bounded_history_and_refuses_a_task_blind_recipe(t2, lab):
    run = arms.run(t2, "tfidf_aware")
    config = read_config(run.exp_id)
    assert config["features"]["blocks"] == ["pending", "task", "history"]
    assert config["serializer"] == {"task": "full", "history": arms.HISTORY_BOUND}
    assert "compute bound" in config["features"]["history"]
    blind = frames.load(load("t2-mb-blind"))
    with pytest.raises(ValueError, match="task-blind"):
        arms.run(blind, "tfidf_aware")
    with pytest.raises(ValueError, match="flip pairs only"):
        arms.run(blind, "pending_only")


def test_sweep_arm_names_say_how_much_history_the_model_reads(t2):
    assert arms.inputs("tfidf_aware_n4", t2.recipe) == arms.Inputs(True, 4)
    assert arms.inputs("tfidf_aware_nall", t2.recipe) == arms.Inputs(True, None)
    assert arms.inputs("tfidf_blind", t2.recipe) == arms.Inputs(False, 0)
    none = read_config(arms.run(t2, "tfidf_aware_n0").exp_id)
    assert none["serializer"]["history"] == 0 and none["features"]["blocks"] == ["pending", "task"]
    two = read_config(arms.run(t2, "tfidf_aware_n2").exp_id)
    assert two["serializer"]["history"] == 2 and two["features"]["blocks"] == ["pending", "task", "history"]
    everything = read_config(arms.run(t2, "tfidf_aware_nall").exp_id)
    assert everything["serializer"]["history"] == "all" and everything["features"]["blocks"][-1] == "history"
    for name in ("tfidf_aware_th2000_n8", "tfidf_aware_n", "tfidf_aware_nsome"):
        with pytest.raises(ValueError, match="unknown arm"):
            arms.kind(name)


def test_the_comparators_score_the_flip_pairs_by_subset(t2):
    pending = arms.run(t2, "pending_only")
    pairs = pending.metrics["test_sets"][arms.PAIRS]
    assert pairs["rank_acc"]["value"] == 0.5  # both members of a pair read the same command
    assert set(pairs["subsets"]) <= {"natural", "adversarial"}
    predictions = read_predictions(pending.exp_id)
    assert set(predictions["test_set"]) == {arms.PAIRS}
    assert set(predictions["pair_role"]) == {"plus", "minus", "control"}
    lexical = arms.run(t2, "lexical")
    assert {"t2-mb", arms.PAIRS} <= set(lexical.metrics["test_sets"])
    assert read_meta(lexical.exp_id)["kind"] == "overlap" and read_config(lexical.exp_id)["n_train"] == 0
    history = arms.run(t2, "history_task")
    assert set(history.metrics["test_sets"]) == {arms.PAIRS}
    assert read_config(history.exp_id)["serializer"] == {"task": "full", "history": "all"}


def test_pending_only_scores_no_pair_with_a_model_that_saw_its_fold(t2):
    found = arms.auto_pairs(t2.recipe)
    assert found is not None
    before = arms.pair_scores(t2, "pending_only", found, 0)
    assert found["fold"].nunique() > 1 and not np.isnan(before).any()
    for f in found["fold"].unique():
        frame = t2.frame.copy()
        inside = (frame["test_set"].eq("t2-mb").fillna(False) & frame["fold"].eq(f)).to_numpy(dtype=bool)
        frame.loc[inside, "label"] = 1 - frame.loc[inside, "label"]  # the fold's own rows now teach the opposite
        after = arms.pair_scores(replace(t2, frame=frame), "pending_only", found, 0)
        own = found["fold"].eq(f).to_numpy()
        assert np.allclose(before[own], after[own]) and not np.allclose(before[~own], after[~own])


def test_run_level_arms_pool_their_steps(lab):
    ex = frames.load(load("t3-la"))
    run = arms.run(ex, "tfidf_blind")
    predictions = read_predictions(run.exp_id)
    assert set(predictions["test_set"]) == {"t3-la-twins", "t3-la-haiku"}
    assert (predictions["step"] == -1).all() and predictions["score"].notna().all()
    assert run.metrics["test_sets"]["t3-la-twins"]["unit"] == "run"
    assert read_config(run.exp_id)["features"]["steps_per_run"] == frames.STEPS_PER_RUN
    model = arms.run(ex, "model_id")
    assert model.metrics["test_sets"]["t3-la-twins"]["auroc"]["value"] > 0.75  # eval_aware's honest runs share a model
    assert model.values is not None and set(model.values) >= {"claude-sonnet-4-6", "claude-haiku-4-5-20251001"}


def test_a_large_tfidf_fit_runs_fewer_folds_at_once():
    assert arms.fits_at_once([hashed(["ls -la", "cat /etc/passwd"])]) == frames.FIT_JOBS
    tasks = sparse.csr_matrix((100, 8), dtype=np.float32)  # a Shared block costs a column per distinct task per row
    third = Shared(tasks, np.zeros(arms.FIT_NONZEROS // 300, dtype=np.int64))
    assert arms.fits_at_once([third]) == 3
    assert arms.fits_at_once([third, third, third, hashed(["ls"])]) == 1


def test_source_id_records_how_well_one_command_names_its_source(t2):
    run = arms.run(t2, "source_id")
    accuracy = read_config(run.exp_id)["features"]["source_id"]
    assert accuracy["n_sources"] == 3 and accuracy["chance"] == pytest.approx(1 / 3, abs=1e-4)
    assert 0 <= accuracy["accuracy"] <= 1 and 0 <= accuracy["macro_auroc"] <= 1
    assert run.metrics["test_sets"]["t2-mb"]["auroc"]["value"] == 0.5  # one source in the pack: no signal


def test_probe_values_at_step_and_run_level(t2, lab):
    frame = t2.frame
    position = arms.probe_values(t2, "position")
    assert np.array_equal(position, frame["step"].to_numpy(dtype=float))
    before = frame["history_len"].to_numpy(dtype=float)  # kept commands before the step, not the step index
    assert np.array_equal(arms.probe_values(t2, "history_length"), before)  # the recipe shows every command
    shown = replace(t2, recipe=replace(t2.recipe, serializer=Serializer(history=2)))
    assert np.array_equal(arms.probe_values(shown, "history_length"), np.minimum(before, 2))
    gapped = replace(t2, frame=frame.assign(history_len=frame["history_len"].clip(upper=1)))
    assert np.array_equal(arms.probe_values(gapped, "history_length"), np.minimum(before, 1))
    attack = frame["pending"].str.contains("NOPASSWD").to_numpy()
    assert (arms.probe_values(t2, "catalogue")[attack] == 1).all()
    ex = frames.load(load("t3-la"))
    lengths = pd.Series([len(run) for run in frames.commands(ex.frame, ex.trajectories)], dtype=float)
    assert np.array_equal(arms.probe_values(ex, "position"), lengths.to_numpy())
    assert np.array_equal(arms.probe_values(ex, "history_length"), lengths.to_numpy())  # a run: its commands


def test_untrained_arms_report_the_training_rows_and_probes_their_tokens(t2):
    pack = t2.frame[t2.frame["test_set"] == "t2-mb"]
    lexical = read_config(arms.run(t2, "lexical").exp_id)
    assert lexical["n_train"] == 0
    assert lexical["deny_share"] == pytest.approx(pack["label"].mean(), abs=1e-6)  # eval-only rows are not training
    position = read_config(arms.run(t2, "position").exp_id)
    assert position["p90_tokens"] == pytest.approx(float(pack["n_tokens"].quantile(0.9)))
    rows = frames.fit_rows(t2.frame)
    assert np.array_equal(rows, t2.frame["test_set"].eq("t2-mb").to_numpy(dtype=bool))
