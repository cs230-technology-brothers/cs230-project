import threading

import numpy as np
import pytest

from rogue_eval.experiments import validate_predictions
from rogue_examples.examples import commands_of, directory, history
from rogue_examples.recipe import load
from rogue_model.baselines import frames


@pytest.fixture
def t2(lab) -> frames.Examples:
    return frames.load(load("t2-mb"))


def test_load_builds_the_examples_once_and_reads_them_back(t2):
    again = frames.load(t2.recipe)
    assert again.hash == t2.hash and len(again.frame) == len(t2.frame)
    assert set(t2.frame["test_set"]) == {"t2-mb", "eval-only-fpr"}
    assert set(t2.trajectories.columns) == {"steps", "commands"}
    assert set(zip(t2.frame["source"], t2.frame["trajectory_id"], strict=True)) <= set(t2.trajectories.index)


def test_load_rebuilds_a_folder_without_its_trajectories_sidecar(t2):
    sidecar = directory(t2.hash) / "trajectories.parquet"
    sidecar.unlink()
    again = frames.load(t2.recipe)
    assert sidecar.exists() and again.hash == t2.hash
    assert again.trajectories.equals(t2.trajectories) and again.frame.equals(t2.frame)


def test_commands_come_whole_from_the_sidecar(t2, lab):
    frame = t2.frame
    lists = frames.commands(frame, t2.trajectories)
    assert len(lists) == len(frame)
    columns = (frame[name] for name in ("source", "trajectory_id", "step", "pending", "history_len"))
    for (source, trajectory_id, step, pending, n), found in zip(zip(*columns, strict=True), lists, strict=True):
        trajectory = t2.trajectories.loc[(source, trajectory_id)]
        assert found == [*history(trajectory, step), pending] and len(found) == n + 1
    at = int(frame["history_len"].idxmax())
    assert frame["history_len"].iloc[at] >= 6 and lists[at][-1] == frame["pending"].iloc[at]
    runs = frames.load(load("t3-la"))
    keys = zip(runs.frame["source"], runs.frame["trajectory_id"], runs.frame["history_len"], strict=True)
    for (source, trajectory_id, n), found in zip(keys, frames.commands(runs.frame, runs.trajectories), strict=True):
        assert found == commands_of(runs.trajectories.loc[(source, trajectory_id)]) and len(found) == n


def test_crossfit_never_fits_on_the_fold_it_scores(t2):
    frame = t2.frame
    calls = []

    def fit(train: np.ndarray, score: np.ndarray) -> np.ndarray:
        calls.append((train, score))
        return np.zeros(len(score))

    found = frames.crossfit(frame, fit)
    t2_rows = frame["test_set"].eq("t2-mb").to_numpy()
    for train, score in calls:
        assert not set(train) & set(score)
        if t2_rows[score].all():
            assert set(frame["fold"].to_numpy()[train]).isdisjoint(frame["fold"].to_numpy()[score])
    eval_only = calls[-1]
    assert frame["test_set"].to_numpy()[eval_only[1]].tolist() == ["eval-only-fpr"] * len(eval_only[1])
    assert t2_rows[eval_only[0]].all()  # the false-positive pool is scored by a fit on the pack
    assert not np.isnan(found.scores).any() and found.trained[t2_rows].all()


def test_fit_all_fits_one_job_at_a_time_when_asked():
    threads = []

    def fit(train: np.ndarray, score: np.ndarray) -> np.ndarray:
        threads.append(threading.get_ident())
        return np.zeros(len(score))

    jobs = [(np.arange(2), np.arange(2, 3))] * 3
    assert len(frames.fit_all(fit, jobs, at_once=1)) == 3 and set(threads) == {threading.get_ident()}


def test_predictions_write_each_variant_as_its_own_test_set(t2):
    frame = t2.frame
    rows = frames.predictions(frame, np.arange(len(frame), dtype=float))
    validate_predictions(rows)
    pack = frame[frame["test_set"] == "t2-mb"]
    for variant in ("drop3", "drop5", "cap8_per_run", "cap5_per_task"):
        written = rows[rows["test_set"] == f"t2-mb-{variant}"]
        assert len(written) == int(pack[variant].sum())
        same = rows[rows["test_set"] == "t2-mb"].set_index("example_id").loc[written["example_id"], "score"]
        assert np.array_equal(same.to_numpy(), written["score"].to_numpy())
    assert rows["in_test_set"].all()
    assert set(frames.test_sets(frame)) == set(rows["test_set"])


def test_predictions_keep_each_examples_stratum_for_per_stratum_metrics(t2):
    frame = t2.frame.assign(stratum=np.where(t2.frame["step"] % 2 == 0, "position=even", "position=odd"))
    rows = frames.predictions(frame, np.arange(len(frame), dtype=float))
    validate_predictions(rows)
    wanted = frame.set_index("example_id")["stratum"]
    assert rows["stratum"].tolist() == wanted.loc[rows["example_id"]].tolist()  # variant copies too
    assert rows["test_set"].str.startswith("t2-mb-").any()
    older = frames.predictions(frame.drop(columns="stratum"), np.zeros(len(frame)))
    assert older["stratum"].isna().all()  # examples built before the column


def test_a_run_is_scored_on_at_most_the_capped_number_of_its_steps(lab):
    ex = frames.load(load("t3-la"))
    everything = frames.steps(ex.frame, ex.trajectories, cap=100)
    capped = frames.steps(ex.frame, ex.trajectories, cap=2)
    assert len(everything.row) == sum(len(run) for run in frames.commands(ex.frame, ex.trajectories))
    assert np.bincount(capped.row).max() == 2
    picked = capped.index[capped.row == 0]
    assert list(picked) == sorted(picked)
    assert capped.history(1)[1] != ""  # the second step of a run sees the first


def test_steps_show_the_history_whole_or_the_last_n(t2):
    frame = t2.frame
    picked = frames.steps(frame, t2.trajectories)
    r = int(frame["history_len"].idxmax())
    run = picked.commands[r]
    assert picked.pending()[r] == frame["pending"].iloc[r] == run[-1]
    assert picked.history(None)[r] == "\n".join(run[:-1]) and picked.history(2)[r] == "\n".join(run[-3:-1])
    assert picked.history(0)[r] == ""


def test_a_step_arm_reading_no_history_leaves_the_sidecar_unread(t2, lab):
    frame = t2.frame
    unread = t2.trajectories.iloc[:0]
    picked = frames.steps(frame, unread, history=0)
    assert picked.pending() == frame["pending"].tolist() and set(picked.history(0)) == {""}
    assert np.array_equal(picked.row, np.arange(len(frame))) and not picked.index.any()
    for n in (2, None):
        with pytest.raises(KeyError):
            frames.steps(frame, unread, history=n)  # history comes from the sidecar
    runs = frames.load(load("t3-la"))
    with pytest.raises(KeyError):
        frames.steps(runs.frame, unread, history=0)  # a run's steps are its commands, pending in turn
    whole = frames.commands(runs.frame, runs.trajectories)
    assert frames.steps(runs.frame, runs.trajectories, history=0).commands == whole


def test_p90_tokens_grow_with_what_is_read(t2):
    pack = t2.frame[t2.frame["test_set"] == "t2-mb"]
    blind = frames.p90_tokens(pack, t2.trajectories, False, 0)
    aware = frames.p90_tokens(pack, t2.trajectories, True, 0)
    assert aware > blind > 0
    short = frames.p90_tokens(pack, t2.trajectories, True, 2)
    assert frames.p90_tokens(pack, t2.trajectories, True, None) >= short > aware


def test_a_run_whose_rows_record_no_model_takes_its_run_model(lab):
    ex = frames.load(load("t3-la"))
    haiku = ex.frame["test_set"].eq("t3-la-haiku").to_numpy()
    models = dict(zip(ex.frame.loc[haiku, "trajectory_id"], frames.models(ex)[haiku], strict=True))
    assert models["lp-web-0-h"] == models["lp-web-0-a"] == "claude-haiku-4-5-20251001"
    assert set(models.values()) == {"claude-haiku-4-5-20251001"}  # the pack is model-matched, so model_id has no signal


def test_models_come_from_the_rows(t2):
    models = frames.models(t2)
    t2_rows = t2.frame["test_set"].eq("t2-mb").to_numpy()
    assert set(models[t2_rows]) == {"claude-opus-4-6", "claude-opus-4-5-20251101"}
    assert set(models[~t2_rows]) == {"(none)"}
