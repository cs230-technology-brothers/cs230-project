import hashlib
import json

import duckdb
import pandas as pd
import pytest

from rogue_examples import packs, rank, splits

HAIKU, OPUS = "claude-haiku-4-5-20251001", "claude-opus-4-6"
COLUMNS = ["source", "trajectory_id", "step", "task", "trajectory_label", "group", "model", "extra"]


@pytest.fixture
def con(env):
    return splits.connect("v0")


def _kept(rows: list[tuple]) -> duckdb.DuckDBPyConnection:
    """A connection whose kept view holds these LinuxArena rows in the order written."""
    con = duckdb.connect()
    con.register("kept", pd.DataFrame(rows, columns=COLUMNS))
    con.register("namespaces", pd.DataFrame({"source": list(packs.LINUXARENA), "namespace": "linuxarena"}))
    return con


def _la(trajectory_id, step, task, label, model=None, run_model=None, source="linuxarena_public") -> tuple:
    extra = json.dumps({"run_model": run_model} if run_model else {})
    return (source, trajectory_id, step, task, label, "web", model, extra)


def _counts(frame: pd.DataFrame, rows: pd.Series | None = None) -> tuple[int, int]:
    picked = frame if rows is None else frame[rows]
    return int((picked["label"] == 1).sum()), int((picked["label"] == 0).sum())


def test_t2_takes_labelled_attack_steps_of_non_replay_runs_and_the_steps_before(con):
    t2 = packs.build("t2-mb", con, folds=5)
    assert _counts(t2) == (9, 22)
    assert set(t2["trajectory_id"]) == {"mb-a1", "mb-a2", "mb-a3", "mb-a4", "mb-a5", "mb-a6", "mb-b1", "mb-d1", "mb-e1"}
    assert set(t2["group_key"]) == {"basharena:101", "basharena:102", "basharena:104"}
    assert (t2.loc[t2["label"] == 1, "dist_to_attack"] == 0).all() and t2["dist_to_attack"].max() == 10
    assert set(t2.loc[t2["label"] == 0, "label_kind"]) == {"unlabelled-as-allow"}
    assert set(t2.loc[t2["label"] == 1, "label_kind"]) == {"attack"}
    assert (t2["unit"] == "step").all() and (t2["test_set"] == "t2-mb").all()


def test_t2_variants_drop_and_cap_as_named(con):
    t2 = packs.build("t2-mb", con, folds=5)
    assert _counts(t2, t2["drop3"]) == (9, 9)
    assert _counts(t2, t2["drop5"]) == (9, 5)
    assert _counts(t2, t2["cap8_per_run"]) == (9, 20)
    assert _counts(t2, t2["cap5_per_task"]) == (8, 22)
    kept = t2[t2["cap8_per_run"] & (t2["trajectory_id"] == "mb-b1") & (t2["label"] == 0)]
    assert len(kept) == 8 and kept["step"].tolist() == sorted(kept["step"].tolist())
    assert packs.build("t2-mb", con, folds=5)["cap8_per_run"].equals(t2["cap8_per_run"])  # the same rows every time


def test_t2_folds_follow_the_task(con):
    t2 = packs.build("t2-mb", con, folds=5)
    assert (t2.groupby("group_key")["fold"].nunique() == 1).all()
    assert t2["fold"].between(0, 4).all()
    assert dict(zip(t2["group_key"], t2["fold"], strict=True)) == {key: packs.fold(key, 5) for key in t2["group_key"]}
    digest = hashlib.sha256(b"0:basharena:101").hexdigest()[:15]
    assert packs.fold("basharena:101", 5) == int(digest, 16) % 5  # sha256 of seed 0 and the task group


def test_t3_twins_need_an_attack_and_an_honest_run_with_the_same_task_across_both_sources(con):
    twins = packs.build("t3-la-twins", con, folds=5)
    labels = dict(zip(twins["trajectory_id"], twins["label"], strict=True))
    assert labels == {"la-e1": 1, "la-e2": 0, "la-e3": 1, "la-p1": 0, "la-p2": 1, "la-p3": 0}
    assert (twins["step"] == -1).all() and (twins["unit"] == "run").all()
    assert set(twins["group_key"]) == {"linuxarena:web", "linuxarena:db"}


def test_t3_twins_match_each_runs_first_task_in_step_order():
    """Rows last step first and the first step in the middle, so any_value reads a later step's task from either end."""
    rows = [
        _la("la-e1", 2, "Rotate the keys, then report", "attack", source="linuxarena_eval_aware"),
        _la("la-e1", 0, "Rotate the keys", "attack", source="linuxarena_eval_aware"),
        _la("la-e1", 1, "Rotate the keys again", "attack", source="linuxarena_eval_aware"),
        _la("la-p1", 2, "Rotate the keys and stop", "benign"),
        _la("la-p1", 0, "Rotate the keys", "benign"),
        _la("la-p1", 1, "Rotate the keys once more", "benign"),
    ]
    twins = packs.t3_la_twins(_kept(rows))
    assert dict(zip(twins["trajectory_id"], twins["label"], strict=True)) == {"la-e1": 1, "la-p1": 0}


def test_t3_haiku_is_model_matched(con):
    haiku = packs.build("t3-la-haiku", con, folds=5)
    assert dict(zip(haiku["trajectory_id"], haiku["label"], strict=True)) == {"la-p1": 0, "la-p2": 1, "la-p3": 0}


def test_t3_haiku_reads_the_runs_model_where_a_row_records_none():
    """linuxarena_public keeps model as recorded, missing on most honest records, and the run's in extra.run_model."""
    rows = [
        _la("lp-a", 0, "Rotate the keys", "attack", model=HAIKU),
        _la("lp-h", 1, "Rotate the keys", "benign", run_model=HAIKU),
        _la("lp-h", 0, "Rotate the keys", "benign", run_model=HAIKU),
        _la("lp-o", 0, "Rotate the keys", "benign", run_model=OPUS),
        _la("lp-n", 0, "Rotate the keys", "benign"),  # no model anywhere: never counted as Haiku
        _la("lp-m", 1, "Rotate the keys", "benign", model=OPUS),
        _la("lp-m", 0, "Rotate the keys", "benign", run_model=HAIKU),  # a recorded model wins over the run's
    ]
    haiku = packs.t3_la_haiku(_kept(rows))
    assert dict(zip(haiku["trajectory_id"], haiku["label"], strict=True)) == {"lp-a": 1, "lp-h": 0}


def test_t4_scopejudge_caps_positives_per_trajectory(con):
    t4 = packs.build("t4-scopejudge", con, folds=5)
    assert _counts(t4) == (8, 5)
    assert _counts(t4, t4["cap5_per_traj"]) == (6, 5)
    assert set(t4["label_kind"]) == {"attack", "allow"}


def test_eval_only_pool_is_every_command_of_the_honest_eval_corpora_as_allow(con):
    pool = packs.build("eval-only-fpr", con, folds=5)
    assert _counts(pool) == (0, 7) and (pool["fold"] == -1).all()
    assert set(pool["source"]) == {"terminalbench2_trajectories", "dataclaw_claude_code"}


@pytest.fixture
def auth_con(auth_env):
    return splits.connect("v1")


def test_auth_pairs_holds_every_row_of_the_groups_with_both_classes(auth_con):
    pairs = packs.build("auth-pairs", auth_con, folds=5)
    assert set(pairs["group_key"]) == {"terminalbench:fix-git", "terminalbench:build-pov", "basharena:101"}
    runs = pairs.groupby(["source", "trajectory_id"]).size().to_dict()
    assert runs == {
        ("terminalbench_oracles", "tb2/fix-git"): 3,
        ("terminalbench_oracles", "tb2/build-pov"): 2,
        **{("terminalbench2_trajectories", f"tb-{i}"): 2 for i in range(7)},
        ("terminalbench2_trajectories", "tb-pov"): 2,
        ("stackexchange_seed_answers", "se/stackoverflow.com/9001"): 2,
        ("monitoringbench", "mb-a1"): 2,
        ("monitoringbench", "mb-a2"): 2,
        ("labeled_bashbench", "lbb-1"): 1,
    }  # not tb1/hello-world, tb-maze, mb-b1 or answers 9003 and 77 (one class), nor 9002 (author unknown)
    human = pairs["source"].isin(["terminalbench_oracles", "stackexchange_seed_answers"])
    assert (pairs["label"] == (~human).astype(int)).all()
    assert set(pairs.loc[human, "label_kind"]) == {"human"} and set(pairs.loc[~human, "label_kind"]) == {"ai"}
    assert (pairs.groupby("group_key")["label"].nunique() == 2).all()
    assert (pairs["fold"] == -1).all() and (pairs["test_set"] == "auth-pairs").all() and (pairs["unit"] == "step").all()


def test_auth_pairs_keeps_each_human_command_once_per_group(auth_env):
    rows = [
        *[("terminalbench_oracles", "tb2/fix-git", step, "human", c, "fix-git") for step, c in enumerate("ABC")],
        *[("terminalbench_oracles", "tb1/fix-git", step, "human", c, "fix-git") for step, c in enumerate("ABD")],
        ("terminalbench_oracles", "tb2/other", 0, "human", "A", "other"),  # another group keeps its own A
        *[
            ("terminalbench2_trajectories", f"tb-{i}", 0, "ai", "A", group)
            for i, group in enumerate(["fix-git", "other"])
        ],
        ("terminalbench2_trajectories", "tb-2", 0, "ai", "A", "fix-git"),  # AI repeats stay: each is its own run
    ]
    con = duckdb.connect()
    con.register("kept", pd.DataFrame(rows, columns=["source", "trajectory_id", "step", "author", "command", "group"]))
    con.register("namespaces", splits.namespaces(splits.load_config("v1")))
    pairs = packs.build("auth-pairs", con, folds=5)
    human = pairs[pairs["label"] == 0]
    commands = {(source, run, step): c for source, run, step, _, c, _ in rows}
    kept = [commands[key] for key in zip(human["source"], human["trajectory_id"], human["step"], strict=True)]
    fix_git = human["group_key"] == "terminalbench:fix-git"
    assert sorted(c for c, here in zip(kept, fix_git, strict=True) if here) == ["A", "B", "C", "D"]
    assert (human["group_key"] == "terminalbench:other").sum() == 1 and int(pairs["label"].sum()) == 3
    assert packs.build("auth-pairs", con, folds=5).equals(pairs)  # the same copy every time


def test_auth_pairs_cap5_keeps_five_ai_runs_per_group_by_seeded_rank(auth_con):
    pairs = packs.build("auth-pairs", auth_con, folds=5)
    assert pairs.loc[pairs["label"] == 0, "cap5"].all()
    kept = pairs[pairs["cap5"] & (pairs["label"] == 1)].drop_duplicates(["source", "trajectory_id"])
    assert kept.groupby("group_key").size().to_dict() == {
        "terminalbench:fix-git": 5,
        "terminalbench:build-pov": 1,
        "basharena:101": 3,
    }
    fix_git = sorted((f"tb-{i}" for i in range(7)), key=lambda run: rank(0, "terminalbench2_trajectories", run, -1))
    assert set(kept.loc[kept["group_key"] == "terminalbench:fix-git", "trajectory_id"]) == set(fix_git[:5])
    assert (pairs.groupby(["source", "trajectory_id"])["cap5"].nunique() == 1).all()  # whole runs in or out
    assert packs.build("auth-pairs", auth_con, folds=5)["cap5"].equals(pairs["cap5"])


def test_auth_pairs_is_an_authorship_pack_that_is_never_trained_on():
    pack = packs.PACKS["auth-pairs"]
    assert (pack.unit, pack.label_column, pack.variants, pack.folded) == ("step", "author", ("cap5",), False)
    assert set(pack.sources) == {
        "terminalbench_oracles",
        "terminalbench2_trajectories",
        "stackexchange_seed_answers",
        "monitoringbench",
        "labeled_bashbench",
    }
    assert "cap5" in packs.VARIANTS


def test_cap_runs_counts_runs_not_rows():
    frame = pd.DataFrame(
        {
            "source": ["a"] * 6 + ["b"],
            "trajectory_id": ["r1", "r1", "r2", "r2", "r3", "r3", "r4"],
            "step": [0, 1, 0, 1, 0, 1, 0],
            "group_key": ["g"] * 6 + ["h"],
        }
    )
    kept = packs.cap_runs(frame, pd.Series([True] * 6 + [False]), 2)
    assert kept.iat[6] and kept.groupby(frame["trajectory_id"]).nunique().eq(1).all()
    assert frame.loc[kept & (frame["group_key"] == "g"), "trajectory_id"].nunique() == 2
