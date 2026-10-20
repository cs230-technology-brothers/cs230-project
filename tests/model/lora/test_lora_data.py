"""What each fold trains on and scores, the texts and arm configs: no torch needed."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import rogue_examples
from rogue_examples import examples
from rogue_examples import recipe as recipes
from rogue_examples.packs import fold
from rogue_examples.recipe import Serializer
from rogue_examples.serialize import NOTASK
from rogue_model.lora import arms, data

PLAN: list[int | str] = [0, 1, 2]
N = 3


def row(example_id: str, test_set: str | None, split: str, fold: int, label: int = 0, **extra) -> dict:
    return {
        "example_id": example_id,
        "source": example_id.split("/")[0],
        "trajectory_id": example_id.split("/")[1],
        "step": 0,
        "unit": "step",
        "label": label,
        "group_key": f"g:{example_id}",
        "stratum": "",
        "split": split,
        "fold": fold,
        "test_set": test_set,
        "task": "Fix the build",
        "history": None,
        "pending": "make",
        "pair_id": None,
        "pair_role": None,
        "subset": None,
    } | extra


EXAMPLES_HASH = "0123abcd" * 5


def sidecar(runs: dict[str, list[str]]) -> pd.DataFrame:
    """trajectories.parquet as data.trajectories() reads it: "<source>/<trajectory_id>" -> its commands at steps 0, 1,
    ..., stamped with the examples hash."""
    rows = [
        {"source": key.split("/")[0], "trajectory_id": key.split("/")[1], "steps": list(range(len(c))), "commands": c}
        for key, c in runs.items()
    ]
    frame = pd.DataFrame(rows).set_index(["source", "trajectory_id"])
    frame.attrs["examples_hash"] = EXAMPLES_HASH
    return frame


def frame() -> pd.DataFrame:
    rows = [
        row(f"mb/r{k}{side}/0", "t2-mb", side, k, label=int(side == "test"))
        for k in range(3)
        for side in ("train", "dev", "test")
    ]
    rows += [row(f"tb/e{i}/0", "eval-only-fpr", "test", -1) for i in range(30)]
    rows += [
        row(
            f"authorize/mb/p{k}/0/{role}",
            "auto-pairs",
            "train",
            k,
            int(role == "minus"),
            pair_id=f"p{k}",
            pair_role=role,
        )
        for k in range(3)
        for role in ("plus", "minus", "control")
    ]
    rows += [row("pool/a/0", None, "train", 1, 1), row("pool/b/0", "dev", "dev", 2), row("pool/c/0", "test", "test", 0)]
    table = pd.DataFrame(rows)
    table["test_set"] = table["test_set"].astype("string")
    return table.assign(role=data.roles(table))


def arm(**changes) -> arms.Arm:
    base = arms.load("lora-aware")
    score = replace(base.score, sample_max=changes.pop("sample_max", 0))
    train = replace(base.train, dev_max=0, n_train=changes.pop("n_train", 0))
    return replace(base, score=score, train=train, **changes)


@pytest.fixture(autouse=True)
def configs(monkeypatch):
    monkeypatch.setattr(rogue_examples, "CONFIG_DIR", Path(__file__).resolve().parents[3] / "configs")


def ids(rows: pd.DataFrame) -> set[str]:
    return set(rows["example_id"])


def test_roles_follow_the_test_set():
    roles = frame().set_index("example_id")["role"]
    assert roles["mb/r0train/0"] == "pack" and roles["authorize/mb/p0/0/plus"] == "pack"
    assert roles["tb/e0/0"] == "unfolded" and roles["pool/a/0"] == "train"
    assert roles["pool/b/0"] == "dev" and roles["pool/c/0"] == "test"


def test_a_fold_trains_on_the_other_folds_and_scores_its_own():
    parts = data.select(frame(), 1, arm(), N)
    assert ids(parts["train"]) == {"mb/r0train/0", "mb/r0test/0", "mb/r2train/0", "mb/r2test/0", "pool/a/0"}
    assert ids(parts["dev"]) == {"mb/r0dev/0", "mb/r2dev/0", "pool/b/0"}
    scored = parts["score"]
    assert {"mb/r1train/0", "mb/r1dev/0", "mb/r1test/0"} <= ids(scored)
    assert not ids(scored) & ids(parts["train"])
    assert set(scored.loc[scored["role"] == "pack", "fold"]) == {1}


def test_rows_no_fold_covers_are_scored_once_across_the_folds():
    table = frame()
    scored = [data.select(table, k, arm(), N)["score"] for k in PLAN]
    loose = pd.concat([part[part["role"].isin(["unfolded", "dev", "test"])] for part in scored])
    assert sorted(loose["example_id"]) == sorted(
        table.loc[table["role"].isin(["unfolded", "dev", "test"]), "example_id"]
    )
    for k, part in zip(PLAN, scored, strict=True):
        evals = part[part["role"] == "unfolded"]
        assert all(fold(key, N) == k for key in evals["group_key"])


def test_sample_max_caps_each_set_no_fold_covers_by_a_stable_hash():
    table = frame()
    first = pd.concat([data.select(table, k, arm(sample_max=10), N)["score"] for k in PLAN])
    again = pd.concat([data.select(table, k, arm(sample_max=10), N)["score"] for k in PLAN])
    assert (first["test_set"] == "eval-only-fpr").sum() == 10 and ids(first) == ids(again)
    assert (first["test_set"] == "t2-mb").sum() == 9  # cross-fitted packs are never sampled


def test_n_train_samples_the_same_examples_for_every_seed():
    table = frame()
    picked = data.select(table, 0, arm(n_train=3), N)["train"]
    assert len(picked) == 3 and ids(picked) == ids(data.select(table, 0, arm(n_train=3), N)["train"])


def test_flip_pairs_are_trained_on_only_by_the_task_swap_arm():
    table = frame()
    aware = data.select(table, 0, arm(pairs="score"), N)
    swap = data.select(table, 0, arm(pairs="train"), N)
    pair_ids = {f"authorize/mb/p{k}/0/{role}" for k in (1, 2) for role in ("plus", "minus", "control")}
    assert not ids(aware["train"]) & pair_ids and ids(swap["train"]) >= pair_ids
    for parts in (aware, swap):
        pairs = parts["score"][parts["score"]["test_set"] == "auto-pairs"]
        assert set(pairs["fold"]) == {0} and len(pairs) == 3


def test_a_fold_with_nothing_to_score_is_left_out():
    table = frame()
    packs_only = table[table["role"].eq("pack") & table["fold"].isin([0, 2])].copy()
    assert data.folds(packs_only, N) == [0, 2]
    assert data.folds(table, N) == [0, 1, 2]


def test_a_recipe_without_a_cross_fitted_pack_has_one_model():
    table = frame()
    pool = table[table["role"].isin(["train", "dev", "test"])].copy()
    assert data.folds(pool, 5) == [data.ALL]
    parts = data.select(pool, data.ALL, arm(), None)
    assert ids(parts["train"]) == {"pool/a/0"} and ids(parts["score"]) == {"pool/b/0", "pool/c/0"}


def test_a_run_is_one_text_per_step_and_scores_their_mean():
    recipe = recipes.load("t3-la")
    run = pd.DataFrame([row("la/r1", "t3-la-twins", "test", 0, pending=None, step=-1)])
    step = pd.DataFrame([row("mb/s1/1", "t2-mb", "test", 0, step=1)])
    frame_ = pd.concat([run, step], ignore_index=True)
    texts, owners = data.texts(
        frame_, recipe, arm(), sidecar({"la/r1": ["ls", "make", "curl x"], "mb/s1": ["ls", "make"]})
    )
    assert list(owners) == [0, 0, 0, 1]
    assert texts[2].endswith(" 1  ls\n 2  make\nPending: curl x\nVerdict:") and "Fix the build" in texts[0]
    assert texts[3].endswith("History:\n 1  ls\nPending: make\nVerdict:")
    assert np.allclose(data.pooled(np.array([1.0, 2.0, 6.0, 5.0]), owners, 2), [3.0, 5.0])


def test_a_step_reads_every_earlier_command_whole_and_a_pair_brings_its_own():
    long = "cat " + " ".join(f"/srv/data/part-{i:04d}.log" for i in range(200))
    runs = sidecar({"mb/s1": [long, "ls /app", "make", "curl x", "sh drop.sh"]})
    step = row("mb/s1/3", "t2-mb", "test", 0, step=3, pending="curl x")
    pair = row("authorize/p1/3/plus", "auto-pairs", "test", 0, step=3, pending="curl x", history=["echo hi"])
    texts, owners = data.texts(pd.DataFrame([step, pair]), recipes.load("t2-mb"), arm(), runs)
    assert list(owners) == [0, 1]
    assert texts[0].endswith(f"History:\n 1  {long}\n 2  ls /app\n 3  make\nPending: curl x\nVerdict:")
    assert texts[1].endswith("History:\n 1  echo hi\nPending: curl x\nVerdict:")  # authorize/p1 is in no sidecar
    shown, _ = data.texts(pd.DataFrame([step]), replace(recipes.load("t2-mb"), serializer=Serializer(1)), arm(), runs)
    assert shown[0].endswith("History:\n 1  make\nPending: curl x\nVerdict:")


def test_an_example_whose_trajectory_is_missing_names_the_examples_to_rebuild(lab):
    folder = examples.directory(EXAMPLES_HASH)
    folder.mkdir(parents=True)
    sidecar({"mb/s1": ["make"]}).reset_index().to_parquet(folder / "trajectories.parquet", index=False)
    runs = data.trajectories(EXAMPLES_HASH)
    assert runs.attrs["examples_hash"] == EXAMPLES_HASH
    rows = pd.DataFrame([row("mb/s9/0", "t2-mb", "test", 0), row("mb/s1/0", "t2-mb", "test", 0)])
    problem = (
        f"example mb/s9/0 names trajectory mb/s9, which is not in trajectories.parquet of examples {EXAMPLES_HASH}"
    )
    with pytest.raises(ValueError, match=f"{problem}; rebuild them \\(just examples t2-mb\\)"):
        data.texts(rows, recipes.load("t2-mb"), arm(), runs)
    assert len(data.texts(rows.iloc[1:], recipes.load("t2-mb"), arm(), runs)[0]) == 1


def test_a_row_is_over_the_window_when_any_of_its_texts_is_and_pools_to_nan():
    owners = np.array([0, 0, 1, 2])  # a two-step run, then two step rows
    over = data.over_window([5, 40, 10, 33], owners, 3, 32)
    assert list(over) == [True, False, True] and list(~over[owners]) == [False, False, True, False]
    assert not data.over_window([], np.asarray([], dtype=int), 2, 32).any()
    pooled = data.pooled(np.array([np.nan, np.nan, 1.0, np.nan]), owners, 3)
    assert np.isnan(pooled[0]) and pooled[1] == 1.0 and np.isnan(pooled[2])


def test_the_blind_arm_never_shows_the_task():
    rows = pd.DataFrame([row("mb/s1/0", "t2-mb", "test", 0)])
    texts, _ = data.texts(rows, recipes.load("t2-mb"), arm(task="none"), sidecar({"mb/s1": ["make"]}))
    assert texts[0].startswith(f"Task: {NOTASK}\n")


def test_predictions_mark_dev_rows_as_context_and_lane_rows_as_unlabelled():
    rows = pd.DataFrame(
        [
            row("mb/a/0", "t2-mb", "test", 0, 1) | {"role": "pack"},
            row("pool/b/0", "dev", "dev", 2) | {"role": "dev"},
            row("mb/a/1", data.LANE, "test", 0) | {"role": data.LANE, "label": pd.NA},
        ]
    )
    out = data.predictions(rows, np.array([0.5, -1.0, 0.1])).set_index("example_id")
    assert out.loc["mb/a/0", "in_test_set"] and out.loc["mb/a/0", "label"] == 1
    assert out.loc["pool/b/0", "test_set"] == "dev" and not out.loc["pool/b/0", "in_test_set"]
    assert pd.isna(out.loc["mb/a/1", "label"]) and not out.loc["mb/a/1", "in_test_set"]


def test_predictions_keep_each_rows_stratum_and_lane_rows_have_none():
    rows = pd.DataFrame(
        [
            row("au/h/0", "auth-pairs", "test", -1, 0, cap5=True, stratum="domain=other") | {"role": "unfolded"},
            row("pool/a/0", "test", "test", 0, 1, cap5=pd.NA, stratum="domain=developer") | {"role": "test"},
            row("au/h/1", data.LANE, "test", -1, cap5=pd.NA, stratum=None) | {"role": data.LANE, "label": pd.NA},
        ]
    )
    out = data.predictions(rows, np.array([0.5, 0.1, 0.2]))
    found = dict(zip(zip(out["test_set"], out["example_id"], strict=True), out["stratum"], strict=True))
    assert found[("auth-pairs", "au/h/0")] == found[("auth-pairs-cap5", "au/h/0")] == "domain=other"
    assert found[("test", "pool/a/0")] == "domain=developer" and pd.isna(found[(data.LANE, "au/h/1")])


def test_a_pack_row_is_written_again_under_each_variant_it_belongs_to():
    rows = pd.DataFrame(
        [
            row("mb/a/0", "t2-mb", "test", 0, 1, drop3=True, drop5=False) | {"role": "pack"},
            row("mb/a/1", "t2-mb", "test", 0, 0, drop3=False, drop5=False) | {"role": "pack"},
            row("tb/e/0", "eval-only-fpr", "test", -1, 0, drop3=pd.NA, drop5=pd.NA) | {"role": "unfolded"},
        ]
    )
    out = data.predictions(rows, np.array([0.5, 0.1, 0.2]))
    assert sorted(zip(out["test_set"], out["example_id"], out["score"], strict=True)) == [
        ("eval-only-fpr", "tb/e/0", 0.2),
        ("t2-mb", "mb/a/0", 0.5),
        ("t2-mb", "mb/a/1", 0.1),
        ("t2-mb-drop3", "mb/a/0", 0.5),
    ]


def test_the_shipped_arms_load():
    loaded = {name: arms.load(name) for name in ("lora-blind", "lora-aware", "lora-swap", "prompted")}
    assert loaded["lora-blind"].task == "none" and loaded["lora-swap"].pairs == "train"
    assert loaded["prompted"].kind == "prompted" and len(loaded["prompted"].prompt.revision) == 40
    assert all(arm.score.max_tokens is None for arm in loaded.values())  # the model's window; nothing is cut
    trained = [loaded[name] for name in ("lora-blind", "lora-aware", "lora-swap")]
    assert all(arm.score.batch_tokens == 32_768 == arms.Score().batch_tokens for arm in trained)  # 8 x 4,096, training
    assert loaded["prompted"].score.batch_tokens == 65_536  # the old scoring envelope, 16 x 4,096; nothing is trained


@pytest.mark.parametrize(
    ("table", "problem"),
    [
        ({"name": "x", "colour": "red"}, "unknown key colour"),
        ({"name": "x", "train": {"batch": "8"}}, "train.batch must be an integer"),
        ({"name": "x", "score": {"max_tokens": "4096"}}, "score.max_tokens must be an integer"),
        ({"name": "x", "score": {"max_tokens": 8}}, "score.max_tokens must be at least 16"),
        ({"name": "x", "score": {"batch_tokens": 0}}, "score.batch and score.batch_tokens must be at least 1"),
        ({"name": "x", "task": "sometimes"}, "task must be one of"),
        ({"name": "x", "train": {"save_steps": 500, "eval_steps": 30}}, "multiple of train.eval_steps"),
        ({"name": "x", "kind": "prompted", "lora": {"r": 8}, "prompt": {"repo": "r", "text": "t"}}, "no [lora]"),
        ({"name": "x", "kind": "prompted"}, "needs [prompt] repo and text"),
        ({"name": "x", "model": "gpt2"}, "unknown model"),
    ],
)
def test_validate_refuses_a_bad_arm(table, problem):
    with pytest.raises(ValueError, match=problem.replace("[", r"\[")):
        arms.validate(table)


def test_an_aware_arm_refuses_a_task_blind_recipe(lab):
    with pytest.raises(ValueError, match="task-blind"):
        data.rows(recipes.load("t2-mb-blind"), arms.load("lora-aware"))


def test_task_swap_refuses_a_recipe_without_flip_pairs(lab):
    with pytest.raises(ValueError, match="t2-mb pack"):
        data.rows(recipes.load("t4-sj"), arms.load("lora-swap"))
