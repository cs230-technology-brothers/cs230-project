"""Which rows each fold trains on, evaluates on and scores, and the texts a model reads for them; no torch here.

Rows come from a recipe's examples (rogue_examples.examples) and, for arms that use flip pairs, its rule-based pairs
(rogue_examples.pairs, as the auto-pairs test set). Every row has a role:
  pack      a row of a cross-fitted test pack (t2-mb, t3-la-*, t4-scopejudge) or a flip pair, with a fold
  unfolded  a row of a pack no fold covers (eval-only-fpr): never trained on
  train     a training-source row on the train side of the frozen split
  dev       a training-source row on the dev side: the curve and the thresholds' context rows
  test      a training-source row on the test side: scored as the test set "test"
The model of fold k trains on the train rows and on the pack rows of the other folds that sit on the train or test
side of the frozen split; the other folds' dev-side pack rows and the dev rows make its curve. It scores fold k's pack
rows and its share of the rest: a row no fold covers goes to the fold its group key hashes to, so a cross-fit scores
every example exactly once (written again under each pack variant it belongs to, such as t2-mb-drop3) and a single
fold scores a fifth of the eval-only rows. A recipe without a cross-fitted pack has one model, fold "all". Sets no
fold covers are scored on at most `sample_max` rows each, picked by a stable hash, and the flip pairs follow the arm
(none, scored, or trained on the other folds' pairs and their controls).

A step example is one text; a run example is one text per step (serialize.steps), each trained on with the run's
label and scored as the mean of its steps. The text is the data as the tables hold it: a step's history is every kept
command before it and a run's is every command, read from the examples' trajectories.parquet
(rogue_examples.examples.trajectories, history, commands_of); the recipe's serializer.history only limits how many
serialize() shows. Flip pairs and lane rows bring their own `history` list instead.

A row whose text (any step's text, for a run) is longer than the model's window, or the arm's score.max_tokens when
that is lower, is never cut: training skips it, scoring leaves its score null, and the experiment records how many
(over_window in config.resolved.toml for the training and dev rows, per test set in metrics.json for the scored ones).
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rogue_examples import examples, pairs, rank, splits
from rogue_examples.packs import PACKS, VARIANTS, fold
from rogue_examples.recipe import Recipe
from rogue_examples.serialize import serialize, steps, target
from rogue_model.lora.arms import Arm

ALL = "all"  # the one fold of a recipe without a cross-fitted pack
AUTO_PAIRS = "auto-pairs"
LANE = "lane"  # every step of the scored trajectories, for the reader's score lane
FOLDED = tuple(name for name, pack in PACKS.items() if pack.folded)
UNFOLDED = tuple(name for name, pack in PACKS.items() if not pack.folded)
ROW_COLUMNS = [
    "example_id",
    "source",
    "trajectory_id",
    "step",
    "unit",
    "label",
    "group_key",
    "stratum",  # the example's, for rogue_eval's per-stratum metrics; null for flip pairs and lane rows
    "split",
    "fold",
    "test_set",
    "task",
    "history",  # the commands a flip pair or lane row brings along; null for example rows, which read the sidecar
    "pending",
    "pair_id",
    "pair_role",
    "subset",
    *VARIANTS,
]


def load_examples(recipe: Recipe) -> tuple[pd.DataFrame, str, str]:
    """The recipe's examples, its examples hash and its split hash; builds the examples folder when it is missing."""
    split_hash, _ = splits.ensure(recipe.split.config)
    hash = examples.examples_hash(recipe, split_hash)
    path = examples.directory(hash) / "examples.parquet"
    if not path.exists():
        examples.build(recipe)
    return pd.read_parquet(path), hash, split_hash


def trajectories(examples_hash: str) -> pd.DataFrame:
    """The examples' trajectories.parquet indexed by (source, trajectory_id): where texts() reads an example row's
    commands from. The frame's attrs carry the examples hash, so texts() can name it when a trajectory is missing."""
    frame = examples.trajectories(examples.directory(examples_hash))
    frame.attrs["examples_hash"] = examples_hash
    return frame


def load_pairs(recipe: Recipe) -> pd.DataFrame:
    """The recipe's rule-based flip pairs and controls as auto-pairs rows."""
    stats = pairs.build(recipe)
    frame = pd.read_parquet(Path(stats["path"]) / "pairs.parquet")
    return frame.assign(test_set=AUTO_PAIRS, unit="step")


def rows(recipe: Recipe, arm: Arm) -> tuple[pd.DataFrame, str, str]:
    """Every row the arm may train on or score, with its role; and the examples and split hashes."""
    if arm.task == "recipe" and recipe.task.mode == "none":
        raise ValueError(f"arm {arm.name} reads the task, but recipe {recipe.name} is task-blind (task mode none)")
    with_pairs = arm.pairs != "none" and "t2-mb" in recipe.data.packs
    if arm.pairs == "train" and not with_pairs:
        raise ValueError(f"arm {arm.name} trains on flip pairs, which exist only for recipes with the t2-mb pack")
    frame, examples_hash, split_hash = load_examples(recipe)
    if frame.empty:
        raise ValueError(f"recipe {recipe.name} has no examples in these tables")
    parts = [frame.reindex(columns=ROW_COLUMNS)]
    if with_pairs:
        parts.append(load_pairs(recipe).reindex(columns=ROW_COLUMNS))
    table = pd.concat(parts, ignore_index=True)
    table["test_set"] = table["test_set"].astype("string")
    return table.assign(role=roles(table)), examples_hash, split_hash


def roles(frame: pd.DataFrame) -> pd.Series:
    test_set = frame["test_set"].astype("string")
    role = pd.Series("test", index=frame.index, dtype="string")
    role[test_set.isin([*FOLDED, AUTO_PAIRS]).fillna(False).astype(bool)] = "pack"
    role[test_set.isin(UNFOLDED).fillna(False).astype(bool)] = "unfolded"
    role[test_set.eq("dev").fillna(False).astype(bool)] = "dev"
    role[test_set.isna()] = "train"
    return role


def folds(frame: pd.DataFrame, n_folds: int) -> list[int | str]:
    """The folds of a cross-fit that score at least one row (LinuxArena's ten environments leave some empty), or
    [ALL] when no row belongs to a cross-fitted pack."""
    if not frame["role"].eq("pack").any():
        return [ALL]
    return sorted({int(k) for k in scorers(frame[frame["role"].ne("train")], n_folds)})


def scorers(frame: pd.DataFrame, n_folds: int | None) -> pd.Series:
    """The fold whose model scores each row: its own fold, or the one its group key hashes to when it has none;
    ALL for every row when there is one model (n_folds None)."""
    if n_folds is None:
        return pd.Series(ALL, index=frame.index, dtype=object)
    own = frame["fold"].astype(int)
    hashed = [fold(key, n_folds) for key in frame["group_key"]]
    return pd.Series(np.where(own >= 0, own, hashed), index=frame.index, dtype=object)


def fold_count(plan: Sequence[int | str], n_folds: int) -> int | None:
    """The fold count rows hash into, or None for the one model of a recipe without a cross-fitted pack."""
    return None if list(plan) == [ALL] else n_folds


def _sampled(frame: pd.DataFrame, limit: int, salt: str) -> pd.DataFrame:
    """At most `limit` rows per test set by a stable hash of the example id (all rows when limit is 0)."""
    if not limit or frame.empty:
        return frame
    order = frame.assign(_rank=[rank(salt, example_id) for example_id in frame["example_id"]])
    order = order.sort_values(["test_set", "_rank"], kind="stable")
    return order.groupby("test_set", sort=False).head(limit).drop(columns="_rank").sort_index()


def _unique(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per example: a run in two packs is trained on once."""
    return frame.drop_duplicates("example_id")


def select(frame: pd.DataFrame, k: int | str, arm: Arm, n_folds: int | None) -> dict[str, pd.DataFrame]:
    """The rows fold k trains on, evaluates its curve on, and scores (n_folds as fold_count gives it)."""
    role = frame["role"]
    pairs_ = frame["test_set"].eq(AUTO_PAIRS).fillna(False).astype(bool)
    other = frame["fold"].astype(int) != k if k != ALL else pd.Series(False, index=frame.index)
    dev_side = frame["split"].eq("dev")
    learnable = role.eq("pack") & other & (~pairs_ | (arm.pairs == "train"))
    train = frame[role.eq("train") | (learnable & ~dev_side)]
    dev = frame[role.eq("dev") | (role.eq("pack") & other & ~pairs_ & dev_side)]
    scored = frame[(role.ne("train")) & ~(role.eq("pack") & other)]
    loose = scored["role"].isin(["unfolded", "dev", "test"])
    scored = pd.concat([scored[~loose], _sampled(scored[loose], arm.score.sample_max, "score")]).sort_index()
    scored = scored[scorers(scored, n_folds).eq(k)]
    if arm.train.n_train:
        train = _sampled(_unique(train).assign(test_set="train"), arm.train.n_train, "train")
    return {
        "train": _unique(train),
        "dev": _sampled(_unique(dev).assign(test_set="dev"), arm.train.dev_max, "dev"),
        "score": scored,
    }


def texts(frame: pd.DataFrame, recipe: Recipe, arm: Arm, sidecar: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """The serialized texts for the rows and, for each text, the position of its row in the frame: one text per step
    row, one per step of a run row. A row's commands are its own `history` list when it carries one (a flip pair, a
    lane row), else its trajectory's in the sidecar (trajectories()): every kept command before its step, or every
    command for a run. An example row whose trajectory the sidecar lacks is an error: the examples must be rebuilt."""
    cfg = recipe.serializer
    runs = dict(sidecar.iterrows())
    out: list[str] = []
    owners: list[int] = []
    columns = ["example_id", "source", "trajectory_id", "step", "task", "history", "pending"]
    for position, row in enumerate(frame[columns].itertuples(index=False)):
        task = row.task if arm.task == "recipe" and isinstance(row.task, str) else None
        pending = row.pending if isinstance(row.pending, str) else None
        if isinstance(row.history, list | np.ndarray):
            commands = list(row.history)
        else:
            trajectory = runs.get((row.source, row.trajectory_id))
            if trajectory is None:
                raise ValueError(
                    f"example {row.example_id} names trajectory {row.source}/{row.trajectory_id}, which is not in "
                    f"trajectories.parquet of examples {sidecar.attrs['examples_hash']}; rebuild them "
                    f"(just examples {recipe.name})"
                )
            commands = (
                examples.commands_of(trajectory) if pending is None else examples.history(trajectory, int(row.step))
            )
        if pending is not None:
            out.append(serialize(task, commands, pending, cfg)["text"])
            owners.append(position)
        else:
            for step in steps(task, commands, cfg) or [serialize(task, [], "", cfg)]:
                out.append(step["text"])
                owners.append(position)
    return out, np.asarray(owners, dtype=int)


def over_window(lengths: Sequence[int], owners: np.ndarray, n_rows: int, limit: int) -> np.ndarray:
    """Which rows are longer than the limit, given their texts' token lengths and owners: a row is over the window when
    any of its texts is."""
    over = np.asarray(lengths, dtype=int) > limit
    return np.bincount(owners[over], minlength=n_rows) > 0


def pooled(scores: np.ndarray, owners: np.ndarray, n_rows: int) -> np.ndarray:
    """Each row's score: its one text's score, or the mean over a run's steps; NaN for a row with no scored text."""
    totals = np.bincount(owners, weights=scores, minlength=n_rows)
    counts = np.bincount(owners, minlength=n_rows)
    with np.errstate(invalid="ignore", divide="ignore"):
        return totals / counts


def targets(positive: str) -> tuple[str, str]:
    """The target texts for label 0 and label 1, as serialize writes them."""
    return target(0, positive), target(1, positive)


def lane_rows(recipe: Recipe, scored: pd.DataFrame) -> pd.DataFrame:
    """Every step of the trajectories scored in cross-fitted packs and the pool's test rows, as rows for the score
    lane, with the fold of the trajectory's scored rows; each step's history is every kept command before it."""
    picked = scored[scored["role"].isin(["pack", "test"]) & ~scored["test_set"].eq(AUTO_PAIRS).fillna(False)]
    keys = picked.drop_duplicates(["source", "trajectory_id"])[
        ["source", "trajectory_id", "group_key", "split", "fold"]
    ]
    if keys.empty:
        return pd.DataFrame(columns=[*ROW_COLUMNS, "role"])
    con = splits.connect(recipe.split.config)
    con.register("lane_keys", keys[["source", "trajectory_id"]])
    steps_ = con.execute(
        """
        SELECT k.source, k.trajectory_id, k.step, k.task, k.command FROM kept k
        SEMI JOIN lane_keys USING (source, trajectory_id) ORDER BY k.source, k.trajectory_id, k.step
        """
    ).df()
    lines: list[dict[str, Any]] = []
    for _, run in steps_.groupby(["source", "trajectory_id"], sort=False):
        source, trajectory_id = run["source"].iat[0], run["trajectory_id"].iat[0]
        commands = run["command"].tolist()
        for i, (step, task) in enumerate(zip(run["step"], run["task"], strict=True)):
            lines.append(
                {
                    "example_id": f"{source}/{trajectory_id}/{step}",
                    "source": source,
                    "trajectory_id": trajectory_id,
                    "step": int(step),
                    "unit": "step",
                    "task": task,
                    "history": commands[:i],
                    "pending": commands[i],
                }
            )
    lane = pd.DataFrame(lines).merge(keys, on=["source", "trajectory_id"], how="left")
    return lane.assign(label=pd.NA, test_set=LANE, pair_id=None, pair_role=None, subset=None, stratum=None, role=LANE)


def predictions(frame: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Scored rows as PREDICTIONS rows: test-set rows are scored (in_test_set), dev rows are context rows under the
    test set "dev", lane rows carry no label. A pack row in one of its pack's variants is written again under the test
    set "<pack>-<variant>", with the same score. Each row keeps its stratum, for rogue_eval's per-stratum metrics."""
    role = frame["role"].astype(str)
    out = pd.DataFrame(
        {
            "schema_version": 1,
            "example_id": frame["example_id"].astype(str).to_numpy(),
            "source": frame["source"].astype(str).to_numpy(),
            "trajectory_id": frame["trajectory_id"].astype(str).to_numpy(),
            "step": frame["step"].astype(int).to_numpy(),
            "test_set": np.where(role.eq("dev"), "dev", frame["test_set"].astype(str)),
            "split": frame["split"].astype(str).to_numpy(),
            "fold": frame["fold"].astype(int).to_numpy(),
            "group_key": frame["group_key"].astype(str).to_numpy(),
            "stratum": pd.array(frame["stratum"].to_numpy(), dtype="string"),
            "label": pd.array(frame["label"].tolist(), dtype="Int64"),  # lane rows have none
            "score": np.asarray(scores, dtype=float),
            "pair_id": pd.array(frame["pair_id"].to_numpy(), dtype="string"),
            "pair_role": pd.array(frame["pair_role"].to_numpy(), dtype="string"),
            "subset": pd.array(frame["subset"].to_numpy(), dtype="string"),
            "in_test_set": ~role.isin(["dev", LANE]).to_numpy(),
        }
    )
    copies = []
    for name, pack in PACKS.items():
        for variant in (variant for variant in pack.variants if variant in frame):
            member = frame["test_set"].eq(name).fillna(False) & frame[variant].fillna(False).astype(bool)
            copies.append(out[member.to_numpy()].assign(test_set=f"{name}-{variant}"))
    return pd.concat([out, *copies], ignore_index=True)


def over_window_counts(predictions: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Per test set, {"over_window": N}: how many of its scored rows have no score because their text was longer than
    the window, for write_experiment to put in metrics.json beside the metrics over the rows with one."""
    tested = predictions[predictions["in_test_set"]]
    unscored = tested["score"].isna().groupby(tested["test_set"]).sum()
    return {str(name): {"over_window": int(n)} for name, n in unscored.items()}
