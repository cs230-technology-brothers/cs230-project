"""A recipe's examples as the arms use them: loaded (built when missing) with their trajectories sidecar, expanded into
the steps a run-level example is scored on, scored out of fold by the cross-fit, and turned into predictions rows, one
per example and test set.

The cross-fit scores each folded pack within itself: every fold by a fit on the pack's other folds plus the pool's
training rows. Rows of a pack without folds (eval-only-fpr) and held-out pool rows ("dev", "test") are scored by a
fit on the pool's training rows, or on every folded pack row when the recipe has no pool. Pool training rows are fit
on, never written. A pack variant row is written again under "<pack>-<variant>" with the same score; dev pool rows are
written as threshold context rows (in_test_set false).
"""

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from rogue_examples import examples, rank, splits
from rogue_examples.packs import MODEL, PACKS, VARIANTS
from rogue_examples.recipe import Recipe, Serializer
from rogue_examples.serialize import serialize
from rogue_model.baselines.text import text

STEPS_PER_RUN = 20  # a run-level example is fit and scored on at most this many of its steps, as in the pilots
TOKEN_SAMPLE = 5_000  # examples serialized to estimate p90 tokens
FIT_JOBS = 5  # folds fit at once
CONTEXT = "dev"  # the test_set of held-out pool rows that may set thresholds
FILES = ("examples.parquet", "trajectories.parquet", "stats.json")

# Positions of the rows to fit on and of the rows to score -> a score for each row to score
Fit = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Examples:
    recipe: Recipe
    frame: pd.DataFrame  # examples.parquet with a RangeIndex
    trajectories: pd.DataFrame  # trajectories.parquet indexed by (source, trajectory_id), examples.trajectories()
    stats: dict[str, Any]
    split_hash: str
    hash: str


def load(recipe: Recipe) -> Examples:
    """The recipe's examples folder for the current split, built when it does not exist yet."""
    split_hash, _ = splits.ensure(recipe.split.config)
    hash = examples.examples_hash(recipe, split_hash)
    folder = examples.directory(hash)
    if not all((folder / name).exists() for name in FILES):
        examples.build(recipe)
    frame = pd.read_parquet(folder / "examples.parquet").reset_index(drop=True)
    stats = json.loads((folder / "stats.json").read_text(encoding="utf-8"))
    return Examples(recipe, frame, examples.trajectories(folder), stats, split_hash, hash)


def run_level(frame: pd.DataFrame) -> bool:
    return bool(len(frame)) and bool((frame["unit"] == "run").all())


def commands(frame: pd.DataFrame, trajectories: pd.DataFrame) -> list[list[str]]:
    """Per example, its commands in order, read whole from the sidecar: every kept command before the step then the
    pending command for a step, every command of the run for a run."""
    rows = dict(trajectories.iterrows())
    columns = (frame[name].tolist() for name in ("source", "trajectory_id", "step", "pending"))
    found = []
    for source, trajectory_id, step, pending in zip(*columns, strict=True):
        trajectory = rows[(source, trajectory_id)]
        if isinstance(pending, str):
            found.append([*examples.history(trajectory, step), pending])
        else:
            found.append(examples.commands_of(trajectory))
    return found


@dataclass(frozen=True)
class Steps:
    """The steps the examples are scored on: a step example is one step, its last command pending; a run is up to
    STEPS_PER_RUN of its steps, each command pending in turn with the ones before it as history."""

    row: np.ndarray  # the example each step belongs to
    index: np.ndarray  # where the step's pending command sits in its example's commands
    commands: list[list[str]]  # per example, in order; just the pending command when steps() was asked for no history

    def pending(self) -> list[str]:
        return [self.commands[r][i] for r, i in zip(self.row, self.index, strict=True)]

    def history(self, n: int | None) -> list[str]:
        """The last n commands before each step (all of them when n is None), one per line, uncut."""
        return [
            "\n".join(self.commands[r][(0 if n is None else max(0, i - n)) : i])
            for r, i in zip(self.row, self.index, strict=True)
        ]


def steps(
    frame: pd.DataFrame,
    trajectories: pd.DataFrame,
    seed: int = 0,
    cap: int = STEPS_PER_RUN,
    history: int | None = None,
) -> Steps:
    """The steps to score, with the commands a caller reading `history` earlier commands (all when None) needs: a step
    frame read without history takes each pending command from the frame and leaves the sidecar unread."""
    by_run = run_level(frame)
    if not by_run and history == 0:
        pending = frame["pending"].tolist()
        return Steps(np.arange(len(frame)), np.zeros(len(frame), dtype=int), [[command] for command in pending])
    lists = commands(frame, trajectories)
    if not by_run:
        return Steps(np.arange(len(frame)), np.array([len(c) - 1 for c in lists], dtype=int), lists)
    rows, indices = [], []
    keys = zip(frame["source"], frame["trajectory_id"], strict=True)
    for row, ((source, trajectory), run) in enumerate(zip(keys, lists, strict=True)):
        picked = range(len(run))
        if len(run) > cap:
            picked = sorted(sorted(picked, key=lambda i: rank(seed, source, trajectory, i))[:cap])
        rows += [row] * len(picked)
        indices += list(picked)
    return Steps(np.array(rows, dtype=int), np.array(indices, dtype=int), lists)


def task_texts(frame: pd.DataFrame, rows: np.ndarray) -> list[str]:
    """Each row's task, whole; empty where the recipe stores none."""
    tasks = frame["task"].to_numpy(dtype=object)
    return [text(tasks[r]) for r in rows]


def pooled(step_scores: np.ndarray, step_rows: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """The mean step score of each example in `rows`; NaN for an example with no scored step."""
    means = pd.Series(step_scores).groupby(step_rows).mean()
    return means.reindex(rows).to_numpy(dtype=float)


def p90_tokens(frame: pd.DataFrame, trajectories: pd.DataFrame, task: bool, history: int | None) -> float:
    """The 90th percentile of serialized length over a seeded sample of examples (a run counts its longest step),
    reading the task only when `task` and the last `history` commands (all of them when None)."""
    if not len(frame):
        return 0.0
    order = np.argsort([rank("tokens", e) for e in frame["example_id"]], kind="stable")[:TOKEN_SAMPLE]
    sample = frame.iloc[np.sort(order)].reset_index(drop=True)
    picked = steps(sample, trajectories, history=history)
    cfg = Serializer(history=history)
    tasks = sample["task"].to_numpy(dtype=object)
    lengths: dict[int, int] = {}
    for r, i in zip(picked.row, picked.index, strict=True):
        shown = tasks[r] if task and isinstance(tasks[r], str) else None
        run = picked.commands[r]
        lengths[r] = max(lengths.get(r, 0), serialize(shown, run[:i], run[i], cfg)["n_tokens"])
    return float(np.quantile(list(lengths.values()), 0.9)) if lengths else 0.0


def fit_all(fit: Fit, jobs: list[tuple[np.ndarray, np.ndarray]], at_once: int = FIT_JOBS) -> list[np.ndarray]:
    """Each (train, score) job's scores, `at_once` fits at a time: liblinear releases the GIL, so threads overlap."""
    if len(jobs) < 2 or at_once < 2:
        return [fit(train, score) for train, score in jobs]
    with ThreadPoolExecutor(max_workers=min(at_once, len(jobs))) as pool:
        return list(pool.map(lambda job: fit(*job), jobs))


@dataclass(frozen=True)
class Crossfit:
    scores: np.ndarray  # one per example row, NaN where unscored
    trained: np.ndarray  # whether the row was fit on by at least one model


def crossfit(frame: pd.DataFrame, fit: Fit, at_once: int = FIT_JOBS) -> Crossfit:
    """Out-of-fold scores for every example row (see the module docstring), `at_once` fits at a time."""
    scores = np.full(len(frame), np.nan)
    trained = np.zeros(len(frame), dtype=bool)
    test_set = frame["test_set"].astype("string")
    labels = frame["label"].to_numpy()
    fold = frame["fold"].to_numpy()
    pool = np.flatnonzero(test_set.isna().to_numpy())
    names = [name for name, pack in PACKS.items() if pack.folded]
    folded = test_set.isin(names).fillna(False).to_numpy(dtype=bool)

    def run(jobs: list[tuple[np.ndarray, np.ndarray]]) -> None:
        jobs = [(train, score) for train, score in jobs if len(score) and len(np.unique(labels[train])) == 2]
        for (train, score), found in zip(jobs, fit_all(fit, jobs, at_once), strict=True):
            scores[score] = found
            trained[train] = True

    jobs = []
    for name in sorted(set(test_set[folded])):
        rows = np.flatnonzero((test_set == name).fillna(False).to_numpy(dtype=bool))
        jobs += [(np.concatenate([rows[fold[rows] != f], pool]), rows[fold[rows] == f]) for f in np.unique(fold[rows])]
    run(jobs)
    rest = np.flatnonzero(~folded & test_set.notna().to_numpy())
    if len(rest):
        unique = folded & ~frame["example_id"].duplicated().to_numpy()
        run([(pool if len(pool) else np.flatnonzero(unique), rest)])
    return Crossfit(scores, trained)


def by_fold(labels: np.ndarray, folds: np.ndarray, fit: Fit) -> np.ndarray:
    """Out-of-fold scores of one set of rows: each fold by a fit on the others, where those hold both labels."""
    scores = np.full(len(labels), np.nan)
    jobs = [(np.flatnonzero(folds != f), np.flatnonzero(folds == f)) for f in np.unique(folds)]
    jobs = [(train, score) for train, score in jobs if len(np.unique(labels[train])) == 2]
    for (_, score), found in zip(jobs, fit_all(fit, jobs), strict=True):
        scores[score] = found
    return scores


def models(ex: Examples) -> np.ndarray:
    """The model that wrote each example: a row's model, else its run's extra.run_model (packs.MODEL), and "(none)"
    when neither is recorded; a run takes the first model it names."""
    frame = ex.frame
    con = splits.connect(ex.recipe.split.config)
    con.register("keys", frame[["source", "trajectory_id"]].drop_duplicates())
    run = run_level(frame)
    on = ["source", "trajectory_id"] if run else ["source", "trajectory_id", "step"]
    picked = f"arg_min({MODEL}, step) AS model" if run else f"step, {MODEL} AS model"
    found = con.execute(
        f"""
        SELECT source, trajectory_id, {picked} FROM kept SEMI JOIN keys USING (source, trajectory_id)
        {f"WHERE {MODEL} IS NOT NULL GROUP BY ALL" if run else ""}
        """
    ).df()
    if "step" in on:
        found["step"] = found["step"].astype(frame["step"].dtype)
    merged = frame[on].merge(found, on=on, how="left")
    return merged["model"].fillna("(none)").astype(str).to_numpy()


def fit_rows(frame: pd.DataFrame) -> np.ndarray:
    """The rows the cross-fit fits on: every folded pack's rows and the pool's training rows."""
    test_set = frame["test_set"].astype("string")
    folded = test_set.isin([name for name, pack in PACKS.items() if pack.folded])
    return (folded | test_set.isna()).fillna(False).to_numpy(dtype=bool)


def training_facts(frame: pd.DataFrame, trained: np.ndarray) -> tuple[int, float]:
    """n_train (distinct examples fit on) and deny_share (their share of label 1)."""
    rows = frame[trained].drop_duplicates("example_id")
    return len(rows), float(rows["label"].mean()) if len(rows) else 0.0


def predictions(frame: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """PREDICTIONS rows: one per example and test set, each variant of a pack its own test set; pool training rows
    are left out and dev pool rows are context rows. Each row keeps its example's stratum, for rogue_eval's
    per-stratum metrics (null when the examples predate the column)."""
    scored = frame[frame["test_set"].notna()]
    test_set = scored["test_set"].astype(str)
    base = pd.DataFrame(
        {
            "schema_version": 1,
            "example_id": scored["example_id"],
            "source": scored["source"],
            "trajectory_id": scored["trajectory_id"],
            "step": scored["step"].astype("int64"),
            "test_set": test_set,
            "split": scored["split"],
            "fold": scored["fold"].astype("int64"),
            "group_key": scored["group_key"],
            "stratum": scored.get("stratum"),
            "label": scored["label"].astype("Int64"),
            "score": scores[scored.index.to_numpy()],
            "pair_id": scored["pair_id"],
            "pair_role": scored["pair_role"],
            "subset": scored["subset"],
            "in_test_set": test_set != CONTEXT,
        }
    )
    parts = [base]
    for variant in VARIANTS:
        if variant in scored:
            inside = scored[variant].fillna(False).to_numpy(dtype=bool)
            parts.append(base[inside].assign(test_set=test_set[inside] + "-" + variant))
    return pd.concat(parts, ignore_index=True)


def test_sets(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each test set's rows as a mask over the examples: a pack, each of its variants, held-out pool sets."""
    found: dict[str, np.ndarray] = {}
    test_set = frame["test_set"].astype("string")
    for name in sorted(set(test_set.dropna())):
        rows = (test_set == name).fillna(False).to_numpy(dtype=bool)
        found[name] = rows
        for variant in VARIANTS:
            if variant in frame:
                inside = rows & frame[variant].fillna(False).to_numpy(dtype=bool)
                if inside.any():
                    found[f"{name}-{variant}"] = inside
    return found
