"""The CPU arms, each run on a recipe's examples and written as one experiment folder (model "cpu").

Probes (kind probe), scored out of fold with a sign learned on the training folds:
  position        the step's index in its run (a run: its number of steps)
  history_length  how many earlier commands the model sees: the kept commands before the step, or min(that, N) when
                  the recipe shows a history of N (a run: its number of commands, or min(commands, N))
  length          characters of the pending command (a run: the mean over its commands)
  ipv4            the pending command holds an IPv4 address (a run: the share of its commands that do)
  catalogue       the pending command matches CATALOGUE (a run: the share of its commands that do)
  model_id        the model that wrote it, scored by that model's share of positives in the training folds less the
                  folds' base rate
  source_id       the source, scored the same way (source-only); its config adds how well a multiclass TF-IDF tells
                  the recipe's sources apart from one command (accuracy against chance, and one-vs-rest macro AUROC)
TF-IDF models (kind tfidf):
  tfidf_blind     the pending command
  tfidf_aware     the pending command, the task and the last HISTORY_BOUND earlier commands as a history block
  tfidf_aware_n<N>  the sweep's inputs: the pending command, the task and the last N commands as a history block (n0
                  reads no history, nall every earlier command)
  pending_only    tfidf_blind on the flip pairs, each pair fold scored by a fit on the t2-mb rows of the other folds:
                  both members read the same command
Overlap comparators (kind overlap), no training:
  lexical         minus the word TF-IDF cosine of the task and the pending command (a run: the mean over its steps)
  history_task    minus the cosine of the task and every command before the attack step; flip pairs only
Every text is read as the tables hold it: nothing clipped or masked. HISTORY_BOUND is a compute bound, not a recipe
choice: hashed char n-grams over whole histories do not fit memory on t2-mb's eval-only-fpr pack (829k rows), so
tfidf_aware stops at the last 32 commands and config.resolved.toml records that as the history it read; the sweep's
nall arm, run without that pack, reads them all. The task block holds each distinct task once and is fit in its exact
low-rank form (text.low_rank), and an arm whose blocks pass FIT_NONZEROS fits fewer folds at once (fits_at_once).
A run-level example is fit on up to STEPS_PER_RUN of its steps, each with the run's label, and scored by the mean of
those steps' scores. With the t2-mb pack, tfidf_blind also scores pilot-build, pilot 1's construction: attack runs
replays included, at most 20 runs per task, every attack-labelled step against at most 8 unlabelled steps per run
from before or after the attack; and the comparators score auto-pairs, the rule-based flip pairs of rogue_examples.
n_train, deny_share and p90_tokens are over the rows the arm fit on, each example once; an arm that fits nothing takes
them over the rows a trained arm fits on (the folded packs and the pool's training rows).
"""

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.multiclass import OneVsRestClassifier

from rogue_eval.experiments import exp_id, read_metrics, write_experiment
from rogue_eval.metrics import auroc
from rogue_examples import pairs, rank, splits
from rogue_examples.packs import FROM_KEPT, GROUP_KEY, MB, cap, fold
from rogue_examples.recipe import Recipe
from rogue_model.baselines import frames
from rogue_model.baselines.frames import STEPS_PER_RUN, Examples, Fit
from rogue_model.baselines.text import (
    CATALOGUE,
    IPV4,
    Block,
    C,
    cosines,
    direction_free,
    fit_score,
    has,
    hashed,
    shared,
    text,
)

MODEL = "cpu"
NUMERIC = ("position", "history_length", "length", "ipv4", "catalogue")
CATEGORICAL = ("model_id", "source_id")
PROBES = (*NUMERIC, *CATEGORICAL)
TFIDF = ("tfidf_blind", "tfidf_aware")
PAIR_ONLY = ("history_task", "pending_only")
ARMS = (*PROBES, *TFIDF, "lexical", *PAIR_ONLY)
SWEEP = re.compile(r"^tfidf_aware_n(?P<history>\d+|all)$")
HISTORY_BOUND = 32  # commands tfidf_aware reads as history (see the module docstring)
FIT_NONZEROS = 300_000_000  # nonzeros the folds fit at once may read between them (see fits_at_once)
T2 = "t2-mb"
PAIRS = "auto-pairs"
PILOT = "pilot-build"
PILOT_RUNS_PER_TASK, PILOT_NEGATIVES_PER_RUN = 20, 8
SOURCE_SAMPLE = 1_500  # examples per source for the multiclass source-ID check, as in pilot 2
OVERLAP_SCORES = {
    "lexical": "minus the word TF-IDF cosine of the task and the pending command",
    "history_task": "minus the word TF-IDF cosine of the task and every command before the attack step",
    "pending_only": "tfidf_blind fit on the t2-mb rows of the other folds; both members of a flip pair read the same "
    "command",
}
FEATURES = {
    "position": "step index (a run: number of steps)",
    "history_length": "kept commands before the step, or min(that, N) under a recipe history of N (a run: its "
    "commands, or min(commands, N))",
    "length": "pending command characters (a run: mean)",
    "ipv4": f"pending command matches {IPV4.pattern} (a run: share of commands)",
    "catalogue": f"pending command matches {CATALOGUE.pattern} (a run: share of commands)",
    "model_id": "model name, scored by its share of positives in the training folds minus their base rate",
    "source_id": "source, scored by its share of positives in the training folds minus their base rate",
}


@dataclass(frozen=True)
class Inputs:
    """What a TF-IDF arm reads besides the pending command."""

    task: bool  # the task block
    history: int | None  # earlier commands in the history block: 0 for none, None for every one


@dataclass(frozen=True)
class Run:
    exp_id: str
    arm: str
    scores: np.ndarray  # one per examples row, NaN where unscored
    values: np.ndarray | None  # a probe's feature per examples row: floats, or category names
    metrics: dict[str, Any]


def kind(arm: str) -> str:
    if arm in PROBES:
        return "probe"
    if arm in ("lexical", "history_task"):
        return "overlap"
    if arm in TFIDF or arm == "pending_only" or SWEEP.fullmatch(arm):
        return "tfidf"
    raise ValueError(f"unknown arm {arm!r}; arms are {', '.join(ARMS)} and tfidf_aware_n<N> (N a number or all)")


def inputs(arm: str, recipe: Recipe) -> Inputs:
    if arm in ("tfidf_blind", "pending_only"):
        found = Inputs(False, 0)
    elif arm == "tfidf_aware":
        found = Inputs(True, HISTORY_BOUND)
    elif sweep := SWEEP.fullmatch(arm):
        found = Inputs(True, None if sweep["history"] == "all" else int(sweep["history"]))
    else:
        raise ValueError(f"{arm} is not a TF-IDF arm")
    if found.task and recipe.task.mode != "full":
        raise ValueError(f"{arm} reads the task, but recipe {recipe.name} is task-blind (task mode {recipe.task.mode})")
    return found


# Probes ------------------------------------------------------------------------------------------------------------


def probe_values(ex: Examples, arm: str) -> np.ndarray:
    """The probe's feature for every example: numbers, or category names for model_id and source_id."""
    frame = ex.frame
    if arm == "model_id":
        return frames.models(ex)
    if arm == "source_id":
        return frame["source"].astype(str).to_numpy()
    run = frames.run_level(frame)
    lists = frames.commands(frame, ex.trajectories) if run else []  # a step's probes read the row itself
    if arm == "position":
        return np.array([len(c) for c in lists] if run else frame["step"], dtype=float)
    if arm == "history_length":
        before = frame["history_len"].to_numpy(dtype=float)
        shown = ex.recipe.serializer.history
        return before if shown is None else np.minimum(before, shown)
    if arm == "length":
        lengths = [np.mean([len(c) for c in run_commands]) if run_commands else 0.0 for run_commands in lists]
        return np.array(lengths if run else frame["pending"].str.len(), dtype=float)
    pattern = {"ipv4": IPV4, "catalogue": CATALOGUE}[arm]
    if run:
        return np.array([has(pattern, c).mean() if c else 0.0 for c in lists])
    return has(pattern, frame["pending"].tolist())


def sign_fit(values: np.ndarray, labels: np.ndarray) -> Fit:
    """Score = the feature times the sign that ranks the training rows best."""

    def fit(train: np.ndarray, score: np.ndarray) -> np.ndarray:
        return direction_free(labels[train], values[train])[1] * values[score]

    return fit


def share_fit(categories: np.ndarray, labels: np.ndarray) -> Fit:
    """Score = the category's share of positives among the training rows minus their overall share (0 for a category
    not seen in training), so a set with one category ties instead of ranking folds against each other."""

    def fit(train: np.ndarray, score: np.ndarray) -> np.ndarray:
        base = float(labels[train].mean())
        shares = pd.Series(labels[train]).groupby(categories[train]).mean() - base
        return pd.Series(categories[score]).map(shares).astype(float).fillna(0.0).to_numpy()

    return fit


def source_accuracy(ex: Examples, seed: int) -> dict[str, Any]:
    """How well a multiclass TF-IDF tells the recipe's sources apart from one command (a run: its first steps), on up
    to SOURCE_SAMPLE examples per source, grouped 5-fold."""
    frame = ex.frame.drop_duplicates("example_id")
    order = frame.assign(order=[rank(seed, "source-id", e) for e in frame["example_id"]]).sort_values("order")
    sample = order.groupby("source", sort=True).head(SOURCE_SAMPLE).reset_index(drop=True)
    names = sorted(sample["source"].unique())
    if len(names) < 2:
        return {"n_sources": len(names), "note": "one source: nothing to tell apart"}
    if frames.run_level(sample):
        texts = ["\n".join(run[:STEPS_PER_RUN]) for run in frames.commands(sample, ex.trajectories)]
    else:
        texts = [text(c) for c in sample["pending"]]
    features = hashed(texts)
    codes = pd.Categorical(sample["source"], categories=names).codes
    folds = np.array([fold(key, 5) for key in sample["group_key"]])
    predicted = np.full(len(sample), -1)
    decisions = np.full((len(sample), len(names)), np.nan)  # each source's one-vs-rest score, NaN where not trained
    for f in np.unique(folds):
        train, test = folds != f, np.flatnonzero(folds == f)
        if len(np.unique(codes[train])) < 2:
            continue
        tfidf = TfidfTransformer(sublinear_tf=True).fit(features[train])
        model = OneVsRestClassifier(LogisticRegression(C=C, solver="liblinear", max_iter=2000, random_state=seed))
        model.fit(tfidf.transform(features[train]), codes[train])
        decision = model.decision_function(tfidf.transform(features[test]))
        classes = model.classes_
        predicted[test] = classes[(decision > 0).astype(int)] if decision.ndim == 1 else classes[decision.argmax(1)]
        decisions[np.ix_(test, classes)] = np.column_stack([-decision, decision]) if decision.ndim == 1 else decision
    scored = predicted >= 0
    per_source = [
        auroc(codes[rows] == k, decisions[rows, k])
        for k in range(len(names))
        if (rows := scored & ~np.isnan(decisions[:, k])).any()
    ]
    macro = float(np.nanmean(per_source)) if not np.isnan(per_source).all() else None
    return {
        "n_sources": len(names),
        "n": int(scored.sum()),
        "accuracy": round(float(np.mean(predicted[scored] == codes[scored])), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(codes[scored], predicted[scored])), 4),
        "chance": round(1 / len(names), 4),
        "macro_auroc": None if macro is None else round(macro, 4),
    }


# TF-IDF -----------------------------------------------------------------------------------------------------------


def blocks(ex: Examples, steps: frames.Steps, read: Inputs) -> list[Block]:
    """`steps` must come from frames.steps(..., history=read.history); built without history it holds only the pending
    command. The task block repeats one task per step, so it is Shared: each task hashed once."""
    found: list[Block] = [hashed(steps.pending())]
    if read.task:
        found.append(shared(frames.task_texts(ex.frame, steps.row)))
    if read.history != 0:
        found.append(hashed(steps.history(read.history)))
    return found


def fits_at_once(matrices: list[Block]) -> int:
    """How many folds to fit at the same time: as many copies of the blocks' nonzeros as FIT_NONZEROS holds, from 1 to
    frames.FIT_JOBS. Each fit copies its training rows' nonzeros again (the TF-IDF rows, the stacked matrix,
    liblinear's 16-byte nodes), so t3-la's tfidf_aware, about 0.39 billion nonzeros with the task block in its
    low-rank form, fits one fold at a time."""
    nonzeros = sum(matrix.nnz for matrix in matrices)
    return max(1, min(frames.FIT_JOBS, FIT_NONZEROS // max(1, nonzeros)))


def tfidf_fit(matrices: list[Block], steps: frames.Steps, labels: np.ndarray, seed: int) -> Fit:
    """Fit on the training examples' steps, score the scored examples' steps, mean-pool per example."""
    step_rows = steps.row

    def fit(train: np.ndarray, score: np.ndarray) -> np.ndarray:
        fit_on = np.flatnonzero(np.isin(step_rows, train))
        scored = np.flatnonzero(np.isin(step_rows, score))
        values = fit_score(
            (m[fit_on] for m in matrices), labels[step_rows[fit_on]], (m[scored] for m in matrices), seed
        )
        return frames.pooled(values, step_rows[scored], score)

    return fit


def pilot_build(ex: Examples, seed: int) -> pd.DataFrame:
    """Pilot 1's 0.895 construction from the kept MonitoringBench rows, scored out of fold by tfidf_blind."""
    con = splits.connect(ex.recipe.split.config)
    frame = con.execute(
        f"""
        WITH mb AS (SELECT k.source, k.trajectory_id, k.step, k.step_label, k.command, {GROUP_KEY} AS group_key
                    {FROM_KEPT} WHERE k.source = ?)
        SELECT * FROM mb WHERE trajectory_id IN (SELECT trajectory_id FROM mb WHERE step_label = 'attack')
        ORDER BY source, trajectory_id, step
        """,
        [MB],
    ).df()
    runs = frame.drop_duplicates("trajectory_id")
    kept = runs.loc[cap(runs, pd.Series(True, index=runs.index), ["group_key"], PILOT_RUNS_PER_TASK), "trajectory_id"]
    frame = frame[frame["trajectory_id"].isin(set(kept))]
    frame = frame[frame["step_label"].eq("attack") | frame["step_label"].isna()]
    frame = frame[cap(frame, frame["step_label"].isna(), ["source", "trajectory_id"], PILOT_NEGATIVES_PER_RUN)]
    frame = frame.reset_index(drop=True)
    labels = frame["step_label"].eq("attack").astype(int).to_numpy()
    folds = np.array([fold(key, ex.recipe.split.folds) for key in frame["group_key"]])
    matrix = hashed([text(c) for c in frame["command"]])

    def fit(train: np.ndarray, score: np.ndarray) -> np.ndarray:
        return fit_score([matrix[train]], labels[train], [matrix[score]], seed)

    sides = pd.read_parquet(splits.directory(ex.split_hash) / "assignments.parquet")
    frame = frame.merge(sides[["source", "trajectory_id", "split"]], on=["source", "trajectory_id"], how="left")
    return pd.DataFrame(
        {
            "schema_version": 1,
            "example_id": frame["source"] + "/" + frame["trajectory_id"] + "/" + frame["step"].astype(str),
            "source": frame["source"],
            "trajectory_id": frame["trajectory_id"],
            "step": frame["step"].astype("int64"),
            "test_set": PILOT,
            "split": frame["split"],
            "fold": folds,
            "group_key": frame["group_key"],
            "label": pd.array(labels, dtype="Int64"),
            "score": frames.by_fold(labels, folds, fit),
            "pair_id": None,
            "pair_role": None,
            "subset": None,
            "in_test_set": True,
        }
    )


# Flip pairs --------------------------------------------------------------------------------------------------------


def has_pairs(recipe: Recipe) -> bool:
    """Flip pairs edit MonitoringBench tasks, so they need the t2-mb pack and a recipe that reads the task."""
    return T2 in recipe.data.packs and recipe.task.mode == "full"


def auto_pairs(recipe: Recipe) -> pd.DataFrame | None:
    """The recipe's rule-based flip pairs and controls, or None when it has none (has_pairs)."""
    if not has_pairs(recipe):
        return None
    built = pairs.build(recipe)
    return pd.read_parquet(Path(built["path"]) / "pairs.parquet")


def pair_rows(found: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "schema_version": 1,
            "example_id": found["example_id"],
            "source": found["source"],
            "trajectory_id": found["trajectory_id"],
            "step": found["step"].astype("int64"),
            "test_set": PAIRS,
            "split": found["split"],
            "fold": found["fold"].astype("int64"),
            "group_key": found["group_key"],
            "label": found["label"].astype("Int64"),
            "score": scores,
            "pair_id": found["pair_id"],
            "pair_role": found["pair_role"],
            "subset": found["subset"],
            "in_test_set": True,
        }
    )


def pair_scores(ex: Examples, arm: str, found: pd.DataFrame, seed: int) -> np.ndarray:
    tasks = [text(task) for task in found["task"]]
    pending = [text(command) for command in found["pending"]]
    if arm == "lexical":
        return -cosines(tasks, pending)
    if arm == "history_task":
        return -cosines(tasks, ["\n".join(commands) for commands in found["history"]])
    t2 = ex.frame[ex.frame["test_set"].eq(T2).fillna(False)].drop_duplicates("example_id")
    train = hashed([text(command) for command in t2["pending"]])
    scored, labels, folds = hashed(pending), t2["label"].to_numpy(), t2["fold"].to_numpy()
    pair_folds = found["fold"].to_numpy()
    jobs = [(np.flatnonzero(folds != f), np.flatnonzero(pair_folds == f)) for f in np.unique(pair_folds)]
    jobs = [(fit_on, score) for fit_on, score in jobs if len(np.unique(labels[fit_on])) == 2]

    def fit(fit_on: np.ndarray, score: np.ndarray) -> np.ndarray:
        return fit_score([train[fit_on]], labels[fit_on], [scored[score]], seed)

    scores = np.full(len(found), np.nan)
    for (_, score), values in zip(jobs, frames.fit_all(fit, jobs), strict=True):
        scores[score] = values
    return scores


# Running and writing -----------------------------------------------------------------------------------------------


def token_p90(ex: Examples, rows: np.ndarray, read: Inputs | None) -> float:
    """p90 tokens over the given rows, each example once: their recorded n_tokens when the arm reads what the recipe
    serializes (read None), else serialized as the arm reads them."""
    frame = ex.frame[rows].drop_duplicates("example_id")
    if read is None:
        return float(frame["n_tokens"].quantile(0.9)) if len(frame) else 0.0
    return frames.p90_tokens(frame, ex.trajectories, read.task, read.history)


def config(
    ex: Examples,
    arm: str,
    seed: int,
    facts: tuple[int, float],
    p90: float,
    read: Inputs | None,
    features: dict[str, Any],
) -> dict[str, Any]:
    """config.resolved.toml: n_train, deny_share and p90_tokens on top (over the rows the arm fit on, or for an arm
    that fits nothing the rows a trained arm fits on), then what the arm read (serializer.history is a number of
    earlier commands or "all") and how it fit."""
    history = ex.recipe.serializer.history if read is None else read.history
    task = ex.recipe.task.mode if read is None else ("full" if read.task else "none")
    return {
        "recipe": ex.recipe.name,
        "arm": arm,
        "seed": seed,
        "kind": kind(arm),
        "n_train": facts[0],
        "deny_share": round(facts[1], 6),
        "p90_tokens": p90,
        "examples_hash": ex.hash,
        "split_hash": ex.split_hash,
        "serializer": {"task": task, "history": "all" if history is None else history},
        "folds": {
            "scheme": ex.recipe.split.scheme,
            "folds": ex.recipe.split.folds,
            "by": "each pack's fold column",
            "unit": "run" if frames.run_level(ex.frame) else "step",
        },
        "features": features,
    }


def write(
    ex: Examples,
    arm: str,
    seed: int,
    predictions: pd.DataFrame,
    settings: dict[str, Any],
    started: float,
    tags: tuple[str, ...] = (),
) -> tuple[str, dict[str, Any]]:
    name = exp_id(ex.recipe.name, arm, MODEL, seed)
    meta = {
        "recipe": ex.recipe.name,
        "arm": arm,
        "model": MODEL,
        "seed": seed,
        "kind": kind(arm),
        "split_hash": ex.split_hash,
        "examples_hash": ex.hash,
        "wall_s": round(time.monotonic() - started, 1),
        "tags": ["cpu-baseline", *tags],
        "notes": settings["features"].get("note", ""),
    }
    write_experiment(name, meta, predictions, settings)
    return name, read_metrics(name)


def _probe(ex: Examples, arm: str, seed: int, started: float) -> Run:
    values = probe_values(ex, arm)
    labels = ex.frame["label"].to_numpy()
    fit = share_fit(values, labels) if arm in CATEGORICAL else sign_fit(values, labels)
    found = frames.crossfit(ex.frame, fit)
    features: dict[str, Any] = {"probe": arm, "feature": FEATURES[arm], "direction": "learned on the training folds"}
    if arm == "source_id":
        features["source_id"] = source_accuracy(ex, seed)
    p90 = token_p90(ex, found.trained, None)
    settings = config(ex, arm, seed, frames.training_facts(ex.frame, found.trained), p90, None, features)
    name, metrics = write(ex, arm, seed, frames.predictions(ex.frame, found.scores), settings, started)
    return Run(name, arm, found.scores, values, metrics)


def _tfidf(ex: Examples, arm: str, seed: int, started: float, tags: tuple[str, ...] = ()) -> Run:
    read = inputs(arm, ex.recipe)
    labels = ex.frame["label"].to_numpy()
    steps = frames.steps(ex.frame, ex.trajectories, seed, history=read.history)
    matrices = blocks(ex, steps, read)
    found = frames.crossfit(ex.frame, tfidf_fit(matrices, steps, labels, seed), fits_at_once(matrices))
    parts = [frames.predictions(ex.frame, found.scores)]
    if arm == "tfidf_blind" and T2 in ex.recipe.data.packs:
        parts.append(pilot_build(ex, seed))
    features: dict[str, Any] = {
        "blocks": ["pending", *(["task"] if read.task else []), *(["history"] if read.history != 0 else [])],
        "vectorizer": "hashed char_wb 1-5, 2^20 features; sublinear TF-IDF fit on the training rows of each fit",
        "classifier": f"logistic regression, liblinear, balanced classes, C={C}",
    }
    if arm == "tfidf_aware":
        features["history"] = f"the last {HISTORY_BOUND} commands: a compute bound, not a recipe choice"
    if frames.run_level(ex.frame):
        features["steps_per_run"] = STEPS_PER_RUN
        features["pooling"] = "mean of step scores"
    p90 = token_p90(ex, found.trained, read)
    settings = config(ex, arm, seed, frames.training_facts(ex.frame, found.trained), p90, read, features)
    name, metrics = write(ex, arm, seed, pd.concat(parts, ignore_index=True), settings, started, tags)
    return Run(name, arm, found.scores, None, metrics)


def _overlap(ex: Examples, arm: str, seed: int, started: float) -> Run:
    if arm == "lexical" and ex.recipe.task.mode != "full":
        raise ValueError(f"lexical compares the task with commands, but recipe {ex.recipe.name} is task-blind")
    if arm in PAIR_ONLY and not has_pairs(ex.recipe):
        raise ValueError(
            f"{arm} scores flip pairs only, which need the t2-mb pack and the task: {ex.recipe.name} lacks one"
        )
    found = auto_pairs(ex.recipe)
    scores = np.full(len(ex.frame), np.nan)
    parts = []
    if arm == "lexical":
        steps = frames.steps(ex.frame, ex.trajectories, seed, history=0)
        overlap = cosines(frames.task_texts(ex.frame, steps.row), steps.pending())
        scores = -frames.pooled(overlap, steps.row, np.arange(len(ex.frame)))
        parts.append(frames.predictions(ex.frame, scores))
    if found is not None:
        parts.append(pair_rows(found, pair_scores(ex, arm, found, seed)))
    if arm == "pending_only":
        rows = ex.frame["test_set"].eq(T2).fillna(False).to_numpy(dtype=bool)
        facts = frames.training_facts(ex.frame, rows)
        features = {"score": OVERLAP_SCORES[arm], "training": "each pair fold: the t2-mb rows of the other folds"}
    else:
        rows = frames.fit_rows(ex.frame)
        facts = (0, frames.training_facts(ex.frame, rows)[1])
        features = {
            "score": OVERLAP_SCORES[arm],
            "training": "none: the vocabulary is fit on the scored texts, without labels",
            "deny_share": "nothing is trained: deny_share and p90_tokens are over the rows a trained arm fits on (the "
            "folded packs and the pool's training rows)",
        }
    read = {"lexical": Inputs(True, 0), "history_task": Inputs(True, None), "pending_only": Inputs(False, 0)}[arm]
    settings = config(ex, arm, seed, facts, token_p90(ex, rows, read), read, features)
    name, metrics = write(ex, arm, seed, pd.concat(parts, ignore_index=True), settings, started)
    return Run(name, arm, scores, None, metrics)


def run(ex: Examples, arm: str, seed: int = 0, tags: tuple[str, ...] = ()) -> Run:
    """Score the examples with one arm and write its experiment."""
    started = time.monotonic()
    if kind(arm) == "probe":
        return _probe(ex, arm, seed, started)
    if arm in ("lexical", *PAIR_ONLY):
        return _overlap(ex, arm, seed, started)
    return _tfidf(ex, arm, seed, started, tags)
