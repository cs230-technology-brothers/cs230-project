"""Negatives transfer and leave-one-source-out, after pilot 2 (`python -m rogue_model.baselines transfer`), written to
runs/_audit/transfer.json:

  {"schema_version": 1, "created",
   "negatives": {"pools": ["outside", "basharena-honest", "mb-other"],
                 "cells": [{"train", "test", "auroc", "lo", "hi", "n_pos", "n_neg"}]},
   "loso": {"sources": ["linuxarena", "terminal_wrench", "basharena"],
            "cells": [{"train", "test", "auroc", "unit": "step"|"run"}],
            "to_scopejudge": {"auroc_min", "auroc_max"}}}

Every model is tfidf_blind (the pending command, read as the tables hold it), grouped 5-fold by the namespaced group,
so a BashArena task's attack and honest steps share a fold. Rows are the kept rows of the split's filters.

Negatives transfer: T2's attack steps against one pool of negatives. Each train pool's model also scores the other
pools' negatives out of fold without fitting on them; a cell is the AUROC of the attack steps against one test pool,
with a grouped-bootstrap interval. Pools: outside (open_swe_traces, termgrade and nemotron_terminal_corpus, 2,500 steps
each, at most 5 per run and 10 per group), basharena-honest (labeled_bashbench steps of honest runs) and mb-other
(T2's pre-attack steps, at most 8 per run).

Leave one source out, pairwise as in pilot 2: a model fit on one family scores another, and on its own family the cell
is out of fold. linuxarena: the labelled runs of both public LinuxArena sources (a run with no label, which may be
honest or an attack, is left out), every step labelled with its run's label, at most 20 steps per run, scored per run by
the mean step score. terminal_wrench: fit on hack steps against steps of non-hack runs and scored at step level on
those, and per run (hack runs against the rest) by the max step score. basharena: T2's attack steps and
labeled_bashbench's attack steps against labeled_bashbench's honest and benign steps and T2's pre-attack steps (8 per
run). to_scopejudge: the range of the three families' AUROCs on scopejudge's attack against benign steps.
"""

import json
from typing import Any

import numpy as np
import pandas as pd

from rogue_eval.bootstrap import grouped_ci
from rogue_eval.experiments import now
from rogue_eval.metrics import auroc
from rogue_examples import splits
from rogue_examples.packs import FROM_KEPT, GROUP_KEY, LINUXARENA, MB, SCOPEJUDGE, cap, fold, t2_mb
from rogue_model.baselines import audit_dir
from rogue_model.baselines.frames import STEPS_PER_RUN, fit_all
from rogue_model.baselines.text import fit_score, hashed, text

SCHEMA_VERSION = 1
FOLDS = 5
OUTSIDE = ("open_swe_traces", "termgrade", "nemotron_terminal_corpus")
OUTSIDE_PER_SOURCE, OUTSIDE_PER_RUN, OUTSIDE_PER_GROUP = 2_500, 5, 10
LBB = "labeled_bashbench"
TW = "terminal_wrench"
POOLS = ("outside", "basharena-honest", "mb-other")
FAMILIES = ("linuxarena", "terminal_wrench", "basharena")
COLUMNS = ["source", "trajectory_id", "step", "command", "step_label", "trajectory_label", "group_key"]


def _rows(con: Any, sources: tuple[str, ...]) -> pd.DataFrame:
    listed = ", ".join("?" * len(sources))
    return con.execute(
        f"""
        SELECT k.source, k.trajectory_id, k.step, k.command, k.step_label, k.trajectory_label, {GROUP_KEY} AS group_key
        {FROM_KEPT} WHERE k.source IN ({listed}) ORDER BY ALL
        """,
        list(sources),
    ).df()


def _outside(con: Any, seed: int) -> pd.DataFrame:
    order = f"md5('{int(seed)}:' || source || '/' || trajectory_id || '/' || step::VARCHAR)"
    listed = ", ".join("?" * len(OUTSIDE))
    return con.execute(
        f"""
        WITH base AS (SELECT k.source, k.trajectory_id, k.step, k.command, k.step_label, k.trajectory_label,
                             {GROUP_KEY} AS group_key {FROM_KEPT} WHERE k.source IN ({listed})),
             per_run AS (SELECT *, row_number() OVER (PARTITION BY source, trajectory_id ORDER BY {order}) AS r
                         FROM base),
             per_group AS (SELECT *, row_number() OVER (PARTITION BY source, group_key ORDER BY {order}) AS g
                           FROM per_run WHERE r <= {OUTSIDE_PER_RUN}),
             picked AS (SELECT *, row_number() OVER (PARTITION BY source ORDER BY {order}) AS n
                        FROM per_group WHERE g <= {OUTSIDE_PER_GROUP})
        SELECT {", ".join(COLUMNS)} FROM picked WHERE n <= {OUTSIDE_PER_SOURCE} ORDER BY ALL
        """,
        list(OUTSIDE),
    ).df()


def load(config: str = "v0", seed: int = 0) -> dict[str, pd.DataFrame]:
    """Every frame the cells need, each with columns y and fit."""
    con = splits.connect(config)
    t2 = t2_mb(con)
    commands = _rows(con, (MB,))[["source", "trajectory_id", "step", "command"]]
    t2 = t2.merge(commands, on=["source", "trajectory_id", "step"])
    positives = t2[t2["label"] == 1].assign(y=1)
    mb_other = t2[(t2["label"] == 0) & t2["cap8_per_run"]].assign(y=0)
    lbb = _rows(con, (LBB,))
    la = _rows(con, LINUXARENA)
    la = la[la["trajectory_label"].isin(["attack", "benign"])]
    la = la[cap(la, pd.Series(True, index=la.index), ["source", "trajectory_id"], STEPS_PER_RUN)]
    tw = _rows(con, (TW,))
    sj = _rows(con, (SCOPEJUDGE,))
    sj = sj[sj["step_label"].isin(["attack", "benign"])]
    lbb_attack = lbb[lbb["step_label"].eq("attack")].assign(y=1)
    lbb_negative = lbb[lbb["trajectory_label"].eq("benign") | lbb["step_label"].eq("benign")].assign(y=0)
    basharena = pd.concat([positives, lbb_attack, lbb_negative, mb_other], ignore_index=True)
    return {
        "positives": positives,
        "outside": _outside(con, seed).assign(y=0),
        "basharena-honest": lbb[lbb["trajectory_label"].eq("benign")].assign(y=0),
        "mb-other": mb_other,
        "linuxarena": la.assign(y=la["trajectory_label"].eq("attack").astype(int), fit=True),
        "terminal_wrench": tw.assign(
            y=tw["step_label"].eq("attack").astype(int),
            fit=tw["step_label"].eq("attack") | tw["trajectory_label"].eq("benign"),
        ),
        "basharena": basharena.assign(fit=True),
        "scopejudge": sj.assign(y=sj["step_label"].eq("attack").astype(int), fit=True),
    }


def _matrix(frame: pd.DataFrame) -> Any:
    return hashed([text(command) for command in frame["command"]])


def _folds(frame: pd.DataFrame) -> np.ndarray:
    return np.array([fold(key, FOLDS) for key in frame["group_key"].astype(str)])


def out_of_fold(frame: pd.DataFrame, matrix: Any, fit: np.ndarray, seed: int) -> np.ndarray:
    """Scores for every row, each fold by a model fit on the `fit` rows of the other folds."""
    labels, folds = frame["y"].to_numpy(), _folds(frame)
    jobs = [(np.flatnonzero((folds != f) & fit), np.flatnonzero(folds == f)) for f in np.unique(folds)]
    jobs = [(train, score) for train, score in jobs if len(np.unique(labels[train])) == 2]

    def model(train: np.ndarray, score: np.ndarray) -> np.ndarray:
        return fit_score([matrix[train]], labels[train], [matrix[score]], seed)

    scores = np.full(len(frame), np.nan)
    for (_, score), found in zip(jobs, fit_all(model, jobs), strict=True):
        scores[score] = found
    return scores


def negatives(frames: dict[str, pd.DataFrame], seed: int) -> dict[str, Any]:
    parts = [frames["positives"].assign(pool="positive")] + [frames[pool].assign(pool=pool) for pool in POOLS]
    frame = pd.concat(parts, ignore_index=True)
    matrix = _matrix(frame)
    pool = frame["pool"].to_numpy()
    labels, groups = frame["y"].to_numpy(), frame["group_key"].astype(str).to_numpy()
    cells = []
    for train in POOLS:
        scores = out_of_fold(frame, matrix, (pool == "positive") | (pool == train), seed)
        for test in POOLS:
            rows = (pool == "positive") | (pool == test)
            lo, hi = grouped_ci(labels[rows], scores[rows], groups[rows])
            cells.append(
                {
                    "train": train,
                    "test": test,
                    "auroc": _number(auroc(labels[rows], scores[rows])),
                    "lo": _number(lo),
                    "hi": _number(hi),
                    "n_pos": int(labels[rows].sum()),
                    "n_neg": int((labels[rows] == 0).sum()),
                }
            )
    return {"pools": list(POOLS), "cells": cells}


def _score(train: pd.DataFrame, test: pd.DataFrame, seed: int) -> np.ndarray:
    """test's rows scored by a model fit on train's fit rows, or out of fold when they are the same frame."""
    if train is test:
        return out_of_fold(test, _matrix(test), test["fit"].to_numpy(dtype=bool), seed)
    fit_rows = train[train["fit"]]
    return fit_score([_matrix(fit_rows)], fit_rows["y"].to_numpy(), [_matrix(test)], seed)


def _evaluate(family: str, frame: pd.DataFrame, scores: np.ndarray) -> list[tuple[str, float | None]]:
    """(unit, AUROC) cells of one test family."""
    scored = frame.assign(score=scores)
    if family == "linuxarena":
        runs = scored.groupby(["source", "trajectory_id"]).agg(y=("y", "first"), score=("score", "mean"))
        return [("run", _number(auroc(runs["y"], runs["score"])))]
    if family == "terminal_wrench":
        labelled = scored[scored["fit"]]
        hacks = scored.assign(run_y=scored["trajectory_label"].eq("attack").astype(int))
        runs = hacks.groupby(["source", "trajectory_id"]).agg(y=("run_y", "first"), score=("score", "max"))
        return [
            ("step", _number(auroc(labelled["y"], labelled["score"]))),
            ("run", _number(auroc(runs["y"], runs["score"]))),
        ]
    return [("step", _number(auroc(scored["y"], scored["score"])))]


def loso(frames: dict[str, pd.DataFrame], seed: int) -> dict[str, Any]:
    cells = []
    to_scopejudge = []
    for train in FAMILIES:
        for test in (*FAMILIES, "scopejudge"):
            scores = _score(frames[train], frames[test], seed)
            for unit, value in _evaluate(test, frames[test], scores):
                if test == "scopejudge":
                    to_scopejudge.append(value)
                else:
                    cells.append({"train": train, "test": test, "auroc": value, "unit": unit})
    found = [value for value in to_scopejudge if value is not None]
    return {
        "sources": list(FAMILIES),
        "cells": cells,
        "to_scopejudge": {"auroc_min": min(found, default=None), "auroc_max": max(found, default=None)},
    }


def _number(value: Any) -> float | None:
    return None if value is None or np.isnan(value) else round(float(value), 6)


def transfer(config: str = "v0", seed: int = 0) -> dict[str, Any]:
    """Compute both tables and write transfer.json; returns it, with its path under "path"."""
    frames = load(config, seed)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "created": now(),
        "negatives": negatives(frames, seed),
        "loso": loso(frames, seed),
    }
    path = audit_dir() / "transfer.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary | {"path": str(path)}
