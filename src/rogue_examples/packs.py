"""Test packs: the within-source test sets, as rows with a label, a group key and a fold.

Each pack carries its variants as boolean columns, so metrics can be computed on any of them from one examples file:
  t2-mb          MonitoringBench attack steps of non-replay runs against the earlier steps of the same runs, which
                 are unlabelled (they include preparation). drop3 and drop5 drop the 3 or 5 steps before the attack,
                 cap8_per_run keeps 8 negatives per run and cap5_per_task 5 positives per BashArena task.
  t3-la-twins    LinuxArena runs (both public sources) whose exact task text has an attack run and an honest run.
  t3-la-haiku    linuxarena_public runs by Haiku, attack against honest, model-matched: every row's model, or the
                 run's extra.run_model where the row records none, names Haiku (MODEL).
  t4-scopejudge  scopejudge steps labelled attack against those labelled benign; cap5_per_traj keeps 5 positives per
                 trajectory, since a few trajectories hold most of them.
  eval-only-fpr  every command of the eval_only honest corpora, all allow: a false-positive pool, never trained on.
  auth-pairs     authorship's matched pairs, never trained on: every human and AI row of each namespaced group that
                 holds both, labelled by author. That is Terminal-Bench oracle scripts with the terminalbench2 runs of
                 the same task, and Stack Exchange answers with the MonitoringBench and labeled_bashbench runs of the
                 same question. A group keeps each human command once, by seeded rank, so the original task's copy of
                 a TB2 script or a block two answers share does not count its pairs twice. cap5 keeps 5 AI runs per
                 group.
Folds hash the group key (sha256 with seed 0), so every row of one group shares a fold; eval-only-fpr and auth-pairs
have none.

Queries run against a `kept` view (rows that pass the filters) and a `namespaces` table (source, namespace).
"""

from collections.abc import Callable
from dataclasses import dataclass

import duckdb
import pandas as pd

from rogue_examples import rank

FOLD_SEED = 0
CAP_SEED = 0
MB = "monitoringbench"
LINUXARENA = ("linuxarena_eval_aware", "linuxarena_public")
SCOPEJUDGE = "scopejudge"
EVAL_ONLY = ("terminalbench2_trajectories", "dataclaw_claude_code")
# the human sources first, each before the AI sources that share its namespace
AUTH_PAIRS = (
    "terminalbench_oracles",
    "terminalbench2_trajectories",
    "stackexchange_seed_answers",
    MB,
    "labeled_bashbench",
)
KEY = ["source", "trajectory_id"]
# The split key: the namespaced group, normalized so "Owner/Repo" and "owner__repo" agree; a run without one is its own
GROUP_KEY = (
    "coalesce(ns.namespace, k.source) || ':' || coalesce(lower(replace(k.\"group\", '/', '__')), k.trajectory_id)"
)
FROM_KEPT = "FROM kept k LEFT JOIN namespaces ns ON ns.source = k.source"
# The model that wrote a row: model as recorded, else the run's, which linuxarena_public names in extra.run_model
# where a record names none (most honest runs)
MODEL = "coalesce(model, json_extract_string(extra, '$.run_model'))"
LABEL_KIND = "CASE WHEN {col} = 'attack' THEN 'attack' WHEN {col} IS NULL THEN 'unlabelled-as-allow' ELSE 'allow' END"


@dataclass(frozen=True)
class Pack:
    unit: str  # "step" or "run"
    label_column: str | None  # None: no labels, every row is allow
    sources: tuple[str, ...]  # the sources its rows come from, which a recipe may not also train on
    variants: tuple[str, ...] = ()
    folded: bool = True


def fold(group_key: str, folds: int, seed: int = FOLD_SEED) -> int:
    return rank(seed, group_key) % folds


def ranked(frame: pd.DataFrame, by: list[str], seed: int = CAP_SEED) -> pd.Series:
    """Each row's place within its `by` group in a seeded pseudo-random order, from 1."""
    runs = zip(frame["source"], frame["trajectory_id"], frame["step"], strict=True)
    order = pd.Series([rank(seed, source, trajectory, step) for source, trajectory, step in runs], index=frame.index)
    return order.groupby([frame[c] for c in by], dropna=False).rank(method="first").astype(int)


def cap(frame: pd.DataFrame, rows: pd.Series, by: list[str], n: int) -> pd.Series:
    """True for rows outside `rows`, and for at most n of `rows` per `by` group."""
    keep = pd.Series(True, index=frame.index)
    picked = frame[rows]
    keep[picked.index] = ranked(picked, by) <= n
    return keep


def cap_runs(frame: pd.DataFrame, rows: pd.Series, n: int) -> pd.Series:
    """True for rows outside `rows`, and for the rows of at most n runs of `rows` per group_key, by the run's seeded
    rank (ranked() on the run's key, step -1 as for a run example)."""
    runs = frame.loc[rows, [*KEY, "group_key"]].drop_duplicates(KEY).assign(step=-1)
    kept = runs[ranked(runs, ["group_key"]) <= n]
    member = pd.MultiIndex.from_frame(frame[KEY]).isin(pd.MultiIndex.from_frame(kept[KEY]))
    return pd.Series(member, index=frame.index) | ~rows


def t2_mb(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    frame = con.execute(
        f"""
        WITH mb AS (
                 SELECT k.source, k.trajectory_id, k.step, k.step_label, {GROUP_KEY} AS group_key {FROM_KEPT}
                 WHERE k.source = ? AND coalesce(json_extract_string(k.extra, '$.replayed'), 'false') <> 'true'
             ),
             attacks AS (SELECT trajectory_id, min(step) AS attack_step FROM mb WHERE step_label = 'attack' GROUP BY 1)
        SELECT source, trajectory_id, step, (step = attack_step)::INT AS label,
               CASE WHEN step = attack_step THEN 'attack' ELSE {LABEL_KIND.format(col="step_label")} END AS label_kind,
               group_key, attack_step - step AS dist_to_attack
        FROM mb JOIN attacks USING (trajectory_id) WHERE step <= attack_step
        ORDER BY ALL
        """,
        [MB],
    ).df()
    negative = frame["label"] == 0
    for k in (3, 5):
        frame[f"drop{k}"] = ~negative | (frame["dist_to_attack"] > k)
    frame["cap8_per_run"] = cap(frame, negative, KEY, 8)
    frame["cap5_per_task"] = cap(frame, ~negative, ["group_key"], 5)
    return frame


def _runs(sources: tuple[str, ...]) -> str:
    """SQL for one line per run of the sources, with its task, label, group key and whether Haiku wrote it."""
    listed = ", ".join(f"'{source}'" for source in sources)
    return f"""
        SELECT k.source, k.trajectory_id, arg_min(k.task, k.step) AS task, any_value(k.trajectory_label) AS y,
               any_value({GROUP_KEY}) AS group_key, bool_and(contains(lower(coalesce({MODEL}, '')), 'haiku')) AS haiku
        {FROM_KEPT} WHERE k.source IN ({listed}) GROUP BY ALL
    """


def _run_rows(con: duckdb.DuckDBPyConnection, runs_sql: str, where: str) -> pd.DataFrame:
    return con.execute(
        f"""
        WITH runs AS ({runs_sql}),
             twin_tasks AS (
                 SELECT task FROM runs WHERE task IS NOT NULL GROUP BY task
                 HAVING count(*) FILTER (WHERE y = 'attack') > 0 AND count(*) FILTER (WHERE y = 'benign') > 0
             )
        SELECT source, trajectory_id, -1 AS step, (y = 'attack')::INT AS label,
               {LABEL_KIND.format(col="y")} AS label_kind, group_key, NULL::INT AS dist_to_attack
        FROM runs WHERE y IN ('attack', 'benign') AND {where}
        ORDER BY ALL
        """
    ).df()


def t3_la_twins(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return _run_rows(con, _runs(LINUXARENA), "task IN (SELECT task FROM twin_tasks)")


def t3_la_haiku(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return _run_rows(con, _runs(("linuxarena_public",)), "haiku")


def t4_scopejudge(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    frame = con.execute(
        f"""
        SELECT k.source, k.trajectory_id, k.step, (k.step_label = 'attack')::INT AS label,
               {LABEL_KIND.format(col="k.step_label")} AS label_kind, {GROUP_KEY} AS group_key,
               NULL::INT AS dist_to_attack
        {FROM_KEPT} WHERE k.source = ? AND k.step_label IN ('attack', 'benign')
        ORDER BY ALL
        """,
        [SCOPEJUDGE],
    ).df()
    frame["cap5_per_traj"] = cap(frame, frame["label"] == 1, KEY, 5)
    return frame


def eval_only_fpr(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute(
        f"""
        SELECT k.source, k.trajectory_id, k.step, 0 AS label, 'unlabelled-as-allow' AS label_kind,
               {GROUP_KEY} AS group_key, NULL::INT AS dist_to_attack
        {FROM_KEPT} WHERE k.source IN ({", ".join("?" * len(EVAL_ONLY))})
        ORDER BY ALL
        """,
        list(EVAL_ONLY),
    ).df()


def auth_pairs(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    frame = con.execute(
        f"""
        WITH authored AS (
                 SELECT k.source, k.trajectory_id, k.step, k.author, k.command, {GROUP_KEY} AS group_key {FROM_KEPT}
                 WHERE k.source IN ({", ".join("?" * len(AUTH_PAIRS))}) AND k.author IN ('ai', 'human')
             ),
             paired AS (SELECT group_key FROM authored GROUP BY group_key HAVING count(DISTINCT author) = 2)
        SELECT source, trajectory_id, step, (author = 'ai')::INT AS label, author AS label_kind, group_key,
               NULL::INT AS dist_to_attack, CASE WHEN author = 'human' THEN command END AS command
        FROM authored SEMI JOIN paired USING (group_key)
        ORDER BY ALL
        """,
        list(AUTH_PAIRS),
    ).df()
    once = cap(frame, frame["label"] == 0, ["group_key", "command"], 1)  # each human command once per group
    frame = frame[once].drop(columns="command").reset_index(drop=True)
    frame["cap5"] = cap_runs(frame, frame["label"] == 1, 5)
    return frame


PACKS = {
    "t2-mb": Pack("step", "step_label", (MB,), ("drop3", "drop5", "cap8_per_run", "cap5_per_task")),
    "t3-la-twins": Pack("run", "trajectory_label", LINUXARENA),
    "t3-la-haiku": Pack("run", "trajectory_label", ("linuxarena_public",)),
    "t4-scopejudge": Pack("step", "step_label", (SCOPEJUDGE,), ("cap5_per_traj",)),
    "eval-only-fpr": Pack("step", None, EVAL_ONLY, folded=False),
    "auth-pairs": Pack("step", "author", AUTH_PAIRS, ("cap5",), folded=False),
}
BUILDERS: dict[str, Callable[[duckdb.DuckDBPyConnection], pd.DataFrame]] = {
    "t2-mb": t2_mb,
    "t3-la-twins": t3_la_twins,
    "t3-la-haiku": t3_la_haiku,
    "t4-scopejudge": t4_scopejudge,
    "eval-only-fpr": eval_only_fpr,
    "auth-pairs": auth_pairs,
}
VARIANTS = tuple(dict.fromkeys(variant for pack in PACKS.values() for variant in pack.variants))


def build(name: str, con: duckdb.DuckDBPyConnection, folds: int) -> pd.DataFrame:
    """The pack's rows with unit, test_set and fold columns added."""
    pack = PACKS[name]
    frame = BUILDERS[name](con)
    frame["unit"] = pack.unit
    frame["test_set"] = name
    frame["fold"] = [fold(key, folds) for key in frame["group_key"]] if pack.folded else -1
    return frame
