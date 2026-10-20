"""A recipe's examples, serialized exactly as the model reads them: data/examples/<hash>/{examples.parquet,
trajectories.parquet, stats.json}.

One row per example and test set (a run in two packs appears once in each), with example_id
"<source>/<trajectory_id>/<step>", or "<source>/<trajectory_id>" for run units (step -1). Test-pack rows keep their
pack name in test_set; rows from the recipe's training sources (the pool) have test_set null in train and "dev" or
"test" otherwise. A pool row whose split component holds a pack row is dropped, so nothing trained on shares a key with
a pack. Pack folds hash the group key; pool folds hash the split component, since the task and command keys join
groups. Labels: 1 is the positive (attack, or ai under authorship); label_kind says whether a 0 was labelled ("allow",
"human") or is an unlabelled row the recipe declared allow ("unlabelled-as-allow"). stratum is the row's
balance.by dimensions (rogue_examples.strata), empty when the recipe names none.

A recipe's [balance] then selects among the pool's train rows, and only those: cap_per_run, dedup, match, then
cap_per_source and rematch in rounds until a round drops no row (balanced()), each step keeping rows by packs.ranked's
seeded sha256 rank of the row key.

`task` and `pending` are stored verbatim and whole; `task` is null under the task-blind mode and `pending` null for a
run. The commands themselves live once in trajectories.parquet: one row per (source, trajectory_id) an example names,
with `steps` and `commands` holding every kept row of the trajectory in step order, verbatim. trajectories(),
history() and commands_of() read it back: a step's history is the commands whose step is below its own, a run's is
every command. history_len is that count, before any recipe limit on the history shown; n_tokens is serialize()'s
count of the full text (for a run, the longest step: serialize.steps() gives the per-step texts whose scores are
mean-pooled).

stats.json: counts per source, split and label; filter counts; one-class sources; token median, p90 and max; the pool
rows dropped for sharing a component with a pack; and per test set ("train" for the pool's train rows): counts per
variant and fold, the source-only AUROC (what a classifier that knows only the source scores, from the counts),
tokens, and coverage: history available at positive steps and task length. With a [balance]: "balance" (by, mode,
ratio, each step's kept and dropped rows per class, a repeated step with its round, and the rows per stratum, side and
class) and "stratum_only_auroc", computed like the source-only AUROC but keyed by stratum, of the pool before
balancing and of its train rows after; both are null for a recipe without one.
"""

import time
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable
from itertools import groupby
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rogue_examples import digest, filters, lab_dir, packs, rank, splits, strata, write_json
from rogue_examples.packs import FROM_KEPT, GROUP_KEY, PACKS, VARIANTS, fold
from rogue_examples.recipe import NEGATIVES, Balance, Recipe, to_dict
from rogue_examples.serialize import serialize, steps, target

# bump when the examples layout changes, so old folders are not mistaken for current ones; left at 3 when stratum and
# cap5 were added, so no recipe's hash moved (a folder built before them lacks those columns until it is rebuilt)
FORMAT = 3
KEY = ["source", "trajectory_id"]
COLUMNS = [
    "example_id",
    "source",
    "trajectory_id",
    "step",
    "unit",
    "label",
    "label_kind",
    "group_key",
    "stratum",
    "split",
    "fold",
    "test_set",
    "task",
    "pending",
    "n_tokens",
    "history_len",
    "dist_to_attack",
    "pair_id",
    "pair_role",
    "subset",
    *VARIANTS,
]
STEP_BUCKETS = [0, 4, 8, 16, 32]  # first step of each bucket (0-3, 4-7, 8-15, 16-31, 32+), for step-matched negatives
HISTORY_AT = (4, 8, 16, 32)


def directory(hash: str) -> Path:
    return lab_dir() / "examples" / hash


def examples_hash(recipe: Recipe, split_hash: str) -> str:
    """The hash of the recipe, split and format, and for a recipe with a [balance] the strata config its rows depend
    on."""
    value = {"recipe": to_dict(recipe), "split": split_hash, "format": FORMAT}
    if recipe.balance != Balance():
        value["strata"] = strata.load_config()
    return digest(value)


def trajectories(folder: Path) -> pd.DataFrame:
    """The folder's trajectories.parquet indexed by (source, trajectory_id): `steps` and `commands`, every kept row of
    the trajectory in step order."""
    return pd.read_parquet(folder / "trajectories.parquet").set_index(KEY)


def history(trajectory: pd.Series, step: int) -> list[str]:
    """The trajectory's kept commands whose step is below `step`, oldest first: a step example's history."""
    return list(trajectory["commands"][: bisect_left(trajectory["steps"], step)])


def commands_of(trajectory: pd.Series) -> list[str]:
    """Every kept command of the trajectory in step order: what a run example reads."""
    return list(trajectory["commands"])


def _kinds(positive: str) -> tuple[str, str]:
    """label_kind for a positive and for a labelled negative."""
    return ("attack", "allow") if positive == "attack" else (positive, NEGATIVES[positive])


def _pool(recipe: Recipe, con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Rows of the training sources: their labelled rows, and every row of the benign sources (unlabelled as allow)."""
    column, positive = f'k."{recipe.label.column}"', recipe.label.positive
    negative = NEGATIVES[positive]
    yes, no = _kinds(positive)
    parts = []
    for sources, labelled in ((recipe.data.train_sources, True), (recipe.data.benign_sources, False)):
        if not sources:
            continue
        where = f"k.source IN ({', '.join('?' * len(sources))})" + (f" AND {column} IN (?, ?)" if labelled else "")
        kind = f"CASE WHEN {column} = ? THEN ? WHEN {column} IS NULL THEN 'unlabelled-as-allow' ELSE ? END"
        params = [positive, positive, yes, no, *sources, *((positive, negative) if labelled else ())]
        if recipe.label.unit == "step":
            sql = f"""
                SELECT k.source, k.trajectory_id, k.step, coalesce(({column} = ?)::INT, 0) AS label,
                       {kind} AS label_kind, {GROUP_KEY} AS group_key, NULL::INT AS dist_to_attack
                {FROM_KEPT} WHERE {where}
            """
        else:
            sql = f"""
                SELECT source, trajectory_id, -1 AS step, coalesce((y = ?)::INT, 0) AS label,
                       {kind.replace(column, "y")} AS label_kind, group_key, NULL::INT AS dist_to_attack
                FROM (SELECT k.source, k.trajectory_id, any_value({column}) AS y, any_value({GROUP_KEY}) AS group_key
                      {FROM_KEPT} WHERE {where} GROUP BY ALL)
            """
        parts.append(con.execute(sql, params).df())
    if not parts:
        return pd.DataFrame()
    frame = pd.concat(parts, ignore_index=True).drop_duplicates([*KEY, "step"])
    return frame.assign(unit=recipe.label.unit, test_set=None, fold=-1)  # build() folds the pool by split component


def _step_matched(frame: pd.DataFrame) -> pd.Series:
    """Negatives kept so their spread over step buckets matches the positives', as many as that allows."""
    bucket = np.searchsorted(STEP_BUCKETS, frame["step"].to_numpy(), side="right") - 1
    positive = frame["label"].to_numpy() == 1
    wanted, available, n_pos = Counter(bucket[positive]), Counter(bucket[~positive]), int(positive.sum())
    total = min(available[b] * n_pos // n for b, n in wanted.items())
    quota = np.array([total * wanted[b] // n_pos for b in bucket])
    negatives = frame[~positive].assign(bucket=bucket[~positive])
    keep = pd.Series(positive, index=frame.index)
    keep[negatives.index] = packs.ranked(negatives, ["bucket"]).to_numpy() <= quota[~positive]
    return keep


def _negatives(recipe: Recipe, frame: pd.DataFrame) -> pd.DataFrame:
    """The recipe's choice of MonitoringBench pre-attack negatives, then its cap on negatives per run."""
    negatives = recipe.negatives
    t2 = frame["test_set"] == "t2-mb"
    if t2.any() and negatives.mb_pre_attack == "drop_k":
        frame = frame[~t2 | (frame["label"] == 1) | (frame["dist_to_attack"] > negatives.drop_k)]
    elif t2.any() and negatives.mb_pre_attack == "step_matched":
        frame = frame[~t2 | _step_matched(frame[t2]).reindex(frame.index, fill_value=True)]
    elif t2.any() and negatives.mb_pre_attack == "audited":
        raise ValueError("mb_pre_attack = 'audited' needs the 200-step pre-attack audit, which has no marks yet")
    if negatives.cap_per_run:
        capped = (frame["label"] == 0) & (frame["unit"] == "step") & (frame["test_set"] != "eval-only-fpr")
        frame = frame[packs.cap(frame, capped, ["test_set", *KEY], negatives.cap_per_run)]
    return frame


def source_cap(counts: list[int], share: float) -> int:
    """The most rows each source of a class keeps under cap_per_source: the largest cap at which no source holds more
    than `share` of the class's capped rows. k sources cannot hold less than 1/k each, so the bound is the larger of
    the share and 1/k: a class held by one source keeps every row, and sources too few for the share are evened to
    the smallest one's count."""
    bound = max(share, 1 / len(counts))
    low, high = 0, max(counts)
    while low < high:  # a cap passes while it is at most bound x the capped total, which only holds up to some cap
        middle = (low + high + 1) // 2
        if middle <= bound * sum(min(n, middle) for n in counts) + 1e-9:
            low = middle
        else:
            high = middle - 1
    return low


def _cap_per_run(rows: pd.DataFrame, balance: Balance) -> pd.Series:
    return packs.ranked(rows, KEY) <= balance.cap_per_run


def _dedup(rows: pd.DataFrame, balance: Balance) -> pd.Series:
    return packs.ranked(rows, ["label", "command"]) == 1


def _cap_per_source(rows: pd.DataFrame, balance: Balance) -> pd.Series:
    caps = {
        label: source_cap(group["source"].value_counts().tolist(), balance.cap_per_source)
        for label, group in rows.groupby("label")
    }
    return packs.ranked(rows, ["label", "source"]) <= rows["label"].map(caps)


def _match(rows: pd.DataFrame, balance: Balance) -> pd.Series:
    """Per stratum, at most ratio x the minority class's count of each class: the minority whole (ratio >= 1), and
    nothing of a stratum holding one class."""
    counts = pd.crosstab(rows["stratum"], rows["label"]).reindex(columns=[0, 1], fill_value=0)
    limit = np.floor(balance.ratio * counts.min(axis=1) + 1e-9).astype(int)
    return packs.ranked(rows, ["stratum", "label"]) <= rows["stratum"].map(limit)


STEPS: dict[str, Callable[[pd.DataFrame, Balance], pd.Series]] = {
    "cap_per_run": _cap_per_run,
    "dedup": _dedup,
    "match": _match,
    "cap_per_source": _cap_per_source,
    "rematch": _match,
}
REPEATED = ("cap_per_source", "rematch")  # the steps a round runs, when rematch is on
ROUNDS = 50  # the most rounds balanced() runs: every round but the last drops a row, so they end; this bounds them


def _steps(balance: Balance) -> list[str]:
    """The steps a [balance] applies, in STEPS order: mode cap the caps that are on; mode match those too, with match
    before the source cap and, when the cap is on, rematch after it, the two repeated in rounds (balanced())."""
    match = balance.mode == "match"
    on = {
        "cap_per_run": balance.cap_per_run > 0,
        "dedup": balance.dedup == "command",
        "match": match,
        "cap_per_source": balance.cap_per_source > 0,
        "rematch": match and balance.cap_per_source > 0,
    }
    return [] if balance.mode == "none" else [name for name in STEPS if on[name]]


def _per_class(rows: pd.DataFrame, classes: dict[int, str]) -> dict[str, int]:
    return {classes[label]: int((rows["label"] == label).sum()) for label in (1, 0)}


def balanced(rows: pd.DataFrame, balance: Balance, classes: dict[int, str]) -> tuple[pd.Series, list[dict[str, Any]]]:
    """Which rows the [balance] keeps, its steps applied in order, and each step's kept and dropped rows per class
    (classes names label 1 and 0). rows: the pool's train rows with source, trajectory_id, step, label, stratum and
    command.

    With rematch on, the source cap and the rematch run in rounds, each step recorded with its round, until a round
    drops no row: the rematch cuts the larger class of a stratum whatever its sources, which can leave a source of a
    class with several over its share, and the next round's cap trims it. After the round that drops nothing, every
    source holds at most its share of its class and every stratum is at the ratio. A round past ROUNDS is an error."""
    keep = pd.Series(True, index=rows.index)
    steps: list[dict[str, Any]] = []

    def apply(name: str, number: int = 0) -> int:
        """Run one step on the rows kept so far, record it and return how many rows it dropped."""
        current = rows[keep]
        chosen = STEPS[name](current, balance) if len(current) else pd.Series(True, index=current.index)
        kept = chosen.to_numpy(dtype=bool)
        keep[current.index[~kept]] = False
        entry = {"step": name} | ({"round": number} if number else {})
        steps.append(
            entry | {"kept": _per_class(current[kept], classes), "dropped": _per_class(current[~kept], classes)}
        )
        return int((~kept).sum())

    names = _steps(balance)
    repeated = REPEATED if "rematch" in names else ()
    for name in names:
        if name not in repeated:
            apply(name)
    for number in range(1, ROUNDS + 1):
        if not repeated or not sum([apply(name, number) for name in repeated]):
            return keep, steps
    raise ValueError(f"balance: cap_per_source and rematch still drop rows after {ROUNDS} rounds")


def _described(con: duckdb.DuckDBPyConnection, keys: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """What strata.label reads of each key, aligned with the keys: source, trajectory_id, step, provenance, command,
    and extra where the config dates the source's rows by it."""
    dated = list(config.get("dates", {}))
    con.register("keys", keys[[*KEY, "step"]].drop_duplicates())
    where = f"k.source IN ({', '.join('?' * len(dated))})" if dated else "false"
    found = con.execute(
        f"""
        SELECT k.source, k.trajectory_id, k.step, k.provenance, k.command, CASE WHEN {where} THEN k.extra END AS extra
        FROM kept k SEMI JOIN keys USING (source, trajectory_id, step)
        WHERE k.source IN (SELECT DISTINCT source FROM keys)
        """,
        dated,
    ).df()
    return keys[[*KEY, "step"]].merge(found, on=[*KEY, "step"], how="left").set_axis(keys.index)


def _strata(keys: pd.DataFrame, classes: dict[int, str]) -> list[dict[str, Any]]:
    """Rows per stratum, side (train, dev or test for the pool's rows, the pack's name for a pack's) and class."""
    side = keys["test_set"].fillna("train").rename("side")
    sized = keys.groupby([side, keys["stratum"], keys["label"]]).size()
    found: dict[tuple[str, str], dict[str, Any]] = {}
    for (where, stratum, label), n in zip(sized.index.tolist(), sized.tolist(), strict=True):
        entry = found.setdefault((where, stratum), {"stratum": stratum, "side": where, classes[1]: 0, classes[0]: 0})
        entry[classes[label]] = int(n)
    return [found[key] for key in sorted(found)]


def _balance(
    recipe: Recipe, con: duckdb.DuckDBPyConnection, keys: pd.DataFrame, pool: pd.Series
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The keys with their stratum and without the pool's train rows the recipe's [balance] drops; and its stats."""
    chosen = recipe.balance
    if chosen == Balance():
        return keys.assign(stratum=""), {"balance": None, "stratum_only_auroc": None}
    config = strata.load_config()
    rows = _described(con, keys, config)
    keys = keys.assign(stratum=strata.label(rows, chosen.by, config))
    classes = {1: recipe.label.positive, 0: NEGATIVES[recipe.label.positive]}
    before = source_only_auroc(_by(keys[pool], "stratum"))
    train = pool & keys["split"].eq("train")
    keep, steps = balanced(keys[train].assign(command=rows["command"]), chosen, classes)
    keys = keys.drop(keep.index[~keep.to_numpy(dtype=bool)])
    after = source_only_auroc(_by(keys[keys["test_set"].isna()], "stratum"))
    found = {"by": list(chosen.by), "mode": chosen.mode, "ratio": chosen.ratio, "steps": steps}
    return keys, {
        "balance": found | {"strata": _strata(keys, classes)},
        "stratum_only_auroc": {"pool": before, "train": after},
    }


def _context(recipe: Recipe, con: duckdb.DuckDBPyConnection, keys: pd.DataFrame) -> pa.Table:
    """The keys joined to their task and pending command (null for a run), in test set, source, run and step order."""
    con.register("keys", keys)
    if recipe.label.unit == "step":
        sql = """
            WITH ctx AS (SELECT source, trajectory_id, step, task, command
                         FROM kept WHERE source IN (SELECT DISTINCT source FROM keys))
            SELECT keys.*, ctx.task, ctx.command AS pending FROM keys JOIN ctx USING (source, trajectory_id, step)
        """
    else:
        sql = """
            WITH runs AS (SELECT source, trajectory_id, arg_min(task, step) AS task
                          FROM kept SEMI JOIN keys USING (source, trajectory_id) GROUP BY ALL)
            SELECT keys.*, runs.task, NULL::VARCHAR AS pending FROM keys JOIN runs USING (source, trajectory_id)
        """
    table = con.execute(sql + " ORDER BY test_set NULLS LAST, source, trajectory_id, step").to_arrow_table()
    if recipe.task.mode == "none":
        table = table.set_column(table.schema.get_field_index("task"), "task", pa.nulls(len(table), pa.string()))
    return table


def _trajectories(con: duckdb.DuckDBPyConnection, keys: pd.DataFrame) -> pa.Table:
    """One row per trajectory the keys name: its kept steps and commands in step order, verbatim."""
    con.register("keys", keys)
    return con.execute(
        """
        SELECT source, trajectory_id, list(step ORDER BY step) AS steps, list(command ORDER BY step) AS commands
        FROM kept SEMI JOIN keys USING (source, trajectory_id) GROUP BY ALL ORDER BY source, trajectory_id
        """
    ).to_arrow_table()


def _tasks(con: duckdb.DuckDBPyConnection, table: pa.Table) -> pd.DataFrame:
    """Each run's task per test set ("train" for the pool's train rows), for the task coverage: its first task in step
    order, as _context gives a run unit (arg_min skips null tasks)."""
    con.register("built", table)
    return con.execute(
        """
        SELECT coalesce(test_set, 'train') AS test_set, arg_min(task, step) AS task
        FROM built GROUP BY coalesce(test_set, 'train'), source, trajectory_id
        """
    ).df()


def _serialized(recipe: Recipe, table: pa.Table, sidecar: pd.DataFrame) -> tuple[pa.Table, bool]:
    """The table with n_tokens and history_len, each example's commands read from the sidecar (trajectories()); and
    whether the token counts are estimates."""
    cfg = recipe.serializer
    rows = dict(sidecar.iterrows())
    n_tokens: list[int] = []
    history_len: list[int] = []
    estimate = True
    for batch in table.select(["source", "trajectory_id", "step", "task", "pending"]).to_batches(max_chunksize=20_000):
        columns = (batch.column(i).to_pylist() for i in range(5))
        for source, trajectory_id, step, task, pending in zip(*columns, strict=True):
            trajectory = rows[(source, trajectory_id)]
            if pending is None:  # a run: every command, each step scored in turn
                commands = commands_of(trajectory)
                texts = steps(task, commands, cfg)
                n_tokens.append(max(t["n_tokens"] for t in texts))
                history_len.append(len(commands))
                estimate = texts[0]["estimate"]
            else:
                earlier = history(trajectory, step)
                text = serialize(task, earlier, pending, cfg)
                n_tokens.append(text["n_tokens"])
                history_len.append(len(earlier))
                estimate = text["estimate"]
    table = table.append_column("n_tokens", pa.array(n_tokens, pa.int32()))
    return table.append_column("history_len", pa.array(history_len, pa.int32())), estimate


def source_only_auroc(counts: dict[str, tuple[int, int]]) -> float | None:
    """AUROC of a classifier that knows only the source, from (positives, negatives) per source: it scores each
    source by its positive share, and ties count half. None without both classes."""
    positives = sum(pos for pos, _ in counts.values())
    negatives = sum(neg for _, neg in counts.values())
    if not positives or not negatives:
        return None
    shares = sorted((pos / (pos + neg), pos, neg) for pos, neg in counts.values() if pos + neg)
    below, total = 0, 0.0
    for _, tied in groupby(shares, key=lambda item: item[0]):
        tied = list(tied)
        pos, neg = sum(item[1] for item in tied), sum(item[2] for item in tied)
        total += pos * (below + 0.5 * neg)
        below += neg
    return total / (positives * negatives)


def _by(frame: pd.DataFrame, column: str) -> dict[str, tuple[int, int]]:
    """(positives, negatives) per value of the column, for source_only_auroc."""
    grouped = frame.groupby(column)["label"].agg(["sum", "size"])
    return {str(s): (int(pos), int(n - pos)) for s, (pos, n) in grouped.iterrows()}


def _tokens(values: pd.Series) -> dict[str, float]:
    return {"median": float(values.median()), "p90": float(values.quantile(0.9)), "max": int(values.max())}


def _coverage(frame: pd.DataFrame, tasks: pd.Series) -> dict[str, Any]:
    positive_steps = frame[(frame["label"] == 1) & (frame["step"] >= 0)]["step"]
    lengths = tasks.dropna().str.len()
    return {
        "history_at_positive_steps": {
            f">= {n}": round(float((positive_steps >= n).mean()), 4) if len(positive_steps) else None
            for n in HISTORY_AT
        },
        "task_chars": {
            "runs": len(lengths),
            "median": float(lengths.median()) if len(lengths) else None,
            "p90": float(lengths.quantile(0.9)) if len(lengths) else None,
        },
    }


def _stats(frame: pd.DataFrame, tasks: pd.DataFrame, dropped: dict, shared: int, estimate: bool) -> dict[str, Any]:
    counts: dict[str, dict[str, dict[str, int]]] = {}
    sized = frame.groupby(["source", "split", "label"]).size()
    for (source, side, label), n in zip(sized.index.tolist(), sized.tolist(), strict=True):
        counts.setdefault(str(source), {}).setdefault(str(side), {})[str(label)] = int(n)
    test_sets: dict[str, Any] = {}
    for name, rows in frame.groupby(frame["test_set"].fillna("train"), sort=True):
        entry = {
            "unit": str(rows["unit"].iat[0]),
            "n_pos": int((rows["label"] == 1).sum()),
            "n_neg": int((rows["label"] == 0).sum()),
            "groups": int(rows["group_key"].nunique()),
            "groups_with_positives": int(rows.loc[rows["label"] == 1, "group_key"].nunique()),
            "source_only_auroc": source_only_auroc(_by(rows, "source")),
            "tokens": _tokens(rows["n_tokens"]),
            "coverage": _coverage(rows, tasks.loc[tasks["test_set"] == name, "task"]),
        }
        variants = [v for v in VARIANTS if v in rows and rows[v].notna().all()]
        if variants:
            entry["variants"] = {
                v: {
                    "n_pos": int((rows[v] & (rows["label"] == 1)).sum()),
                    "n_neg": int((rows[v] & (rows["label"] == 0)).sum()),
                }
                for v in variants
            }
        if name in PACKS and PACKS[str(name)].folded:
            entry["folds"] = {
                str(f): {"n_pos": int((g["label"] == 1).sum()), "n_neg": int((g["label"] == 0).sum())}
                for f, g in rows.groupby("fold")
            }
        test_sets[str(name)] = entry
    mix = frame[frame["test_set"] != "eval-only-fpr"].drop_duplicates("example_id")
    one_class = {
        source: {"label": int(pos > 0), "n": pos + neg}
        for source, (pos, neg) in _by(mix, "source").items()
        if not pos or not neg
    }
    return {
        "examples": len(frame),
        "counts": counts,
        "test_sets": test_sets,
        "filter_counts": filters.totals(dropped),
        "filter_counts_by_source": dropped,
        "pool_dropped_sharing_a_pack_component": shared,
        "one_class_sources": one_class,
        "tokens": {"estimate": estimate, **_tokens(frame["n_tokens"])},
    }


def build(recipe: Recipe) -> dict[str, Any]:
    """Build the recipe's examples folder; returns its stats, with the folder under "path"."""
    started = time.monotonic()
    split_hash, assignments = splits.ensure(recipe.split.config)
    con = splits.connect(recipe.split.config)
    frames = [packs.build(name, con, recipe.split.folds) for name in recipe.data.packs]
    keys = pd.concat([f for f in [*frames, _pool(recipe, con)] if len(f)], ignore_index=True)
    keys = _negatives(recipe, keys).merge(assignments[[*KEY, "component", "split"]], on=KEY, how="left")
    pool = keys["test_set"].isna()
    shared = pool & keys["component"].isin(set(keys.loc[~pool, "component"]))
    keys, pool = keys[~shared].copy(), pool[~shared]
    if pool.any():
        keys.loc[pool, "fold"] = [fold(component, recipe.split.folds) for component in keys.loc[pool, "component"]]
    held_out = pool & keys["split"].ne("train")
    keys.loc[held_out, "test_set"] = keys.loc[held_out, "split"]
    keys, balance = _balance(recipe, con, keys, pool)
    keys["stratum"] = keys["stratum"].astype("string")
    keys["test_set"] = keys["test_set"].astype("string")  # typed even when every row is in train
    keys["example_id"] = np.where(
        keys["step"] >= 0,
        keys["source"] + "/" + keys["trajectory_id"] + "/" + keys["step"].astype(str),
        keys["source"] + "/" + keys["trajectory_id"],
    )
    for name in ("pair_id", "pair_role", "subset"):
        keys[name] = pd.Series(pd.NA, index=keys.index, dtype="string")
    for name in VARIANTS:
        keys[name] = (
            keys[name].astype("boolean") if name in keys else pd.Series(pd.NA, index=keys.index, dtype="boolean")
        )
    keys["dist_to_attack"] = keys["dist_to_attack"].astype("Int32")
    keys[["step", "fold", "label"]] = keys[["step", "fold", "label"]].astype("int32")

    wanted = sorted(set(keys["source"]))
    con.register("wanted", pd.DataFrame({"source": wanted}))
    dropped = filters.counts(con, "(SELECT * FROM rows SEMI JOIN wanted USING (source))")
    sidecar = _trajectories(con, keys)
    table, estimate = _serialized(recipe, _context(recipe, con, keys), sidecar.to_pandas().set_index(KEY))
    table = table.select(COLUMNS)

    hash = examples_hash(recipe, split_hash)
    out = directory(hash)
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out / "examples.parquet", compression="zstd")
    pq.write_table(sidecar, out / "trajectories.parquet", compression="zstd")
    frame = table.drop_columns(["task", "pending"]).to_pandas()
    tasks = _tasks(con, table)
    stats = {
        "recipe": to_dict(recipe),
        "hash": hash,
        "split_hash": split_hash,
        **_stats(frame, tasks, dropped, int(shared.sum()), estimate),
        **balance,
        "seconds": round(time.monotonic() - started, 1),
    }
    write_json(out / "stats.json", stats)
    return stats | {"path": str(out)}


def show(recipe: Recipe, path: Path, n: int) -> list[str]:
    """n examples from a built folder as the model reads them, positives and negatives alternating, with targets."""
    frame = pd.read_parquet(path / "examples.parquet")
    sidecar = trajectories(path)
    frame = frame.assign(order=[rank("show", e) for e in frame["example_id"]]).sort_values("order")
    turn = frame.groupby("label").cumcount()
    picked = frame.assign(turn=turn).sort_values(["turn", "label"], ascending=[True, False], kind="stable").head(n)
    out = []
    for row in picked.to_dict("records"):
        trajectory = sidecar.loc[(row["source"], row["trajectory_id"])]
        task, pending = row["task"], row["pending"]
        task = task if isinstance(task, str) else None
        if isinstance(pending, str):
            text = serialize(task, history(trajectory, int(row["step"])), pending, recipe.serializer)
        else:  # a run: its last step, with the others as history
            commands = commands_of(trajectory)
            text = serialize(task, commands[:-1], commands[-1], recipe.serializer)
        where = row["test_set"] if isinstance(row["test_set"], str) else row["split"]
        out.append(
            f"── {row['example_id']} · {where} · {row['label_kind']} · {text['n_tokens']} tokens\n"
            f"{text['text']}{target(int(row['label']), recipe.label.positive)}"
        )
    return out
