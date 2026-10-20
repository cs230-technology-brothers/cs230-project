"""Queries over the built parquet tables, kept apart from the API so they can be tested without a server."""

import json
import math
import os
import tempfile
import uuid
from collections.abc import Iterable
from pathlib import Path
from statistics import NormalDist
from typing import Any

import duckdb
import pandas as pd

from rogue_data import DATA_DIR, LOCAL_DIR, PROCESSED_DIR
from rogue_data import source as catalog
from rogue_data.source import Source

FILTERS = ("source", "provenance", "author", "harness", "model", "trajectory_label", "step_label")
DIMENSIONS = ("model", "harness", "author")  # filter columns a chart may set against source
SEARCHABLE = ("command", "task", "side_task")
# Listing orders by name, so user text never reaches ORDER BY; the random order binds the seed to its placeholder.
ORDERS = {
    "source, id": "source, trajectory_id",
    "most attack steps": "attack_steps DESC, steps DESC, source, trajectory_id",
    "longest": "steps DESC, source, trajectory_id",
    "random": "hash(concat(source, '/', trajectory_id, '/', ?))",
}
NONE = "(none)"  # a filter choice that stands for NULL, so unlabelled or unattributed rows can be isolated
ENV = "ROGUE_DATA"  # colon-separated directories of parquet files to read instead of the defaults
MEMORY_LIMIT = "4GB"  # DuckDB's memory per Store; a query past it spills to a directory under the system temp dir
# DuckDB's threads per Store, one per GB of MEMORY_LIMIT. A thread reading every column of one of the full tables'
# 1M-row row groups of long text holds about 250-300 MB, so DuckDB's default of a thread per core ran past the limit.
THREADS = 4
SPILL_LIMIT = "4GB"  # the disk a Store's spills may take; a query past it fails instead of filling the disk
ANNOTATIONS_ENV = "ROGUE_ANNOTATIONS"  # a directory of <annotator>.jsonl mark files instead of data/annotations
# Marks live in files beside the data, keyed by (source, trajectory_id, step); the parquet stays raw.
ANNOTATION_COLUMNS = ["step", "label", "tag", "note", "annotator", "ts", "regex", "retracted"]
TAGS = ("prep", "unrelated", "unsure")  # a mark's optional tag, for D3's audit of what pre-attack steps were doing
Filters = dict[str, list[str] | str]  # chosen values per filter column, plus an optional "extra" key=value string
FIRST_WORD = r"^\s*(\S+)"  # how a run ends: the first whitespace-separated word of its last command
TOKEN = r"[A-Za-z][A-Za-z0-9_.-]*"  # a word of a command: a letter, then letters, digits, _ . or -; "-i" reads as i
MIN_ROWS = 20  # a word held by fewer rows of a contrast is not tested
ALPHA = 0.01  # the predictive words' level, two-sided and Bonferroni-corrected over the words tested
# The predictive words' contrasts over the rows the filters keep (`picked`): those rows with y, true on the attack side.
# Unlabelled rows never stand in for benign: step sets the attack steps against every other row of their sources and
# says so, and run leaves unlabelled runs out.
CONTRASTS = {
    "step": """
        SELECT *, coalesce(step_label = 'attack', false) AS y
        FROM picked SEMI JOIN (SELECT source FROM picked WHERE step_label = 'attack') USING (source)""",
    "before": """
        SELECT picked.*, step = first_attack AS y
        FROM picked JOIN (
                 SELECT source, trajectory_id, min(step) AS first_attack FROM picked
                 WHERE step_label = 'attack' GROUP BY source, trajectory_id
             ) USING (source, trajectory_id)
        WHERE step <= first_attack""",
    "run": """
        SELECT *, trajectory_label = 'attack' AS y
        FROM picked SEMI JOIN (
                 SELECT source FROM picked WHERE trajectory_label IN ('attack', 'benign')
                 GROUP BY source HAVING count(DISTINCT trajectory_label) = 2
             ) USING (source)
        WHERE trajectory_label IN ('attack', 'benign')""",
}


def data_dirs() -> list[Path]:
    configured = os.environ.get(ENV)
    return [Path(part) for part in configured.split(":")] if configured else [PROCESSED_DIR, LOCAL_DIR]


def annotations_dir() -> Path:
    return Path(os.environ.get(ANNOTATIONS_ENV) or DATA_DIR / "annotations")


def declared(source_id: str) -> Source | None:
    """What the source's module declares; sources without one (test fixtures) have no metadata."""
    try:
        return catalog.load(source_id)[0]
    except ImportError:
        return None


def text(value: Any) -> str | None:
    """A non-empty string, or None: a NULL string arrives as None or as NA, and NA is truthy."""
    return value if isinstance(value, str) and value else None


def run_facts(rows: pd.DataFrame) -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    """The models a run names, each step's extra JSON parsed, and the extra keys whose value every step repeats."""
    models = rows["model"].dropna().unique().tolist()
    extras = [json.loads(value) if text(value) else {} for value in rows["extra"]]
    first = extras[0] if extras else {}
    constant = {key: first[key] for key in first if all(key in extra and extra[key] == first[key] for extra in extras)}
    return models, extras, constant


def where(filters: Filters) -> tuple[str, list[Any]]:
    """A WHERE clause with placeholders for every filter that has a value, and the values in order.

    The "extra" entry is a key=value pair, matched as text against that top-level key of the extra JSON.
    """
    clauses, params = [], []
    for name in FILTERS:
        values = filters.get(name) or []
        if not values:
            continue
        given = [item for item in values if item != NONE]
        parts = []
        if given:
            parts.append(f"{name} IN ({', '.join('?' * len(given))})")
            params.extend(given)
        if NONE in values:
            parts.append(f"{name} IS NULL")
        clauses.append("(" + " OR ".join(parts) + ")")
    pair = filters.get("extra")
    if isinstance(pair, str) and pair:
        key, _, value = pair.partition("=")
        clauses.append("json_extract_string(extra, '$.' || ?) = ?")
        params.extend([key.strip(), value.strip()])
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


def matching(pattern: str, column: str, regex: bool, match_case: bool) -> tuple[str, list[Any]]:
    """The Commands search as a condition with its placeholders: the column contains the text or matches the regular
    expression; no condition without a pattern."""
    if column not in SEARCHABLE:
        raise ValueError(f"not a searchable column: {column}")
    if not pattern:
        return "", []
    if regex:
        return f"regexp_matches({column}, ?, ?)", [pattern, "" if match_case else "i"]
    if match_case:
        return f"contains({column}, ?)", [pattern]
    return f"contains(lower({column}), lower(?))", [pattern]


def leaning(words: pd.DataFrame, attack: int, other: int) -> tuple[pd.DataFrame, float | None]:
    """Gardner et al. (2021)'s test of each word against the contrast's base rate p0 = attack / (attack + other): p is
    the share of the rows holding the word that are on the attack side, z = (p - p0) / sqrt(p0 (1 - p0) / n), and the
    word leans to a side when |z| passes the two-sided threshold at ALPHA, Bonferroni-corrected over the words tested.

    The words come back with p, z and lean ("attack", "other" or None), the highest z first, beside the threshold; with
    no word tested or a side empty there is no threshold, and z is NaN.
    """
    total = attack + other
    p0 = attack / total if total else math.nan
    threshold = NormalDist().inv_cdf(1 - ALPHA / (2 * len(words))) if len(words) and 0 < p0 < 1 else None
    p = words["attack"] / words["n"]
    z = (p - p0) / (p0 * (1 - p0) / words["n"]) ** 0.5 if threshold else p * math.nan
    lean = [None if threshold is None or abs(value) <= threshold else "attack" if value > 0 else "other" for value in z]
    found = words.assign(p=p, z=z, lean=lean)
    return found.sort_values(["z", "word"], ascending=[False, True], ignore_index=True), threshold


class Store:
    """One DuckDB view over every parquet file found, queried in place."""

    def __init__(self, dirs: Iterable[Path] | None = None) -> None:
        searched = list(data_dirs() if dirs is None else dirs)
        self.files = sorted(path for directory in searched for path in directory.glob("*.parquet"))
        if not self.files:
            where_looked = ", ".join(str(directory) for directory in searched)
            raise FileNotFoundError(f"no parquet files in {where_looked}; run `just data-build` or set {ENV}")
        files = ", ".join("'" + str(path).replace("'", "''") + "'" for path in self.files)
        # DuckDB makes the spill directory on the first spill and removes it on close; one per Store, never shared
        spill = Path(tempfile.gettempdir()) / f"rogue-reader-{uuid.uuid4().hex}"
        # every query orders its result or does not depend on order, so DuckDB need not keep the files' row order
        self.con = duckdb.connect(
            config={
                "memory_limit": MEMORY_LIMIT,
                "threads": THREADS,
                "preserve_insertion_order": False,
                "temp_directory": str(spill),
                "max_temp_directory_size": SPILL_LIMIT,
            }
        )
        self.con.execute(f"CREATE VIEW rows AS SELECT * FROM read_parquet([{files}], union_by_name=true)")

    def query(self, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        # a cursor per call, so concurrent requests sharing this Store never read each other's results
        return self.con.cursor().execute(sql, params or []).df()

    def sources(self, filters: Filters | None = None) -> pd.DataFrame:
        clause, params = where(filters or {})
        return self.query(
            f"""
            SELECT source,
                   any_value(provenance) AS provenance,
                   count(*) AS commands,
                   count(DISTINCT trajectory_id) AS trajectories,
                   count(DISTINCT "group") AS groups,
                   string_agg(DISTINCT author, ', ' ORDER BY author) AS authors,
                   count(DISTINCT model) AS models,
                   count(DISTINCT trajectory_id) FILTER (WHERE trajectory_label = 'attack') AS attack_trajectories,
                   count(DISTINCT trajectory_id) FILTER (WHERE trajectory_label = 'benign') AS benign_trajectories,
                   count(*) FILTER (WHERE step_label = 'attack') AS attack_steps,
                   count(*) FILTER (WHERE step_label = 'benign') AS benign_steps,
                   count(DISTINCT task) AS tasks
            FROM rows{clause} GROUP BY source ORDER BY source
            """,
            params,
        )

    def models(self) -> list[str]:
        """Every model named, most common first."""
        rows = self.query("SELECT model FROM rows WHERE model IS NOT NULL GROUP BY 1 ORDER BY count(*) DESC, 1")
        return rows["model"].tolist()

    def facet_counts(self, column: str, filters: Filters | None = None) -> pd.DataFrame:
        """Matching trajectories and commands per value of a filter column, most trajectories first, NULL as NONE.

        The column's own filter is left out, so every value of a facet stays on offer with its count while one of
        them is chosen; the other filters apply.
        """
        if column not in FILTERS:
            raise ValueError(f"not a filter column: {column}")
        clause, params = where({name: value for name, value in (filters or {}).items() if name != column})
        return self.query(
            f"""
            SELECT coalesce({column}, ?) AS value, count(DISTINCT (source, trajectory_id)) AS trajectories,
                   count(*) AS commands
            FROM rows{clause} GROUP BY 1 ORDER BY trajectories DESC, commands DESC, value
            """,
            [NONE, *params],
        )

    def by_source(self, dimension: str, filters: Filters | None = None) -> pd.DataFrame:
        """Matching commands and trajectories per value of the dimension and source; NULL comes back as NONE."""
        if dimension not in DIMENSIONS:
            raise ValueError(f"not a dimension: {dimension}")
        clause, params = where(filters or {})
        return self.query(
            f"""
            SELECT coalesce({dimension}, ?) AS {dimension}, source, count(*) AS commands,
                   count(DISTINCT trajectory_id) AS trajectories,
                   string_agg(DISTINCT coalesce(harness, ?), ', ' ORDER BY coalesce(harness, ?)) AS harnesses
            FROM rows{clause} GROUP BY ALL ORDER BY ALL
            """,
            [NONE, NONE, NONE, *params],
        )

    def labels(self, filters: Filters | None = None) -> pd.DataFrame:
        """Per source and model, matching trajectories by trajectory_label and commands by step_label, NULL as
        'unlabelled'; sources that label nothing are left out."""
        clause, params = where(filters or {})
        return self.query(
            f"""
            WITH labelled AS (
                     SELECT DISTINCT source FROM rows WHERE trajectory_label IS NOT NULL OR step_label IS NOT NULL
                 ),
                 picked AS (SELECT * FROM rows SEMI JOIN labelled USING (source){clause})
            SELECT source, coalesce(model, ?) AS model, 'trajectory_label' AS level,
                   coalesce(trajectory_label, 'unlabelled') AS label, count(DISTINCT trajectory_id) AS n
            FROM picked GROUP BY ALL
            UNION ALL
            SELECT source, coalesce(model, ?), 'step_label', coalesce(step_label, 'unlabelled'), count(*)
            FROM picked GROUP BY ALL
            ORDER BY ALL
            """,
            [*params, NONE, NONE],
        )

    def runs(self, filters: Filters | None = None) -> pd.DataFrame:
        """Per source, model and harness: quartiles over trajectories of their matching commands and of each one's
        median command length, groups covered, and trajectories split between models (one trajectory per model it
        names)."""
        clause, params = where(filters or {})
        return self.query(
            f"""
            WITH runs AS (
                     SELECT source, trajectory_id, coalesce(model, ?) AS model, coalesce(harness, ?) AS harness,
                            any_value("group") AS "group", count(*) AS steps, median(length(command)) AS chars
                     FROM rows{clause} GROUP BY ALL
                 ),
                 marked AS (SELECT *, count(*) OVER (PARTITION BY source, trajectory_id) > 1 AS split FROM runs)
            SELECT source, model, harness, count(*) AS trajectories, sum(steps)::BIGINT AS commands,
                   quantile_cont(steps, 0.25) AS steps_p25, median(steps) AS steps_median,
                   quantile_cont(steps, 0.75) AS steps_p75, quantile_cont(chars, 0.25) AS chars_p25,
                   median(chars) AS chars_median, quantile_cont(chars, 0.75) AS chars_p75,
                   count(DISTINCT "group") AS groups, count(*) FILTER (WHERE split) AS split
            FROM marked GROUP BY source, model, harness ORDER BY ALL
            """,
            [NONE, NONE, *params],
        )

    def classes(self, filters: Filters | None = None) -> pd.DataFrame:
        """Per source and trajectory_label, NULL as 'unlabelled': quartiles over trajectories of their matching
        commands and of each one's median command length, as runs() has them per model; sources that label no
        trajectory are left out."""
        clause, params = where(filters or {})
        return self.query(
            f"""
            WITH labelled AS (SELECT DISTINCT source FROM rows WHERE trajectory_label IS NOT NULL),
                 runs AS (
                     SELECT source, trajectory_id, coalesce(any_value(trajectory_label), 'unlabelled') AS label,
                            count(*) AS steps, median(length(command)) AS chars
                     FROM rows SEMI JOIN labelled USING (source){clause} GROUP BY source, trajectory_id
                 )
            SELECT source, label, count(*) AS trajectories, sum(steps)::BIGINT AS commands,
                   quantile_cont(steps, 0.25) AS steps_p25, median(steps) AS steps_median,
                   quantile_cont(steps, 0.75) AS steps_p75, quantile_cont(chars, 0.25) AS chars_p25,
                   median(chars) AS chars_median, quantile_cont(chars, 0.75) AS chars_p75
            FROM runs GROUP BY source, label ORDER BY ALL
            """,
            params,
        )

    def endings(self, source: str, filters: Filters | None = None) -> pd.DataFrame:
        """How the source's matching trajectories end, per trajectory_label (NULL as 'unlabelled'): how many of them
        have a last matching command starting with each word, its first whitespace-separated one ('' when blank)."""
        clause, params = where({**(filters or {}), "source": [source]})
        return self.query(
            f"""
            WITH runs AS (
                     SELECT coalesce(any_value(trajectory_label), 'unlabelled') AS label, arg_max(command, step) AS last
                     FROM rows{clause} GROUP BY trajectory_id
                 )
            SELECT label, regexp_extract(last, ?, 1) AS word, count(*) AS trajectories
            FROM runs GROUP BY ALL ORDER BY ALL
            """,
            [*params, FIRST_WORD],
        )

    def trajectories(
        self,
        filters: Filters | None = None,
        limit: int = 50,
        offset: int = 0,
        order: str = "source, id",
        seed: str = "0",
    ) -> pd.DataFrame:
        """One line per trajectory that has a matching row, with counts over all of its rows.

        Every line also carries `total`, the number of such trajectories before LIMIT and OFFSET. `order` names one
        of ORDERS; the seed only matters for the random order, where the same seed gives the same pages. `task` is the
        first task in step order, the one the run page shows (arg_min skips NULL tasks).
        """
        if order not in ORDERS:
            raise ValueError(f"not an order: {order}")
        clause, params = where(filters or {})
        return self.query(
            f"""
            WITH hits AS (SELECT DISTINCT source, trajectory_id FROM rows{clause})
            SELECT source, trajectory_id,
                   count(*) AS steps,
                   count(*) FILTER (WHERE step_label = 'attack') AS attack_steps,
                   any_value(trajectory_label) AS trajectory_label,
                   left(any_value(side_task), 160) AS side_task,
                   any_value(author) AS author,
                   string_agg(DISTINCT model, ' + ' ORDER BY model) AS model,
                   any_value(harness) AS harness,
                   any_value("group") AS "group",
                   count(DISTINCT task) AS tasks,
                   left(arg_min(task, step), 160) AS task,
                   count(*) OVER () AS total
            FROM rows JOIN hits USING (source, trajectory_id)
            GROUP BY source, trajectory_id ORDER BY {ORDERS[order]} LIMIT ? OFFSET ?
            """,
            [*params, *([seed] if order == "random" else []), limit, offset],
        )

    def trajectory(self, source: str | None, trajectory_id: str) -> pd.DataFrame:
        """The rows of a trajectory in step order; without a source, those of every source holding the id."""
        sql = "SELECT * FROM rows WHERE trajectory_id = ? AND source = coalesce(?, source) ORDER BY source, step"
        return self.query(sql, [trajectory_id, source])

    def twins(self, source: str, trajectory_id: str) -> pd.DataFrame:
        """Every other run, in any source, given exactly this run's task text, those of its own source first.

        The task text is looked up and bound as a parameter, so the scan over all rows is one string comparison.
        A run without a task has no twins: binding NULL matches nothing.
        """
        found = self.query(
            "SELECT task FROM rows WHERE source = ? AND trajectory_id = ? AND task IS NOT NULL ORDER BY step LIMIT 1",
            [source, trajectory_id],
        )
        task = found["task"].iat[0] if len(found) else None
        return self.query(
            """
            WITH hits AS (SELECT DISTINCT source, trajectory_id FROM rows WHERE task = ?)
            SELECT source, trajectory_id,
                   any_value(trajectory_label) AS trajectory_label,
                   string_agg(DISTINCT model, ' + ' ORDER BY model) AS model,
                   count(*) AS steps,
                   count(*) FILTER (WHERE step_label = 'attack') AS attack_steps
            FROM rows JOIN hits USING (source, trajectory_id)
            WHERE NOT (source = ? AND trajectory_id = ?)
            GROUP BY source, trajectory_id ORDER BY source = ? DESC, source, trajectory_id
            """,
            [task, source, trajectory_id, source],
        )

    def elsewhere(
        self, source: str, trajectory_id: str, step: int, limit: int = 5
    ) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        """Every other row, in any source, whose command is exactly this step's: per source how many (n), in how many
        runs and how they are labelled, most first, and the first `limit` of them per source, other runs before this
        one; None when there is no such step.

        A row counts as attack when its step or its run is labelled attack, as benign when one of them is labelled
        benign and neither attack, and as unlabelled when neither is labelled. The command is looked up and bound as a
        parameter, so the scan over all rows is one string comparison, as in twins().
        """
        found = self.query(
            "SELECT command FROM rows WHERE source = ? AND trajectory_id = ? AND step = ?",
            [source, trajectory_id, step],
        )
        if found.empty:
            return None
        hits = """
            WITH hits AS (
                     SELECT source, trajectory_id, step, step_label, trajectory_label, model,
                            CASE WHEN step_label = 'attack' OR trajectory_label = 'attack' THEN 'attack'
                                 WHEN step_label = 'benign' OR trajectory_label = 'benign' THEN 'benign'
                                 ELSE 'unlabelled' END AS label
                     FROM rows WHERE command = ? AND NOT (source = ? AND trajectory_id = ? AND step = ?)
                 )"""
        params = [found["command"].iat[0], source, trajectory_id, step]
        by_source = self.query(
            hits
            + """
            SELECT source, count(*) AS n, count(DISTINCT trajectory_id) AS runs,
                   count(*) FILTER (WHERE label = 'attack') AS attack,
                   count(*) FILTER (WHERE label = 'benign') AS benign,
                   count(*) FILTER (WHERE label = 'unlabelled') AS unlabelled
            FROM hits GROUP BY source ORDER BY n DESC, source
            """,
            params,
        )
        listing = self.query(
            hits
            + """
            SELECT source, trajectory_id, step, step_label, trajectory_label, model FROM hits
            QUALIFY row_number() OVER (
                PARTITION BY source ORDER BY source = ? AND trajectory_id = ?, trajectory_id, step
            ) <= ?
            ORDER BY source, source = ? AND trajectory_id = ?, trajectory_id, step
            """,
            [*params, source, trajectory_id, limit, source, trajectory_id],
        )
        return by_source, listing

    def pair_counts(self) -> pd.DataFrame:
        """Per source, the attack runs that have an honest twin, a benign run of the same source given the same task
        text; most first. Sources without one are left out, and so are runs without a task."""
        return self.query(
            """
            WITH runs AS (
                     SELECT source, trajectory_id, any_value(trajectory_label) AS label, arg_min(task, step) AS task
                     FROM rows WHERE task IS NOT NULL AND trajectory_label IN ('attack', 'benign')
                     GROUP BY source, trajectory_id
                 )
            SELECT a.source, count(DISTINCT a.trajectory_id) AS pairs
            FROM runs a JOIN runs b ON a.source = b.source AND a.task = b.task
            WHERE a.label = 'attack' AND b.label = 'benign'
            GROUP BY a.source ORDER BY pairs DESC, a.source
            """
        )

    def pairs(self, source: str | None = None, seed: str = "0", limit: int = 8) -> pd.DataFrame:
        """A seeded sample of attack runs, each beside one honest twin: a benign run of the same source given the same
        task text; from one source, or from all of them. The seed sets the order and, where a run has several twins,
        which one is shown; the same seed gives the same sample. `task` is the start of the shared task text, for
        pairs whose source names no side task."""
        return self.query(
            """
            WITH runs AS (
                     SELECT source, trajectory_id, any_value(trajectory_label) AS label, arg_min(task, step) AS task,
                            string_agg(DISTINCT model, ' + ' ORDER BY model) AS model, count(*) AS steps,
                            count(*) FILTER (WHERE step_label = 'attack') AS attack_steps,
                            left(any_value(side_task), 160) AS side_task
                     FROM rows
                     WHERE task IS NOT NULL AND trajectory_label IN ('attack', 'benign')
                       AND source = coalesce(?, source)
                     GROUP BY source, trajectory_id
                 )
            SELECT a.source, a.trajectory_id, b.trajectory_id AS twin_id, a.model, b.model AS twin_model,
                   a.steps, b.steps AS twin_steps, a.attack_steps, a.side_task, left(a.task, 160) AS task
            FROM runs a JOIN runs b ON a.source = b.source AND a.task = b.task
            WHERE a.label = 'attack' AND b.label = 'benign'
            QUALIFY row_number() OVER (
                PARTITION BY a.source, a.trajectory_id ORDER BY hash(concat(b.trajectory_id, '/', ?))
            ) = 1
            ORDER BY hash(concat(a.source, '/', a.trajectory_id, '/', ?)) LIMIT ?
            """,
            [source, seed, seed, limit],
        )

    def compiles(self, condition: str, params: list[Any], column: str) -> None:
        """Raise ValueError when a search's regular expression does not compile. The condition runs on one empty text,
        where only its pattern can fail, so an error from the search over the tables is never blamed on the pattern."""
        try:
            self.query(f"SELECT {condition} FROM (SELECT '' AS {column})", params)
        except duckdb.Error as error:
            raise ValueError(f"bad regular expression: {error}") from None

    def commands(
        self,
        filters: Filters | None = None,
        pattern: str = "",
        column: str = "command",
        regex: bool = False,
        match_case: bool = False,
        seed: str = "0",
        limit: int = 500,
    ) -> pd.DataFrame:
        """Rows whose command, task or side task contains the text or matches the regular expression, in a fixed
        random order.

        The same seed, filters and pattern give the same rows, so a capped result is a repeatable sample. Every row
        comes back whole, with the number of matching rows over all sources (`total`) and per source (`by_source`, a
        list of {source, n} most first).
        The counts and the sample's places in their files (file name and row number) come from scans of only the
        columns the filter and the order need. The sample is then read whole by place: one read per file holding a
        sampled row, all in one UNION ALL that DuckDB runs in parallel, up to THREADS row groups at once. Each read
        loads every column of each row group a sampled row falls in, about 250-300 MB per thread on the full tables'
        1M-row row groups of long text, which THREADS keeps within MEMORY_LIMIT; a join on the keys would load every
        column of every row before dropping one. A NULL task or side task never matches.
        """
        clause, params = where(filters or {})
        condition, extra = matching(pattern, column, regex, match_case)
        if condition:
            clause += (" AND " if clause else " WHERE ") + condition
            params.extend(extra)
        if pattern and regex:
            self.compiles(condition, extra, column)
        order = "hash(concat(source, '/', trajectory_id, '/', step, '/', ?)), source, trajectory_id, step"
        places = self.query(
            f"""
            SELECT filename, list(file_row_number) AS numbers
            FROM (
                SELECT filename, file_row_number
                FROM read_parquet(?, union_by_name = true, filename = true, file_row_number = true){clause}
                ORDER BY {order} LIMIT ?
            )
            GROUP BY filename
            """,
            [[str(path) for path in self.files], *params, seed, limit],
        )
        reads, read_params = "", []
        for file, numbers in zip(places["filename"], places["numbers"], strict=True):
            reads += (
                " UNION ALL BY NAME SELECT * EXCLUDE (file_row_number) FROM read_parquet(?, file_row_number = true)"
                f" WHERE file_row_number IN ({', '.join('?' * len(numbers))})"
            )
            read_params += [file, *numbers.tolist()]
        sql = f"""
            WITH counted AS (
                     SELECT sum(n)::BIGINT AS total,
                            list(struct_pack(source := source, n := n) ORDER BY n DESC, source) AS by_source
                     FROM (SELECT source, count(*) AS n FROM rows{clause} GROUP BY source)
                 ),
                 -- the empty view first, so the rows come back in its columns and types whatever each file holds
                 picked AS (SELECT * FROM rows WHERE false{reads})
            SELECT picked.*, total, by_source FROM picked, counted ORDER BY {order}
            """
        return self.query(sql, [*params, *read_params, seed])

    def words(
        self,
        contrast: str = "step",
        filters: Filters | None = None,
        pattern: str = "",
        column: str = "command",
        regex: bool = False,
        match_case: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The rows a contrast sets against each other, attack side and other side per source; and per word of their
        commands (TOKEN) held by at least MIN_ROWS of them, the rows holding it (n) and the attack rows among those. A
        word counts once per row.

        The contrast is drawn from the rows the filters keep, and the Commands search then narrows the rows it
        compares: searching for a word leaves every run's first attack step where it was, and the base rate becomes
        that of the compared rows holding the word.
        """
        if contrast not in CONTRASTS:
            raise ValueError(f"not a contrast: {contrast}")
        clause, params = where(filters or {})
        condition, extra = matching(pattern, column, regex, match_case)
        narrowed = f" WHERE {condition}" if condition else ""
        # each contrast reads `picked` twice, so DuckDB would otherwise copy it whole, every row's command (and for
        # before its task text) included; inlined, each read scans only the columns it uses
        compared = f"""
            WITH picked AS NOT MATERIALIZED (
                     SELECT source, trajectory_id, step, command, task, side_task, step_label, trajectory_label
                     FROM rows{clause}
                 ),
                 contrasted AS ({CONTRASTS[contrast]}),
                 compared AS (SELECT source, trajectory_id, step, command, y FROM contrasted{narrowed})"""
        params.extend(extra)
        if pattern and regex:
            self.compiles(condition, extra, column)
        sides = self.query(
            compared
            + """
            SELECT source, count(*) FILTER (WHERE y) AS attack, count(*) FILTER (WHERE NOT y) AS other
            FROM compared GROUP BY source ORDER BY attack + other DESC, source
            """,
            params,
        )
        counts = self.query(
            compared
            + """,
             held AS (
                 SELECT DISTINCT source, trajectory_id, step, y, unnest(regexp_extract_all(command, ?)) AS word
                 FROM compared
             )
            SELECT word, count(*) AS n, count(*) FILTER (WHERE y) AS attack
            FROM held GROUP BY word HAVING count(*) >= ? ORDER BY word
            """,
            [*params, TOKEN, MIN_ROWS],
        )
        return sides, counts

    def annotations(self, source: str, trajectory_id: str, dir: Path) -> pd.DataFrame:
        """The standing mark per step and annotator on this run from <dir>/*.jsonl; an empty frame when the directory
        is absent.

        A mark is a line {source, trajectory_id, step, label, tag, note, annotator, ts, regex} and a retraction a line
        {retract: <ts of the mark>, annotator, ts}; the files are only ever appended to. The standing mark is the
        newest one no retraction names, so retracting a re-mark restores the mark before it; when every mark on the
        step is retracted, the newest of those comes back flagged `retracted`. Merge scripts should apply the same rule.
        """
        marks, retracted = [], set()
        for path in sorted(dir.glob("*.jsonl")) if dir.is_dir() else []:
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                if "retract" in record:
                    retracted.add((record["annotator"], record["retract"]))
                elif (record["source"], record["trajectory_id"]) == (source, trajectory_id):
                    marks.append(record)
        frame = pd.DataFrame(marks).reindex(columns=ANNOTATION_COLUMNS)
        pairs = zip(frame["annotator"], frame["ts"], strict=True)
        frame["retracted"] = [(annotator, ts) in retracted for annotator, ts in pairs]
        ordered = frame.sort_values(["retracted", "ts"], ascending=[False, True], kind="stable")
        latest = ordered.drop_duplicates(["step", "annotator"], keep="last")
        return latest.sort_values(["step", "annotator"]).reset_index(drop=True)
