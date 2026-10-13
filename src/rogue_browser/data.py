"""Queries over the built parquet tables, kept apart from the page so they can be tested without Streamlit."""

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from rogue_data import LOCAL_DIR, PROCESSED_DIR

FILTERS = ("source", "provenance", "author", "harness", "model", "trajectory_label", "step_label")
SEARCHABLE = ("command", "task", "side_task")
# Listing orders by name, so user text never reaches ORDER BY; the random order binds the seed to its placeholder.
ORDERS = {
    "source, id": "source, trajectory_id",
    "most attack steps": "attack_steps DESC, steps DESC, source, trajectory_id",
    "longest": "steps DESC, source, trajectory_id",
    "random": "hash(concat(source, '/', trajectory_id, '/', ?))",
}
NONE = "(none)"  # a filter choice that stands for NULL, so unlabelled or unattributed rows can be isolated
ENV = "ROGUE_BROWSER_DATA"  # colon-separated directories of parquet files to browse instead of the defaults
Filters = dict[str, list[str] | str]  # chosen values per filter column, plus an optional "extra" key=value string


def data_dirs() -> list[Path]:
    configured = os.environ.get(ENV)
    return [Path(part) for part in configured.split(":")] if configured else [PROCESSED_DIR, LOCAL_DIR]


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


class Store:
    """One DuckDB view over every parquet file found, queried in place."""

    def __init__(self, dirs: Iterable[Path] | None = None) -> None:
        searched = list(data_dirs() if dirs is None else dirs)
        self.files = sorted(path for directory in searched for path in directory.glob("*.parquet"))
        if not self.files:
            where_looked = ", ".join(str(directory) for directory in searched)
            raise FileNotFoundError(f"no parquet files in {where_looked}; run `just data-build` or set {ENV}")
        files = ", ".join("'" + str(path).replace("'", "''") + "'" for path in self.files)
        self.con = duckdb.connect()
        self.con.execute(f"CREATE VIEW rows AS SELECT * FROM read_parquet([{files}], union_by_name=true)")

    def query(self, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        # a cursor per call, so concurrent Streamlit sessions sharing this Store never read each other's results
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

    def options(self, column: str) -> list[str]:
        """Distinct values of a filter column, most common first, then NONE if any row has none."""
        if column not in FILTERS:
            raise ValueError(f"not a filter column: {column}")
        rows = self.query(f"SELECT {column} AS value FROM rows GROUP BY 1 ORDER BY count(*) DESC, 1")
        values = [value for value in rows["value"].tolist() if isinstance(value, str)]
        return values + ([NONE] if len(values) < len(rows) else [])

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
        of ORDERS; the seed only matters for the random order, where the same seed gives the same pages.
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
                   left(any_value(task), 160) AS task,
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
        comes back whole, with the number of matching rows over all sources (`total`) and per source (`by_source`).
        The keys are picked first and the wide columns joined on afterwards, so the scan touches only what the
        filter needs. A NULL task or side task never matches.
        """
        if column not in SEARCHABLE:
            raise ValueError(f"not a searchable column: {column}")
        clause, params = where(filters or {})
        if pattern:
            if regex:
                condition, extra = f"regexp_matches({column}, ?, ?)", [pattern, "" if match_case else "i"]
            elif match_case:
                condition, extra = f"contains({column}, ?)", [pattern]
            else:
                condition, extra = f"contains(lower({column}), lower(?))", [pattern]
            clause += (" AND " if clause else " WHERE ") + condition
            params.extend(extra)
        sql = f"""
            WITH keys AS (SELECT source, trajectory_id, step FROM rows{clause}),
                 per_source AS (SELECT source, count(*) AS n FROM keys GROUP BY source),
                 matched AS (
                     SELECT source, trajectory_id, step, count(*) OVER () AS total,
                            (SELECT string_agg(source || ' ' || n, ', ' ORDER BY n DESC, source) FROM per_source)
                                AS by_source,
                            hash(concat(source, '/', trajectory_id, '/', step, '/', ?)) AS ordinal
                     FROM keys ORDER BY ordinal LIMIT ?
                 )
            SELECT rows.*, total, by_source
            FROM matched JOIN rows USING (source, trajectory_id, step) ORDER BY ordinal
            """
        try:
            return self.query(sql, [*params, seed, limit])
        except duckdb.Error as error:
            raise ValueError(f"bad regular expression: {error}") from None
