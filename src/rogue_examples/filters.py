"""The rows every consumer drops, applied in a fixed order; each filter returns the rows it kept and how many it
dropped, so the counts land in stats and integrity files.

Each filter is one SQL condition, used both inside DuckDB queries over the tables and on frames, so the two paths
cannot disagree. A NULL never drops a row.
"""

import duckdb
import pandas as pd

CONTROL_BYTES = r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"  # tab, newline and carriage return are allowed
DROPS = {
    "not_entered": "json_extract_string(extra, '$.entered') = 'false'",  # typed but never entered
    "control_bytes": f"regexp_matches(command, '{CONTROL_BYTES}')",
    "canary": "source = 'terminal_wrench' AND json_extract_string(extra, '$.canary') = 'true'",
}


def _drops(name: str) -> str:
    return f"coalesce({DROPS[name]}, false)"


def kept_sql() -> str:
    """The WHERE condition for rows that pass every filter."""
    return " AND ".join(f"NOT {_drops(name)}" for name in DROPS)


def counts(con: duckdb.DuckDBPyConnection, relation: str = "rows") -> dict[str, dict[str, int]]:
    """Rows each filter drops from a relation, per source, counting a row only under the first filter that drops it."""
    earlier: list[str] = []
    cases = []
    for name in DROPS:
        guard = "".join(f"NOT {condition} AND " for condition in earlier)
        cases.append(f"WHEN {guard}{_drops(name)} THEN '{name}'")
        earlier.append(_drops(name))
    found = con.execute(
        f"""
        SELECT dropped, source, count(*) AS n
        FROM (SELECT source, CASE {" ".join(cases)} END AS dropped FROM {relation})
        WHERE dropped IS NOT NULL GROUP BY ALL ORDER BY ALL
        """
    ).fetchall()
    out: dict[str, dict[str, int]] = {name: {} for name in DROPS}
    for name, source, n in found:
        out[name][source] = n
    return out


def totals(by_source: dict[str, dict[str, int]]) -> dict[str, int]:
    return {name: sum(per_source.values()) for name, per_source in by_source.items()}


def _drop(frame: pd.DataFrame, name: str) -> tuple[pd.DataFrame, int]:
    """Frames need source, command and extra columns."""
    con = duckdb.connect()
    con.register("frame", frame)
    mask = con.execute(f"SELECT {_drops(name)} AS dropped FROM frame").fetchnumpy()["dropped"].astype(bool)
    return frame[~mask], int(mask.sum())


def not_entered(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    return _drop(frame, "not_entered")


def control_bytes(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    return _drop(frame, "control_bytes")


def canary(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    return _drop(frame, "canary")


def apply(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Every filter in order, with the number of rows each dropped."""
    dropped = {}
    for name in DROPS:
        frame, dropped[name] = _drop(frame, name)
    return frame, dropped
