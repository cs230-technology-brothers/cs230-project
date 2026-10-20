"""Read the built parquet tables in place with DuckDB and hash them."""

import os
from pathlib import Path

import duckdb
import pandas as pd

from rogue_data import LOCAL_DIR, PROCESSED_DIR, index
from rogue_data.schema import SCHEMA

ENV = "ROGUE_DATA"  # colon-separated directories of parquet files to read instead of the defaults
COLUMNS = tuple(SCHEMA.names)


def data_dirs() -> list[Path]:
    configured = os.environ.get(ENV)
    return [Path(part) for part in configured.split(":") if part] if configured else [PROCESSED_DIR, LOCAL_DIR]


def files() -> list[Path]:
    searched = data_dirs()
    found = sorted((path for directory in searched for path in directory.glob("*.parquet")), key=lambda p: p.name)
    if not found:
        where = ", ".join(str(directory) for directory in searched)
        raise FileNotFoundError(f"no parquet files in {where}; run `just data-build` or set {ENV}")
    return found


def hashes() -> dict[str, str]:
    """The sha256 of every input file by file name, so a manifest compares across checkouts and with data/index."""
    return {path.name: index.sha256(path) for path in files()}


def connect() -> duckdb.DuckDBPyConnection:
    """A connection with a `rows` view over every parquet file found."""
    listed = ", ".join("'" + str(path).replace("'", "''") + "'" for path in files())
    con = duckdb.connect()
    con.execute(f"CREATE VIEW rows AS SELECT * FROM read_parquet([{listed}], union_by_name=true)")
    return con


def rows(sources: list[str] | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    """The rows of the given sources (default all) in source, trajectory and step order."""
    picked = list(columns or COLUMNS)
    unknown = sorted(set(picked) - set(COLUMNS))
    if unknown:
        raise ValueError(f"not a column of the table: {', '.join(unknown)}")
    clause, params = "", []
    if sources is not None:
        clause, params = f" WHERE source IN ({', '.join('?' * len(sources))})" if sources else " WHERE false", sources
    select = ", ".join(f'"{name}"' for name in picked)
    sql = f"SELECT {select} FROM rows{clause} ORDER BY source, trajectory_id, step"
    return connect().execute(sql, params).df()
