"""The Lab's experiment registry: DuckDB views over what rogue_eval writes, on a connection of its own.

  results       results/results.csv, one long row per experiment, test set and metric
  experiments   runs/*/meta.json, one row per complete experiment folder (folders starting with "_" are caches)
  predictions   runs/*/predictions.parquet with filename=true and union_by_name, plus exp_id from the folder name

Each view is typed from rogue_eval's own column lists, so a lab with no files yet still answers every query with an
empty frame. registry() rebuilds the views when runs/ or results.csv changes (their mtimes), so a new experiment shows
up without a restart; the files are only ever read.
"""

import threading
from dataclasses import fields
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from rogue_eval import results_dir, runs_dir
from rogue_eval.experiments import PREDICTIONS, RESULT_COLUMNS, SAFE_ID, Experiment

# rogue_eval's column types as DuckDB types: pandas dtype names for results and predictions, annotations for meta.
DTYPES = {"str": "VARCHAR", "int64": "BIGINT", "Int64": "BIGINT", "float64": "DOUBLE", "bool": "BOOLEAN"}
DTYPES |= {"boolean": "BOOLEAN"}
ANNOTATIONS: dict[Any, str] = {
    int: "BIGINT",
    float: "DOUBLE",
    str: "VARCHAR",
    str | None: "VARCHAR",
    float | None: "DOUBLE",
    bool | None: "BOOLEAN",
    list[str]: "VARCHAR[]",
}
RESULTS = {str(name): DTYPES[str(kind)] for name, kind in RESULT_COLUMNS.items()}
META = {item.name: ANNOTATIONS[item.type] for item in fields(Experiment)}
PREDICTION_TYPES = {name: DTYPES[kind] for name, kind in PREDICTIONS.items()}
EXP_ID = r"([^/\\]+)[/\\]predictions\.parquet$"


def quoted(paths: list[Path]) -> str:
    """Paths as a DuckDB list literal; a view cannot take parameters, so quotes are doubled instead."""
    return "[" + ", ".join("'" + str(path).replace("'", "''") + "'" for path in paths) + "]"


def struct(columns: dict[str, str]) -> str:
    return "{" + ", ".join(f"'{name}': '{kind}'" for name, kind in columns.items()) + "}"


def empty(columns: dict[str, str]) -> str:
    """A SELECT with the columns typed and no rows."""
    return "SELECT " + ", ".join(f'NULL::{kind} AS "{name}"' for name, kind in columns.items()) + " WHERE false"


def folders(runs: Path) -> dict[str, Path]:
    """Complete experiment folders by id: a meta.json, a plain folder name, not a cache."""
    if not runs.is_dir():
        return {}
    found = sorted(path.parent for path in runs.glob("*/meta.json"))
    return {path.name: path for path in found if not path.name.startswith("_") and SAFE_ID.match(path.name)}


def signature(runs: Path, results: Path) -> tuple[Any, ...]:
    """What the views were built from: runs/ and each experiment's files, and results.csv, by mtime and size."""

    def stamp(path: Path) -> tuple[str, int, int] | None:
        try:
            info = path.stat()
        except OSError:
            return None
        return str(path), info.st_mtime_ns, info.st_size

    files = [folder / name for folder in folders(runs).values() for name in ("meta.json", "predictions.parquet")]
    return stamp(runs), stamp(results / "results.csv"), tuple(stamp(path) for path in files)


class Registry:
    """The three views over one lab's files, as they were when it was built."""

    def __init__(self, runs: Path, results: Path) -> None:
        self.runs, self.results = runs, results
        self.signature = signature(runs, results)
        self.folders = folders(runs)
        self.con = duckdb.connect()
        csv = results / "results.csv"
        if csv.is_file() and csv.stat().st_size:
            source = f"SELECT * FROM read_csv({quoted([csv])}, header=true, columns={struct(RESULTS)})"
        else:
            source = empty(RESULTS)
        self.con.execute(f"CREATE VIEW results AS {source}")
        metas = [folder / "meta.json" for folder in self.folders.values()]
        source = f"SELECT * FROM read_json({quoted(metas)}, columns={struct(META)})" if metas else empty(META)
        self.con.execute(f"CREATE VIEW experiments AS {source}")
        parquet = [path for folder in self.folders.values() if (path := folder / "predictions.parquet").is_file()]
        if parquet:
            source = (
                f"SELECT regexp_extract(filename, '{EXP_ID}', 1) AS exp_id, * "
                f"FROM read_parquet({quoted(parquet)}, filename=true, union_by_name=true)"
            )
        else:
            source = empty({"exp_id": "VARCHAR", **PREDICTION_TYPES, "filename": "VARCHAR"})
        self.con.execute(f"CREATE VIEW predictions AS {source}")

    def query(self, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        # a cursor per call, so concurrent requests never read each other's results
        return self.con.cursor().execute(sql, params or []).df()

    def has(self, exp_id: str) -> bool:
        return exp_id in self.folders

    def predictions_file(self, exp_id: str) -> Path | None:
        """The experiment's predictions.parquet, or None for a metrics-only experiment or an unknown id."""
        folder = self.folders.get(exp_id)
        path = folder / "predictions.parquet" if folder else None
        return path if path and path.is_file() else None


_current: Registry | None = None
_lock = threading.Lock()


def registry() -> Registry:
    """The registry of the lab the environment names, rebuilt when its files changed since the last call."""
    global _current
    runs, results = runs_dir(), results_dir()
    with _lock:
        current = _current
        if current is None or (current.runs, current.results, current.signature) != (
            runs,
            results,
            signature(runs, results),
        ):
            current = _current = Registry(runs, results)
    return current
