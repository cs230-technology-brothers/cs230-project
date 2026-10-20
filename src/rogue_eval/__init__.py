"""Score experiments, compare them, and check the pre-registered decision rules against the evidence they leave.

Paths are relative to the repo root, like rogue_data; each has an environment override read at call time.
"""

import os
import subprocess
from pathlib import Path


def _env_dir(name: str, default: str) -> Path:
    return Path(os.environ.get(name) or default)


def runs_dir() -> Path:
    """One folder per experiment, runs/<exp_id>/, and caches under runs/_<name>/; gitignored."""
    return _env_dir("ROGUE_RUNS", "runs")


def results_dir() -> Path:
    """Committed: results.csv, ledger.csv and sealed.json."""
    return _env_dir("ROGUE_RESULTS", "results")


def decisions_dir() -> Path:
    """Committed: gates.toml, the pre-registered rules, and log.md, the decisions taken."""
    return _env_dir("ROGUE_DECISIONS", "decisions")


def lab_data_dir() -> Path:
    """The parent of splits/, examples/ and pairs/, which rogue_examples writes."""
    return _env_dir("ROGUE_LAB_DATA", "data")


def gates_path() -> Path:
    return decisions_dir() / "gates.toml"


def git(*args: str, cwd: Path | None = None) -> str | None:
    """A git command's stripped output, or None outside a repository or without git."""
    try:
        done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    except OSError:
        return None
    return done.stdout.strip() if done.returncode == 0 else None
