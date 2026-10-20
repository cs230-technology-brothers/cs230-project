"""Turn the built tables into what a model reads: recipes, filters, the frozen split, test packs, serialized examples
and rule-based flip pairs.

Paths are relative to the repository root, like rogue_data. ROGUE_DATA names the parquet directories to read and
ROGUE_LAB_DATA the parent of splits/, examples/ and pairs/ (default data).
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

CONFIG_DIR = Path("configs")  # splits/<name>.toml and recipes/<name>.toml
LAB_ENV = "ROGUE_LAB_DATA"
RANK_SPAN = 16**15  # rank() / RANK_SPAN lies in [0, 1)


def lab_dir() -> Path:
    return Path(os.environ.get(LAB_ENV) or "data")


def digest(value: Any) -> str:
    """The first 12 hex characters of the sha256 of a JSON-serializable value, the same on every machine."""
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def rank(*parts: object) -> int:
    """A stable pseudo-random integer below RANK_SPAN for ordering and bucketing: the sha256 of the parts joined by
    ':'."""
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:15], 16)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n", "utf-8")
