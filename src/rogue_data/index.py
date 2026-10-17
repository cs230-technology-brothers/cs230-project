"""The committed record of what was downloaded and what was built from it, one JSON file per source."""

import hashlib
import json
from pathlib import Path
from typing import Any

from rogue_data import INDEX_DIR


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(source_id: str) -> dict[str, Any]:
    path = INDEX_DIR / f"{source_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def update(source_id: str, **sections: Any) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    path = INDEX_DIR / f"{source_id}.json"
    path.write_text(json.dumps(read(source_id) | sections, indent=2, sort_keys=True) + "\n", encoding="utf-8")
