"""Readers for the file formats sources come in, plus the stable hash adapters use for ids and group keys."""

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


def rank(key: str) -> str:
    """The sha1 hex digest of the key, the same on every machine."""
    return hashlib.sha1(key.encode()).hexdigest()


def read_parquet(path: Path) -> Iterator[dict[str, Any]]:
    """Yield rows as dicts one batch at a time, so a multi-gigabyte file never sits in memory."""
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
        yield from batch.to_pylist()
