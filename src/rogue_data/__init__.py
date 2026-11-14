"""Fetch pinned third-party datasets and normalize them to one row per command typed into the terminal."""

from pathlib import Path

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"  # downloads, never committed
INDEX_DIR = DATA_DIR / "index"  # checksums and row counts per source, committed
PROCESSED_DIR = DATA_DIR / "processed"  # normalized rows we may redistribute, committed through Git LFS
LOCAL_DIR = DATA_DIR / "local"  # normalized rows we may not redistribute, never committed
SNAPSHOT_DIR = DATA_DIR / "snapshots"  # frozen copies of live APIs, committed and pinned by RepoFile
