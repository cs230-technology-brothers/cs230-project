"""Download a source's pinned files into data/raw/<id>/."""

import hashlib
import urllib.request
from pathlib import Path

from rogue_data import RAW_DIR
from rogue_data.source import Source, UrlFile

USER_AGENT = "cs230-project-data-fetch"


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _download_url(item: UrlFile, target: Path) -> None:
    if target.exists() and _sha256(target) == item.sha256:
        return
    request = urllib.request.Request(item.url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != item.sha256:
        raise ValueError(f"{item.url}: expected sha256 {item.sha256}, got {digest}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def fetch(source: Source) -> None:
    """Download every file of the source, each checked against its pinned sha256."""
    raw = RAW_DIR / source.id
    for item in source.download:
        path = raw / item.filename
        _download_url(item, path)
        print(f"  {path.stat().st_size / 1e6:>10.1f} MB  {item.filename}")
