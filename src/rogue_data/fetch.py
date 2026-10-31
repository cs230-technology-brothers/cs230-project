"""Download a source's pinned files into data/raw/<id>/ and record their total size in the index."""

import hashlib
import urllib.request
from pathlib import Path

from rogue_data import RAW_DIR, index
from rogue_data.source import Source, UrlFile

USER_AGENT = "cs230-project-data-fetch"


def _download_url(item: UrlFile, target: Path) -> None:
    if target.exists() and index.sha256(target) == item.sha256:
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
    """Download every file of the source, each checked against its pinned sha256, and record the bytes."""
    raw = RAW_DIR / source.id
    total = 0
    for item in source.download:
        path = raw / item.filename
        _download_url(item, path)
        size = path.stat().st_size
        total += size
        print(f"  {size / 1e6:>10.1f} MB  {item.filename}")
    index.update(source.id, raw_bytes=total)
