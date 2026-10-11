"""Download a source's pinned files into data/raw/<id>/ and record how many bytes came down."""

import hashlib
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download

from rogue_data import RAW_DIR, index
from rogue_data.source import HfFiles, Source, UrlFile

USER_AGENT = "cs230-project-data-fetch"


def _download_url(item: UrlFile, target: Path) -> None:
    if target.exists() and index.sha256(target) == item.sha256:
        return
    request = urllib.request.Request(item.url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != item.sha256:
        raise ValueError(f"{item.url}: expected sha256 {item.sha256}, got {digest}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def _download(item: HfFiles | UrlFile, raw: Path) -> list[Path]:
    if isinstance(item, UrlFile):
        _download_url(item, raw / item.filename)
        return [raw / item.filename]
    local_dir = raw / item.subdir
    for path in item.paths:
        hf_hub_download(item.repo_id, path, repo_type="dataset", revision=item.revision, local_dir=local_dir)
    return [local_dir / path for path in item.paths]


def fetch(source: Source) -> None:
    """Download every file of the source; a UrlFile is checked against its pinned sha256, an HfFiles by its commit."""
    raw = RAW_DIR / source.id
    total = 0
    for item in source.download:
        for path in _download(item, raw):
            size = path.stat().st_size
            total += size
            print(f"  {size / 1e6:>10.1f} MB  {path.relative_to(raw).as_posix()}")
    index.update(source.id, raw_bytes=total)
