"""Download a source's pinned files into data/raw/<id>/ and record their total size in the index."""

import hashlib
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download

from rogue_data import RAW_DIR, SNAPSHOT_DIR, index
from rogue_data.source import HfFiles, RepoFile, Source, UrlFile, snapshotter

USER_AGENT = "cs230-project-data-fetch"


def _checked(data: bytes, sha256: str, name: str) -> bytes:
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise ValueError(f"{name}: expected sha256 {sha256}, got {digest}")
    return data


def read_url(item: UrlFile) -> bytes:
    """The bytes at the pinned URL, once they match its sha256."""
    request = urllib.request.Request(item.url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return _checked(response.read(), item.sha256, item.url)


def _download_url(item: UrlFile, target: Path) -> None:
    if target.exists() and index.sha256(target) == item.sha256:
        return
    data = read_url(item)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def _copy_repo_file(item: RepoFile, target: Path) -> None:
    data = _checked(Path(item.path).read_bytes(), item.sha256, item.path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def _download(item: HfFiles | UrlFile | RepoFile, raw: Path) -> list[Path]:
    if isinstance(item, UrlFile):
        _download_url(item, raw / item.filename)
        return [raw / item.filename]
    if isinstance(item, RepoFile):
        target = raw / Path(item.path).name
        _copy_repo_file(item, target)
        return [target]
    local_dir = raw / item.subdir
    for path in item.paths:
        hf_hub_download(item.repo_id, path, repo_type="dataset", revision=item.revision, local_dir=local_dir)
    return [local_dir / path for path in item.paths]


def fetch(source: Source) -> None:
    """Download every file of the source; a UrlFile or RepoFile is checked against its pinned sha256, an HfFiles by
    its commit."""
    raw = RAW_DIR / source.id
    total = 0
    for item in source.download:
        for path in _download(item, raw):
            size = path.stat().st_size
            total += size
            print(f"  {size / 1e6:>10.1f} MB  {path.relative_to(raw).as_posix()}")
    index.update(source.id, raw_bytes=total)


def snapshot(source_id: str) -> None:
    """Freeze the live API a source reads into data/snapshots/<id>/, and print each file's sha256 for its RepoFile."""
    take = snapshotter(source_id)
    out = SNAPSHOT_DIR / source_id
    out.mkdir(parents=True, exist_ok=True)
    for path in take(out):
        print(f"  {path.stat().st_size / 1e6:>10.1f} MB  {path.as_posix()}  sha256 {index.sha256(path)}")
