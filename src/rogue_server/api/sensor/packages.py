"""The sensor packages served at /downloads/sensor/, read from the mounted `SHA256SUMS` (architecture.md section 8).
Only a strictly named regular file with a checksum line is listed; nothing else in the directory is listed or served."""

import os
import re
import stat
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

CHECKSUMS = "SHA256SUMS"
MAX_CHECKSUMS_BYTES = 64 * 1024
# rogue-sensor-<version>-linux-<arch>.tar.gz; the same shape as the Caddy route's matcher.
PACKAGE = re.compile(
    r"rogue-sensor-(?P<version>[0-9A-Za-z][0-9A-Za-z._+~-]{0,63}?)-linux-(?P<arch>arm64|amd64)\.tar\.gz"
)
SUM_LINE = re.compile(r"(?P<sha256>[0-9a-f]{64}) [ *](?P<file>[^\s/\\]{1,200})")


@dataclass(frozen=True)
class Package:
    file: str
    version: str
    arch: str
    size: int
    sha256: str
    built_at: datetime


def _read_checksums(directory: Path) -> dict[str, str]:
    """file name to sha256 from `SHA256SUMS`; a missing, oversized or non-regular file or a bad line is ignored."""
    try:
        fd = os.open(directory / CHECKSUMS, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return {}
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_CHECKSUMS_BYTES:
            return {}
        text = handle.read(MAX_CHECKSUMS_BYTES).decode("utf-8", "replace")
    sums: dict[str, str] = {}
    for line in text.splitlines():
        match = SUM_LINE.fullmatch(line)
        if match:
            sums.setdefault(match["file"], match["sha256"])
    return sums


def _stat(directory: Path, name: str) -> os.stat_result | None:
    """The lstat of a regular file (not a symlink) directly inside `directory`, else None."""
    try:
        info = os.lstat(directory / name)
    except OSError:
        return None
    return info if stat.S_ISREG(info.st_mode) else None


def _order(package: Package) -> tuple[list[int], datetime, str, str]:
    """Numeric release part (`0.10.0` above `0.2.0`), then build time; the digits of `+g<commit>` never count."""
    base = re.match(r"\d+(?:\.\d+)*", package.version)
    release = [int(n) for n in base[0].split(".")] if base else []
    return release, package.built_at, package.arch, package.file


def open_download(directory: str, name: str) -> tuple[BinaryIO, int] | None:
    """An open handle and size for `SHA256SUMS` or a package file; None for any other name, a symlink or a non-file."""
    if not directory or not (name == CHECKSUMS or PACKAGE.fullmatch(name)):
        return None
    try:
        fd = os.open(Path(directory) / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    handle = None
    try:
        info = os.fstat(fd)
        if stat.S_ISREG(info.st_mode):
            handle = os.fdopen(fd, "rb")
    finally:
        if handle is None:
            os.close(fd)
    return (handle, info.st_size) if handle is not None else None


def list_packages(directory: str) -> list[Package]:
    """The packages named in `SHA256SUMS` that exist as files, newest first (version, then file mtime).
    Empty when unconfigured."""
    if not directory:
        return []
    root = Path(directory)
    found = []
    for name, sha256 in _read_checksums(root).items():
        match = PACKAGE.fullmatch(name)
        info = _stat(root, name) if match else None
        if match and info is not None:
            built_at = datetime.fromtimestamp(info.st_mtime, UTC)
            found.append(Package(name, match["version"], match["arch"], info.st_size, sha256, built_at))
    return sorted(found, key=_order, reverse=True)
