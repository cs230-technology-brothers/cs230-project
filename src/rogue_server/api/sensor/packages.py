"""The sensor packages the proxy serves at /downloads/sensor/, read from the mounted `SHA256SUMS` (architecture.md
section 8). Only a strictly named regular file with a checksum line is listed; nothing else in the directory is."""

import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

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


def _size(directory: Path, name: str) -> int | None:
    """The size of a regular file (not a symlink) directly inside `directory`, else None."""
    try:
        info = os.lstat(directory / name)
    except OSError:
        return None
    return info.st_size if stat.S_ISREG(info.st_mode) else None


def _newest_first(package: Package) -> tuple[list[int], str, str]:
    return [-int(n) for n in re.findall(r"\d+", package.version)], package.version, package.arch


def list_packages(directory: str) -> list[Package]:
    """The packages named in `SHA256SUMS` that exist as files, newest version first. Empty when unconfigured."""
    if not directory:
        return []
    root = Path(directory)
    found = []
    for name, sha256 in _read_checksums(root).items():
        match = PACKAGE.fullmatch(name)
        size = _size(root, name) if match else None
        if match and size is not None:
            found.append(Package(name, match["version"], match["arch"], size, sha256))
    return sorted(found, key=_newest_first)
