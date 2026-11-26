"""The client's state directory (architecture.md section 3, "Token storage"): the host token, the cached
`/ingest/config`, batches not yet delivered and the quarantine records. Directory 0700, files 0600, every write atomic
(temp file, fsync, rename, fsync of the directory).

A directory is created with mode 0700 only when it is new. An existing one is never chmod-ed (a `--state-dir $HOME`
must not be tightened behind the user's back): it is refused if it is a symlink, belongs to another user or is
accessible to group or others.
"""

import errno
import json
import os
import stat
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DIR_MODE = 0o700
FILE_MODE = 0o600
QUARANTINE_KEEP = 20


class StateError(Exception):
    pass


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def check_dir(path: Path) -> None:
    """Refuse a symlink, a non-directory, a directory of another user and one open to group or others."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise StateError(f"the state directory {path} is a symlink; use a real directory") from None
        raise StateError(f"cannot open the state directory {path}: {error.strerror}") from None
    try:
        info = os.fstat(fd)
    finally:
        os.close(fd)
    if not stat.S_ISDIR(info.st_mode):
        raise StateError(f"{path} is not a directory")
    if info.st_uid != os.getuid():
        raise StateError(f"the state directory {path} belongs to another user")
    if info.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise StateError(
            f"the state directory {path} is accessible to group or others (mode {stat.S_IMODE(info.st_mode):04o});"
            " use a new directory or chmod it to 0700 yourself"
        )


def ensure_dir(path: Path) -> None:
    """Create `path` (0700) if it is new, then check it either way."""
    try:
        os.mkdir(path, DIR_MODE)
    except FileExistsError:
        pass
    except FileNotFoundError:
        path.parent.mkdir(parents=True, exist_ok=True)
        ensure_dir(path)
        return
    else:
        os.chmod(path, DIR_MODE)  # new: the umask must not have narrowed it, nor anything widened it
        fsync_dir(path.parent)
    check_dir(path)


def write_private(path: Path, data: bytes) -> None:
    """Write via a 0600 temp file in the same directory, then rename: a crash leaves the old file or the new one."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, FILE_MODE)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        fsync_dir(path.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class State:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.pending_dir = root / "pending"
        self.quarantine_dir = root / "quarantine"

    def open(self) -> None:
        for directory in (self.root, self.pending_dir, self.quarantine_dir):
            ensure_dir(directory)

    def _read_json(self, name: str) -> dict[str, Any] | None:
        path = self.root / name
        try:
            data = json.loads(path.read_bytes())
        except FileNotFoundError:
            return None
        except ValueError:
            raise StateError(f"{name} in the state directory is not valid JSON") from None
        if not isinstance(data, dict):
            raise StateError(f"{name} in the state directory is not a JSON object")
        return data

    def _write_json(self, name: str, data: dict[str, Any]) -> None:
        write_private(self.root / name, json.dumps(data, sort_keys=True).encode())

    def load_host(self) -> dict[str, Any] | None:
        return self._read_json("host.json")

    def save_host(self, host: dict[str, Any]) -> None:
        self._write_json("host.json", host)

    def forget_config(self) -> None:
        """Remove the cached server config."""
        (self.root / "config.json").unlink(missing_ok=True)
        fsync_dir(self.root)

    def forget_enrollment(self) -> None:
        """Remove the host token and the cached server config, e.g. when enrollment has to be undone."""
        (self.root / "host.json").unlink(missing_ok=True)
        self.forget_config()

    def load_config(self) -> dict[str, Any] | None:
        return self._read_json("config.json")

    def save_config(self, config: dict[str, Any]) -> None:
        self._write_json("config.json", config)

    def save_pending(self, batch_id: str, body: bytes) -> None:
        """The exact gzip body, stored before the first send so every retry (also after a crash) is byte-identical."""
        write_private(self.pending_dir / f"{batch_id}.json.gz", body)

    def pending(self) -> list[tuple[str, bytes]]:
        found = []
        for path in sorted(self.pending_dir.glob("*.json.gz"), key=lambda p: p.stat().st_mtime_ns):
            found.append((path.name.removesuffix(".json.gz"), path.read_bytes()))
        return found

    def drop_pending(self, batch_id: str) -> None:
        (self.pending_dir / f"{batch_id}.json.gz").unlink(missing_ok=True)

    def quarantine(self, batch_id: str, status: int, code: str, *, sessions: int, events: int) -> None:
        """A record of the rejected batch: reason code and counts only, never its text."""
        record = {
            "batch_id": batch_id,
            "status": status,
            "code": code,
            "sessions": sessions,
            "events": events,
            "at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        }
        write_private(self.quarantine_dir / f"{batch_id}.json", json.dumps(record).encode())
        self.drop_pending(batch_id)
        records = sorted(self.quarantine_dir.glob("*.json"), key=lambda p: p.stat().st_mtime_ns)
        for old in records[:-QUARANTINE_KEEP]:
            old.unlink(missing_ok=True)
