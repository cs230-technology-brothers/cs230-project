"""The agent's spool (architecture.md section 3, "Spool and shipping"): one SQLite file in the state directory.

Only redacted text is ever written here: the pipeline scrubs before it hands an event over. Tables:

- `events`: redacted events not yet in a batch, oldest first.
- `sessions`: the latest header of every session (with `ended_at` once closed); `dirty` until a batch carries it.
- `batches`: formed batches, the exact gzip body, so every retry is byte-identical (also after a restart).
- `quarantine`: bodies the server refused with a 4xx, kept for inspection (capped).
- `meta`: counters and status (JSON values).
- `state`: process and session tables (no text), to rebuild sessions after a restart.

Caps: `max_bytes` / `max_events` over unbatched events and pending batches; the oldest data goes first and is counted
in `spool_dropped`. Everything older than `max_age_s` expires the same way.
"""

import gzip
import json
import os
import sqlite3
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from rogue_sensor.build import encode

FILE_MODE = 0o600
SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, created REAL NOT NULL,
    size INTEGER NOT NULL, body TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS events_session ON events (session_id);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY, header TEXT NOT NULL, dirty INTEGER NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT UNIQUE NOT NULL, created REAL NOT NULL,
    sessions INTEGER NOT NULL, events INTEGER NOT NULL, size INTEGER NOT NULL, body BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS quarantine (
    batch_id TEXT PRIMARY KEY, at REAL NOT NULL, status INTEGER NOT NULL, code TEXT NOT NULL,
    sessions INTEGER NOT NULL, events INTEGER NOT NULL, body BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS state (kind TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY (kind, key));
"""


def _dump(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


class Spool:
    def __init__(
        self,
        path: Path,
        *,
        max_bytes: int = 128 << 20,
        max_events: int = 500_000,
        max_age_s: float = 7 * 86400,
        quarantine_keep: int = 20,
        quarantine_bytes: int = 8 << 20,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.path = path
        self.max_bytes = max_bytes
        self.max_events = max_events
        self.max_age_s = max_age_s
        self.quarantine_keep = quarantine_keep
        self.quarantine_bytes = quarantine_bytes
        self.clock = clock
        self._usage_at_enforce: tuple[int, int] | None = None  # (events, bytes) after the last enforce
        self._added = (0, 0)  # (events, bytes) committed since; an upper bound, shipping only lowers usage
        # Create the file 0600 first: SQLite gives its -wal and -shm files the mode of the database file.
        os.close(os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, FILE_MODE))
        self.db = sqlite3.connect(path, timeout=10.0, isolation_level=None, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA secure_delete=ON")  # dropped rows are zeroed, not left in free pages
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # -- meta and state --------------------------------------------------------------------------------------------

    def get(self, key: str, default: Any = None) -> Any:
        row = self.db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def put(self, key: str, value: Any) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, _dump(value)))

    def bump(self, key: str, by: int = 1) -> None:
        if by:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                self.put(key, int(self.get(key, 0)) + by)

    def load_state(self, kind: str) -> dict[str, Any]:
        rows = self.db.execute("SELECT key, value FROM state WHERE kind = ?", (kind,))
        return {key: json.loads(value) for key, value in rows}

    # -- the pipeline side -----------------------------------------------------------------------------------------

    def commit(
        self,
        *,
        events: Iterable[tuple[str, dict[str, Any]]] = (),
        sessions: Iterable[dict[str, Any]] = (),
        state: Iterable[tuple[str, str, Any]] = (),
        meta: dict[str, Any] | None = None,
    ) -> None:
        """One transaction: new events (session_id, event), session headers, state rows (kind, key, value or None to
        delete) and meta values."""
        now = self.clock()
        added_events = added_bytes = 0
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            for session_id, event in events:
                body = _dump(event)
                self.db.execute(
                    "INSERT INTO events (session_id, created, size, body) VALUES (?, ?, ?, ?)",
                    (session_id, now, len(body), body),
                )
                added_events, added_bytes = added_events + 1, added_bytes + len(body)
            for header in sessions:
                self.db.execute(
                    "INSERT OR REPLACE INTO sessions (session_id, header, dirty, updated) VALUES (?, ?, 1, ?)",
                    (header["session_id"], _dump(header), now),
                )
            for kind, key, value in state:
                if value is None:
                    self.db.execute("DELETE FROM state WHERE kind = ? AND key = ?", (kind, key))
                else:
                    self.db.execute(
                        "INSERT OR REPLACE INTO state (kind, key, value) VALUES (?, ?, ?)", (kind, key, _dump(value))
                    )
            for key, value in (meta or {}).items():
                self.put(key, value)
        if added_events:
            self._added = (self._added[0] + added_events, self._added[1] + added_bytes)
            base = self._usage_at_enforce
            if base is None or base[0] + self._added[0] > self.max_events or base[1] + self._added[1] > self.max_bytes:
                self.enforce()

    def enforce(self) -> int:
        """Apply the age and size caps, oldest first. Returns the number of events dropped (also added to
        `spool_dropped`)."""
        now = self.clock()
        dropped = 0
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            cutoff = now - self.max_age_s
            dropped += self.db.execute("DELETE FROM events WHERE created < ?", (cutoff,)).rowcount
            for (count,) in self.db.execute("SELECT events FROM batches WHERE created < ?", (cutoff,)).fetchall():
                dropped += count
            self.db.execute("DELETE FROM batches WHERE created < ?", (cutoff,))
            self.db.execute("DELETE FROM quarantine WHERE at < ?", (cutoff,))
            self.db.execute("DELETE FROM sessions WHERE dirty = 0 AND updated < ?", (cutoff,))
            while True:  # batches are formed from the oldest events, so they go first
                events, size = self._usage()
                if events <= self.max_events and size <= self.max_bytes:
                    break
                oldest = self.db.execute("SELECT id, events FROM batches ORDER BY id LIMIT 1").fetchone()
                if oldest is None:
                    break
                self.db.execute("DELETE FROM batches WHERE id = ?", (oldest[0],))
                dropped += oldest[1]
            events, size = self._usage()
            excess_events, excess_bytes = events - self.max_events, size - self.max_bytes
            cut, count, freed = None, 0, 0
            if excess_events > 0 or excess_bytes > 0:
                for row_id, row_size in self.db.execute("SELECT id, size FROM events ORDER BY id"):
                    if count >= excess_events and freed >= excess_bytes:
                        break
                    cut, count, freed = row_id, count + 1, freed + row_size
            if cut is not None:
                dropped += self.db.execute("DELETE FROM events WHERE id <= ?", (cut,)).rowcount
            if dropped:
                self.put("spool_dropped", int(self.get("spool_dropped", 0)) + dropped)
            self._usage_at_enforce, self._added = self._usage(), (0, 0)
        return dropped

    def _usage(self) -> tuple[int, int]:
        events, size = self.db.execute("SELECT COUNT(*), COALESCE(SUM(size), 0) FROM events").fetchone()
        batched, batch_size = self.db.execute(
            "SELECT COALESCE(SUM(events), 0), COALESCE(SUM(size), 0) FROM batches"
        ).fetchone()
        return events + batched, size + batch_size

    # -- the shipper side ------------------------------------------------------------------------------------------

    def pending_batch(self) -> tuple[str, bytes] | None:
        row = self.db.execute("SELECT batch_id, body FROM batches ORDER BY id LIMIT 1").fetchone()
        return (row[0], bytes(row[1])) if row else None

    def ready(self, *, events: int, size: int, age_s: float) -> bool:
        """Whether a batch should be formed: enough events or bytes, or anything waiting longer than `age_s`."""
        count, total, oldest = self.db.execute(
            "SELECT COUNT(*), COALESCE(SUM(size), 0), MIN(created) FROM events"
        ).fetchone()
        if count >= events or total >= size:
            return True
        cutoff = self.clock() - age_s
        if oldest is not None and oldest <= cutoff:
            return True
        dirty = self.db.execute("SELECT MIN(updated) FROM sessions WHERE dirty = 1").fetchone()[0]
        return dirty is not None and dirty <= cutoff

    def form_batch(
        self,
        make: Callable[[list[dict[str, Any]]], dict[str, Any]],
        *,
        max_events: int,
        max_sessions: int,
        max_bytes: int,
        empty: bool = False,
    ) -> tuple[str, bytes] | None:
        """Move the oldest events (and the dirty session headers) into one stored batch. `make(sessions)` builds the
        envelope. None when there is nothing to send, unless `empty` (a heartbeat batch).

        A header is added only together with something that fits after it: a session's first event, or (for a dirty
        session with no events left in the spool) the header alone. The first event always goes in, so one event
        larger than `max_bytes` cannot block the spool. A session whose events wait for a later batch is not sent
        empty now: its header goes with those events."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            chosen: dict[str, dict[str, Any]] = {}
            used: list[int] = []
            size = 0
            for row_id, session_id, row_size, body in self.db.execute(
                "SELECT id, session_id, size, body FROM events ORDER BY id LIMIT ?", (max_events,)
            ):
                new: dict[str, Any] | None = None
                if session_id not in chosen:
                    if len(chosen) >= max_sessions:
                        break
                    new = self._header(session_id)
                    if new is None:  # cannot happen: the pipeline writes the header with the first event
                        continue
                header_size = len(_dump(new)) if new is not None else 0
                if used and size + header_size + row_size > max_bytes:
                    break
                if new is not None:
                    chosen[session_id] = {**new, "events": []}
                chosen[session_id]["events"].append(json.loads(body))
                used.append(row_id)
                size += header_size + row_size
            for session_id, header in self.db.execute(
                "SELECT session_id, header FROM sessions WHERE dirty = 1"
                " AND NOT EXISTS (SELECT 1 FROM events WHERE events.session_id = sessions.session_id)"
            ):
                if session_id in chosen:
                    continue
                if len(chosen) >= max_sessions:
                    break
                if chosen and size + len(header) > max_bytes:
                    continue
                chosen[session_id] = {**json.loads(header), "events": []}
                size += len(header)
            if not chosen and not empty:
                return None
            batch = make(list(chosen.values()))
            body = encode(batch)
            self.db.executemany("DELETE FROM events WHERE id = ?", [(row_id,) for row_id in used])
            self.db.executemany("UPDATE sessions SET dirty = 0 WHERE session_id = ?", [(sid,) for sid in chosen])
            self.db.execute(
                "INSERT INTO batches (batch_id, created, sessions, events, size, body) VALUES (?, ?, ?, ?, ?, ?)",
                (batch["batch_id"], self.clock(), len(chosen), len(used), len(body), body),
            )
        return batch["batch_id"], body

    def _header(self, session_id: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT header FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def drop_batch(self, batch_id: str) -> None:
        self.db.execute("DELETE FROM batches WHERE batch_id = ?", (batch_id,))

    def drop_batches_not_for(self, host_id: str) -> int:
        """Batches formed for another host id (before a re-enrollment) would be refused; drop and count them."""
        dropped = 0
        rows = self.db.execute("SELECT batch_id, events, body FROM batches").fetchall()
        for batch_id, events, body in rows:
            if _batch_host(bytes(body)) != host_id:
                self.drop_batch(batch_id)
                dropped += events
        if dropped:
            self.bump("spool_dropped", dropped)
        return dropped

    def quarantine(self, batch_id: str, status: int, code: str, *, sessions: int, events: int) -> None:
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute("SELECT body FROM batches WHERE batch_id = ?", (batch_id,)).fetchone()
            body = bytes(row[0]) if row else b""
            self.db.execute(
                "INSERT OR REPLACE INTO quarantine (batch_id, at, status, code, sessions, events, body)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (batch_id, self.clock(), status, code, sessions, events, body),
            )
            self.db.execute("DELETE FROM batches WHERE batch_id = ?", (batch_id,))
            self.put("quarantined_events", int(self.get("quarantined_events", 0)) + events)
            rows = self.db.execute("SELECT batch_id, LENGTH(body) FROM quarantine ORDER BY at DESC").fetchall()
            total = 0
            for index, (old_id, length) in enumerate(rows):
                total += length
                if index >= self.quarantine_keep or (index > 0 and total > self.quarantine_bytes):
                    self.db.execute("DELETE FROM quarantine WHERE batch_id = ?", (old_id,))

    def summary(self) -> dict[str, Any]:
        events, size = self.db.execute("SELECT COUNT(*), COALESCE(SUM(size), 0) FROM events").fetchone()
        batches = self.db.execute("SELECT COUNT(*) FROM batches").fetchone()[0]
        quarantined = self.db.execute("SELECT COUNT(*) FROM quarantine").fetchone()[0]
        return {"events": events, "event_bytes": size, "batches": batches, "quarantine": quarantined}


def _batch_host(body: bytes) -> str | None:
    try:
        return json.loads(gzip.decompress(body)).get("host_id")
    except (OSError, ValueError, AttributeError):
        return None
