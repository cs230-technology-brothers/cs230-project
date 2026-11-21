"""The batch store of architecture.md section 4: re-scrub, then one transaction that writes sessions, events and
their context, the `unscored` score rows and the job rows.

Nothing here logs or echoes command text. The only thing that is ever recorded about a quarantined event is its
session id, its seq and the scrubber kinds that matched.
"""

import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import Connection, Engine, text

from rogue_server import jobs, scrub
from rogue_server.api.ingest.auth import audit
from rogue_server.api.ingest.errors import IngestError, retry_later
from rogue_server.api.ingest.schema import Batch
from rogue_server.scrubpool import BudgetExhaustedError, PoolBusyError, ScrubPool, ScrubResult
from rogue_server.settings import Settings

MAX_HOPS = 32
BATCHES_PER_MINUTE = 60
SCORED_KINDS = ("typed_line", "shell_c")
TIMEOUT_TEXT = "<REDACTED:scrub_timeout>"
Key = tuple[str, int]  # (session_id, seq)


@dataclass(frozen=True)
class Release:
    tag: str
    runtime: str
    scrubber_version: str


def active_release(conn: Connection, settings: Settings) -> Release:
    """The scoring tag, runtime and scrubber version. Before the worker has activated a release (phase 1), the
    scrubber adapter's version and the configured tag stand in."""
    row = conn.execute(
        text("SELECT r.tag, a.runtime, r.scrubber_version FROM active_release a JOIN model_releases r ON r.tag = a.tag")
    ).one_or_none()
    if row is not None:
        return Release(row.tag, row.runtime, row.scrubber_version)
    return Release(settings.rogue_model_release or "unreleased", "cpu-fp32", scrub.SCRUBBER_VERSION)


def batch_retry_after(conn: Connection, host_id: str) -> int | None:
    """Seconds until the host may send again, when it already sent BATCHES_PER_MINUTE in the last minute."""
    count, oldest = conn.execute(
        text(
            "SELECT count(*), CAST(CEIL(EXTRACT(EPOCH FROM min(received_at) + interval '1 minute' - now())) AS int)"
            " FROM ingest_batches WHERE host_id = :host AND received_at > now() - interval '1 minute'"
        ),
        {"host": host_id},
    ).one()
    return max(1, oldest or 1) if count >= BATCHES_PER_MINUTE else None


def check_batch_rate(engine: Engine, host_id: str) -> None:
    with engine.connect() as conn:
        wait = batch_retry_after(conn, host_id)
    if wait is not None:
        raise retry_later(429, "rate_limited", wait)


def stored_response(engine: Engine, batch_id: UUID, host_id: str) -> dict[str, Any] | None:
    with engine.connect() as conn:
        return _stored_response(conn, batch_id, host_id)


def _stored_response(conn: Connection, batch_id: UUID, host_id: str) -> dict[str, Any] | None:
    row = conn.execute(
        text("SELECT host_id, response FROM ingest_batches WHERE batch_id = :id"), {"id": batch_id}
    ).one_or_none()
    if row is None:
        return None
    if str(row.host_id) != host_id:
        raise IngestError(422, "batch_id_in_use")
    return row.response


@dataclass
class Node:
    """An event of this batch, or a stored event met while walking causes."""

    session_id: str
    seq: int
    kind: str
    is_shell: bool
    cause: Key | None
    id: int | None = None
    new: bool = False
    wave: int = 0
    target: "Node | None" = None
    text: str = ""
    status: str = "ok"
    reason: str | None = None
    hit_kinds: list[str] = field(default_factory=list)
    session_pk: int = 0
    payload: Any = None


class _Walker:
    def __init__(self, conn: Connection, host_id: str) -> None:
        self.conn = conn
        self.host_id = host_id
        self.registry: dict[Key, Node] = {}
        self.missing: set[Key] = set()

    def resolve(self, key: Key) -> Node | None:
        node = self.registry.get(key)
        if node is None and key not in self.missing:
            row = self.conn.execute(
                text(
                    "SELECT e.id, e.kind, c.cause_session_id, c.cause_seq, c.is_shell FROM events e"
                    " JOIN sessions s ON s.id = e.session_pk LEFT JOIN event_context c ON c.event_id = e.id"
                    " WHERE s.host_id = :host AND s.session_id = :sid AND e.seq = :seq"
                ),
                {"host": self.host_id, "sid": key[0], "seq": key[1]},
            ).one_or_none()
            if row is None:
                self.missing.add(key)
                return None
            node = _stored(key, row.id, row.kind, row.cause_session_id, row.cause_seq, row.is_shell)
            self.registry[key] = node
        return node

    def nest_target(self, cause: Key) -> Node | None:
        """The unit a `shell_c` is nested in: reached through shell `exec`s only, in at most MAX_HOPS hops."""
        key = cause
        for _ in range(MAX_HOPS):
            node = self.resolve(key)
            if node is None:
                return None
            if node.kind in SCORED_KINDS:
                return node
            if not node.is_shell or node.cause is None:
                return None
            key = node.cause
        return None


def _stored(key: Key, event_id: int, kind: str, cause_sid: Any, cause_seq: int | None, is_shell: bool | None) -> Node:
    cause = None if cause_seq is None else (str(cause_sid) if cause_sid is not None else key[0], cause_seq)
    return Node(session_id=key[0], seq=key[1], kind=kind, is_shell=bool(is_shell), cause=cause, id=event_id)


def rescrub(engine: Engine, settings: Settings, pool: ScrubPool, host_id: str, batch: Batch) -> list[ScrubResult]:
    """Re-scrub a batch. When the 5 s batch budget runs out the batch is refused (503, nothing stored) so the sensor
    resends it; the Nth attempt of one batch_id (`ROGUE_SCRUB_BUDGET_RETRIES`) is taken as it stands instead, with the
    events not finished in time marked `skipped`, so a host cannot be stalled by its own slow input."""
    key = _refusal_key(host_id, batch.batch_id)
    final = _budget_refusals(engine, key) + 1 >= settings.rogue_scrub_budget_retries
    try:
        return pool.scrub_batch(
            host_id, [event.text for session in batch.sessions for event in session.events], partial_ok=final
        )
    except PoolBusyError:
        raise retry_later(503, "busy", 5) from None
    except BudgetExhaustedError:  # nothing was stored, so the sensor can resend the whole batch
        _count_budget_refusal(engine, host_id, key)
        raise retry_later(503, "scrub_budget", 10) from None


def _refusal_key(host_id: str, batch_id: UUID) -> str:
    return f"scrubbudget:{host_id}:{batch_id}"


def _budget_refusals(engine: Engine, key: str) -> int:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT COALESCE(sum(hits), 0) FROM rate_limits WHERE key = :key"), {"key": key}
        ).scalar_one()


def _count_budget_refusal(engine: Engine, host_id: str, key: str) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO rate_limits (key, window_start, hits) VALUES (:key, date_trunc('hour', now()), 1)"
                " ON CONFLICT (key, window_start) DO UPDATE SET hits = rate_limits.hits + 1"
            ),
            {"key": key},
        )
        conn.execute(
            text("UPDATE hosts SET scrub_budget_refusals = scrub_budget_refusals + 1 WHERE id = :host"),
            {"host": host_id},
        )


def iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def store_batch(
    engine: Engine,
    settings: Settings,
    host_id: str,
    batch: Batch,
    scrubbed: list[ScrubResult],
    ip: str | None,
) -> tuple[int, dict[str, Any]]:
    """200 with the first response of a known batch (or a heartbeat), 202 for a new batch."""
    now = datetime.now(UTC)
    with engine.begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:host, 0))"), {"host": host_id})
        prior = _stored_response(conn, batch.batch_id, host_id)
        if prior is not None:
            return 200, prior
        wait = batch_retry_after(conn, host_id)
        if wait is not None:
            raise retry_later(429, "rate_limited", wait)
        release = active_release(conn, settings)
        mismatch = batch.scrubber_version != release.scrubber_version
        n_events = sum(len(s.events) for s in batch.sessions)
        inserted = conn.execute(
            text(
                "INSERT INTO ingest_batches (batch_id, host_id, scrubber_version, n_sessions, n_events)"
                " VALUES (:id, :host, :scrubber, :sessions, :events) ON CONFLICT (batch_id) DO NOTHING"
                " RETURNING batch_id"
            ),
            {
                "id": batch.batch_id,
                "host": host_id,
                "scrubber": batch.scrubber_version,
                "sessions": len(batch.sessions),
                "events": n_events,
            },
        ).one_or_none()
        if inserted is None:  # another host's request won the id while the per-host lock did not cover it
            prior = _stored_response(conn, batch.batch_id, host_id)
            if prior is None:
                raise retry_later(503, "busy", 1)
            return 200, prior
        walker = _Walker(conn, host_id)
        touched, accepted, duplicates, unresolved, late = _write_events(
            conn, walker, batch, host_id, scrubbed, mismatch, release
        )
        quarantined = [
            {"session_id": n.session_id, "seq": n.seq, "kinds": n.hit_kinds}
            for n in sorted(walker.registry.values(), key=lambda n: (n.session_id, n.seq))
            if n.new and n.status == "quarantined"
        ]
        unscored = Counter(n.reason for n in walker.registry.values() if n.new and n.reason and n.kind in SCORED_KINDS)
        for session_pk in touched:
            jobs.enqueue_score_session(conn, session_pk)
        skew = (now - batch.sent_at).total_seconds()
        previous_ip = conn.execute(text("SELECT last_ip FROM hosts WHERE id = :host"), {"host": host_id}).scalar()
        if previous_ip is not None and previous_ip != ip:
            audit(
                conn,
                "host.ip_changed",
                actor_type="host",
                actor_id=host_id,
                target_type="host",
                target_id=host_id,
                ip=ip,
                detail={"previous_ip": previous_ip},
            )
        conn.execute(
            text(
                "UPDATE hosts SET last_seen_at = now(), last_ip = :ip, sensor_version = :sensor,"
                " scrubber_version = :scrubber, capture_stats = CAST(:stats AS jsonb), clock_skew_s = :skew,"
                " late_redactions = late_redactions + :late, unresolved_causes = unresolved_causes + :unresolved,"
                " scrub_timeouts = scrub_timeouts + :timeouts WHERE id = :host"
            ),
            {
                "timeouts": sum(1 for n in walker.registry.values() if n.new and n.reason == "scrub_timeout"),
                "ip": ip,
                "sensor": batch.sensor_version,
                "scrubber": batch.scrubber_version,
                "stats": batch.capture_stats.model_dump_json(),
                "skew": skew,
                "late": late,
                "unresolved": unresolved,
                "host": host_id,
            },
        )
        response: dict[str, Any] = {
            "batch_id": str(batch.batch_id),
            "accepted": accepted,
            "duplicates": duplicates,
            "quarantined": quarantined,
            "unscored": dict(unscored),
            "unresolved_causes": unresolved,
            "server_time": iso(datetime.now(UTC)),
        }
        conn.execute(
            text(
                "UPDATE ingest_batches SET n_duplicates = :dup, response = CAST(:response AS jsonb)"
                " WHERE batch_id = :id"
            ),
            {"dup": duplicates, "response": json.dumps(response), "id": batch.batch_id},
        )
        if quarantined:
            audit(
                conn,
                "ingest.quarantined",
                actor_type="host",
                actor_id=host_id,
                target_type="host",
                target_id=host_id,
                ip=ip,
                detail={"batch_id": str(batch.batch_id), "events": len(quarantined)},
            )
    return (200 if not batch.sessions else 202), response


def _write_events(
    conn: Connection,
    walker: _Walker,
    batch: Batch,
    host_id: str,
    scrubbed: list[ScrubResult],
    mismatch: bool,
    release: Release,
) -> tuple[list[int], int, int, int, int]:
    pk_by_sid: dict[str, int] = {}
    for session in batch.sessions:
        pk_by_sid[str(session.session_id)] = _upsert_session(conn, host_id, session)
    stored = _stored_keys(conn, walker, pk_by_sid, batch)
    results = iter(scrubbed)
    new_nodes: list[Node] = []
    duplicates = unresolved = late = 0
    for session in batch.sessions:
        sid = str(session.session_id)
        for event in session.events:
            result = next(results)
            key = (sid, event.seq)
            if key in stored:
                duplicates += 1
                continue
            cause: Key | None = None
            if event.cause is not None:
                cause = (str(event.cause.session_id) if event.cause.session_id is not None else sid, event.cause.seq)
            node = Node(
                session_id=sid,
                seq=event.seq,
                kind=event.kind,
                is_shell=bool(event.is_shell),
                cause=cause,
                new=True,
                session_pk=pk_by_sid[sid],
                payload=event,
            )
            _judge(node, result, mismatch)
            if node.reason == "late_redaction":
                late += 1
            if cause is not None:
                if walker.resolve(cause) is None:
                    unresolved += 1
                elif event.kind == "shell_c":
                    node.target = walker.nest_target(cause)
                    if node.target is not None:
                        node.wave = 0 if node.target.id is not None else node.target.wave + 1
            walker.registry[key] = node
            new_nodes.append(node)
    _insert_events(conn, new_nodes, batch.batch_id)
    _insert_unscored(conn, new_nodes, release)
    touched = _update_sessions(conn, new_nodes)
    return touched, len(new_nodes), duplicates, unresolved, late


def _judge(node: Node, result: ScrubResult, mismatch: bool) -> None:
    """Decide the stored text, status and reason of one event from its re-scrub result."""
    event = node.payload
    if result.timed_out or result.skipped:
        reason = "scrub_timeout" if result.timed_out else "scrub_budget"
        node.text, node.status, node.reason = TIMEOUT_TEXT, "quarantined", reason
        node.hit_kinds = [reason]
    elif result.counts or result.text != event.text:
        node.text, node.status, node.reason = result.text, "quarantined", "late_redaction"
        node.hit_kinds = sorted(result.counts)
    else:
        node.text = event.text
        if mismatch and node.kind in SCORED_KINDS:
            node.status, node.reason = "unscored", "scrubber_mismatch"


def _upsert_session(conn: Connection, host_id: str, session: Any) -> int:
    parent = str(session.parent_session_id) if session.parent_session_id is not None else None
    root = str(session.session_id)
    if parent is not None:
        found = conn.execute(
            text("SELECT root_session_id FROM sessions WHERE host_id = :host AND session_id = :parent"),
            {"host": host_id, "parent": parent},
        ).scalar()
        root = str(found) if found is not None else parent
    pk = conn.execute(
        text(
            "INSERT INTO sessions (host_id, session_id, parent_session_id, root_session_id, started_at, ended_at,"
            " end_reason, uid, name_hmac) VALUES (:host, :sid, :parent, :root, :started, :ended, :reason, :uid, :hmac)"
            " ON CONFLICT (host_id, session_id) DO UPDATE SET"
            " ended_at = COALESCE(EXCLUDED.ended_at, sessions.ended_at),"
            " end_reason = COALESCE(EXCLUDED.end_reason, sessions.end_reason)"
            " RETURNING id"
        ),
        {
            "host": host_id,
            "sid": session.session_id,
            "parent": parent,
            "root": root,
            "started": session.started_at,
            "ended": session.ended_at,
            "reason": session.end_reason,
            "uid": session.user.uid,
            "hmac": session.user.name_hmac,
        },
    ).scalar_one()
    conn.execute(
        text(
            "INSERT INTO session_context (session_pk, context) VALUES (:pk, CAST(:context AS jsonb))"
            " ON CONFLICT (session_pk) DO NOTHING"
        ),
        {"pk": pk, "context": session.context.model_dump_json()},
    )
    return pk


def _stored_keys(conn: Connection, walker: _Walker, pk_by_sid: dict[str, int], batch: Batch) -> set[Key]:
    """The batch's events that are already stored (first write wins). They also resolve causes at any position."""
    sid_by_pk = {pk: sid for sid, pk in pk_by_sid.items()}
    pks = [pk_by_sid[str(s.session_id)] for s in batch.sessions for _ in s.events]
    seqs = [e.seq for s in batch.sessions for e in s.events]
    if not pks:
        return set()
    rows = conn.execute(
        text(
            "SELECT e.session_pk, e.seq, e.id, e.kind, c.cause_session_id, c.cause_seq, c.is_shell"
            " FROM unnest(CAST(:pks AS bigint[]), CAST(:seqs AS integer[])) AS k(pk, seq)"
            " JOIN events e ON e.session_pk = k.pk AND e.seq = k.seq"
            " LEFT JOIN event_context c ON c.event_id = e.id"
        ),
        {"pks": pks, "seqs": seqs},
    ).all()
    keys: set[Key] = set()
    for row in rows:
        key = (sid_by_pk[row.session_pk], row.seq)
        walker.registry[key] = _stored(key, row.id, row.kind, row.cause_session_id, row.cause_seq, row.is_shell)
        keys.add(key)
    return keys


def _insert_events(conn: Connection, nodes: list[Node], batch_id: UUID) -> None:
    """Insert in waves: a nested `shell_c` needs the id of its target, and `events` allows no UPDATE."""
    by_key = {(n.session_pk, n.seq): n for n in nodes}
    for wave in range(max((n.wave for n in nodes), default=-1) + 1):
        group = [n for n in nodes if n.wave == wave]
        rows = conn.execute(
            text(
                "INSERT INTO events"
                " (session_pk, seq, ts, kind, text, redactions, truncated, nested_in, status, batch_id)"
                " SELECT t.session_pk, t.seq, t.ts, t.kind, t.text, CAST(t.redactions AS jsonb), t.truncated,"
                " t.nested_in, t.status, CAST(:batch AS uuid)"
                " FROM unnest(CAST(:session_pk AS bigint[]), CAST(:seq AS integer[]), CAST(:ts AS timestamptz[]),"
                " CAST(:kind AS text[]), CAST(:text AS text[]), CAST(:redactions AS text[]),"
                " CAST(:truncated AS boolean[]), CAST(:nested_in AS bigint[]), CAST(:status AS text[]))"
                " AS t(session_pk, seq, ts, kind, text, redactions, truncated, nested_in, status)"
                " RETURNING id, session_pk, seq"
            ),
            {
                "batch": batch_id,
                "session_pk": [n.session_pk for n in group],
                "seq": [n.seq for n in group],
                "ts": [n.payload.ts for n in group],
                "kind": [n.kind for n in group],
                "text": [n.text for n in group],
                "redactions": [json.dumps(n.payload.redactions) for n in group],
                "truncated": [n.payload.truncated for n in group],
                "nested_in": [n.target.id if n.target is not None else None for n in group],
                "status": [n.status for n in group],
            },
        ).all()
        for row in rows:
            by_key[(row.session_pk, row.seq)].id = row.id
    unwritten = [n for n in nodes if n.id is None]
    if unwritten:
        raise RuntimeError("events were not written")
    if nodes:
        conn.execute(
            text(
                "INSERT INTO event_context (event_id, context, cause_session_id, cause_seq, is_shell)"
                " SELECT t.event_id, CAST(t.context AS jsonb), CAST(t.cause_sid AS uuid), t.cause_seq, t.is_shell"
                " FROM unnest(CAST(:event_id AS bigint[]), CAST(:context AS text[]), CAST(:cause_sid AS text[]),"
                " CAST(:cause_seq AS integer[]), CAST(:is_shell AS boolean[]))"
                " AS t(event_id, context, cause_sid, cause_seq, is_shell)"
            ),
            {
                "event_id": [n.id for n in nodes],
                "context": [n.payload.context.model_dump_json() for n in nodes],
                "cause_sid": [
                    str(n.payload.cause.session_id) if n.payload.cause and n.payload.cause.session_id else None
                    for n in nodes
                ],
                "cause_seq": [n.payload.cause.seq if n.payload.cause else None for n in nodes],
                "is_shell": [n.payload.is_shell for n in nodes],
            },
        )


def _insert_unscored(conn: Connection, nodes: list[Node], release: Release) -> None:
    """`unscored` rows for scored-kind events that must not reach the model (the only rows the api may write)."""
    rows = [n for n in nodes if n.kind in SCORED_KINDS and n.reason is not None]
    if not rows:
        return
    conn.execute(
        text(
            "INSERT INTO scores (event_id, part, kind, model_tag, runtime, status, reason)"
            " SELECT t.event_id, 0, t.kind, CAST(:tag AS text), CAST(:runtime AS text), 'unscored', t.reason"
            " FROM unnest(CAST(:event_id AS bigint[]), CAST(:kind AS text[]), CAST(:reason AS text[]))"
            " AS t(event_id, kind, reason) ON CONFLICT DO NOTHING"
        ),
        {
            "tag": release.tag,
            "runtime": release.runtime,
            "event_id": [n.id for n in rows],
            "kind": [n.kind for n in rows],
            "reason": [n.reason for n in rows],
        },
    )


def _update_sessions(conn: Connection, nodes: list[Node]) -> list[int]:
    counts = Counter(n.session_pk for n in nodes)
    unfinished = Counter(n.session_pk for n in nodes if n.reason in ("scrub_budget", "scrub_timeout"))
    for session_pk, count in counts.items():
        last = max(n.payload.ts for n in nodes if n.session_pk == session_pk)
        conn.execute(
            text(
                "UPDATE sessions SET n_events = n_events + :count, scrub_quarantined = scrub_quarantined + :unfinished,"
                " last_event_at = GREATEST(last_event_at, :last), last_received_at = now() WHERE id = :pk"
            ),
            {"count": count, "unfinished": unfinished[session_pk], "last": last, "pk": session_pk},
        )
    return sorted(counts)
