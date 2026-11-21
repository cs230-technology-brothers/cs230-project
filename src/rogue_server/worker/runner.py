"""The worker loop: claim session jobs, score the events that lack a score, update the session statistic and alert."""

import logging
import math
import os
import socket
import threading
import time
import uuid
from typing import Any

from sqlalchemy import Engine, text

from rogue_server import jobs
from rogue_server.policy_store import PolicyCache
from rogue_server.settings import Settings
from rogue_server.worker import alerts
from rogue_server.worker.health import WorkerHealth
from rogue_server.worker.scorer import Prepared, Scorer

log = logging.getLogger("rogue.worker")

HOUSEKEEPING_EVERY = 60.0
RETENTION_EVERY = 24 * 3600.0
HOUSEKEEPING_LOCK = 5_207_002
CHUNK_SECONDS = jobs.LEASE_SECONDS / 10  # a chunk is written (and the lease renewed) at least this often
PULSE_EVERY = 10.0

# Only typed lines and `sh -c` strings that no other captured unit contains are scored (copilot-instructions.md); a
# nested unit gets a `skipped` row. An event is done once its part 0 has a row (all its rows are written together).
UNSCORED_EVENTS = text(
    """
    SELECT e.id, e.kind, e.text, e.nested_in FROM events e
    WHERE e.session_pk = :session_pk AND e.kind IN ('typed_line', 'shell_c')
      AND e.status = 'ok'
      AND NOT EXISTS (SELECT 1 FROM scores s WHERE s.event_id = e.id AND s.part = 0
                      AND s.model_tag = :tag AND s.runtime = :runtime)
    ORDER BY e.seq
    """
)
INSERT_SCORE = text(
    """
    INSERT INTO scores (event_id, part, kind, model_tag, runtime, status, reason, unwrap_version, unwrap_rule, logodds)
    VALUES (:event_id, :part, :kind, :tag, :runtime, :status, :reason, :unwrap_version, :unwrap_rule, :logodds)
    ON CONFLICT DO NOTHING
    """
)
NESTED = Prepared(0, "skipped", None, "nested_unit")


class LeaseLostError(Exception):
    pass


class Worker:
    def __init__(
        self,
        settings: Settings,
        engine: Engine,
        scorer: Scorer,
        health: WorkerHealth,
        worker_id: str | None = None,
    ) -> None:
        self.settings = settings
        self.engine = engine
        self.scorer = scorer
        self.health = health
        self.worker_id = worker_id or f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self.started_at = time.time()
        self.policies = PolicyCache()
        self._last_housekeeping = 0.0
        self._last_retention = 0.0
        self._last_pulse = 0.0
        self._waiting: set[int] = set()  # claimed jobs that wait for this one: their leases are extended with it

    def run(self, stop: threading.Event) -> None:
        self.health.set_model_loaded(True)
        log.info("worker started %s", self.worker_id)
        while not stop.is_set():
            try:
                done = self.tick(stop)
            except Exception as exc:  # a database outage must not kill the loop
                log.error("tick failed (%s)", type(exc).__name__)
                done = 0
            if done == 0:
                stop.wait(self.settings.rogue_worker_poll_seconds)
        self.deregister()
        log.info("worker stopped")

    def tick(self, stop: threading.Event | None = None) -> int:
        """One poll. Returns the number of jobs processed. A set `stop` ends the pass between jobs; the jobs not yet
        started keep their lease and are reaped when it ends."""
        self.heartbeat()
        self.health.beat()
        self.maybe_housekeeping()
        with self.engine.begin() as conn:
            claimed = jobs.claim(conn, self.worker_id, self.settings.rogue_worker_claim_sessions)
        self._waiting = {job.id for job in claimed}
        done = 0
        for job in claimed:
            if stop is not None and stop.is_set():
                break
            self._waiting.discard(job.id)
            self.process(job)
            done += 1
        self._waiting.clear()
        return done

    def process(self, job: jobs.Job) -> None:
        try:
            if job.kind != "score_session":
                raise NotImplementedError(job.kind)
            self.score_session(job)
        except LeaseLostError:
            log.warning("lease lost, result discarded", extra={"job_id": job.id})
        except Exception as exc:
            log.error("job failed (%s)", type(exc).__name__, extra={"job_id": job.id})
            with self.engine.begin() as conn:
                jobs.fail(conn, job.id, self.worker_id, type(exc).__name__)

    def score_session(self, job: jobs.Job) -> None:
        session_pk = int(job.key)
        scorer = self.scorer
        key = {"session_pk": session_pk, "tag": scorer.tag, "runtime": scorer.runtime}
        with self.engine.connect() as conn:
            events = conn.execute(UNSCORED_EVENTS, key).all()
        batch_size = self.settings.rogue_score_batch
        position = 0
        while position < len(events):
            chunk: list[tuple[Any, list[Prepared]]] = []
            n_texts = 0
            started = time.monotonic()
            while position < len(events) and n_texts < batch_size:
                # The deadline is checked per event, not per chunk: an event is split, unwrapped and cleaned in this
                # loop, so a run of slow ones must still end the chunk (and renew the lease) in time.
                if chunk and time.monotonic() - started >= CHUNK_SECONDS:
                    break
                event = events[position]
                position += 1
                parts = [NESTED] if event.nested_in is not None else self.prepare(event)
                n_texts += sum(p.status == "scored" for p in parts)
                chunk.append((event, parts))
            texts = [p.text for _, parts in chunk for p in parts if p.status == "scored" and p.text is not None]
            values = iter(self.logodds_isolated(texts))
            rows = []
            for event, parts in chunk:
                for p in parts:
                    status, reason, value = p.status, p.reason, None
                    if status == "scored":
                        value = next(values)
                        if value is None:
                            status, reason = "failed", "scorer_error"
                        elif not math.isfinite(value):
                            status, reason, value = "failed", "nonfinite", None
                    rows.append(
                        {
                            "event_id": event.id,
                            "part": p.part,
                            "kind": event.kind,
                            "tag": scorer.tag,
                            "runtime": scorer.runtime,
                            "status": status,
                            "reason": reason,
                            "unwrap_version": scorer.unwrap_version,
                            "unwrap_rule": p.unwrap_rule,
                            "logodds": value,
                        }
                    )
            with self.engine.begin() as conn:
                if not jobs.lock_own(conn, job.id, self.worker_id):
                    raise LeaseLostError
                conn.execute(INSERT_SCORE, rows)
                jobs.extend_lease(conn, job.id, self.worker_id)
                jobs.extend_leases(conn, sorted(self._waiting), self.worker_id)
            self.pulse()
        with self.engine.begin() as conn:
            if not jobs.lock_own(conn, job.id, self.worker_id):
                raise LeaseLostError
            alerts.update_session(conn, session_pk, scorer, self.policies)
            if not jobs.finish(conn, job.id, self.worker_id):
                raise LeaseLostError

    def pulse(self) -> None:
        """Liveness per chunk, not per poll: a long session must not look like a hung worker (health endpoint and the
        heartbeat row the API reads)."""
        self.health.beat()
        now = time.monotonic()
        if now - self._last_pulse >= PULSE_EVERY:
            self._last_pulse = now
            self.heartbeat()

    def prepare(self, event: Any) -> list[Prepared]:
        """The pieces of one event. A scorer that raises for it marks that event `failed`; the batch goes on."""
        try:
            return self.scorer.prepare(event.kind, event.text)
        except Exception as exc:
            log.error("prepare failed (%s)", type(exc).__name__, extra={"event_id": event.id})
            return [Prepared(0, "failed", None, "prepare_error")]

    def logodds_isolated(self, texts: list[str]) -> list[float | None]:
        """Log-odds per text; None for a text the model cannot score. A batch that raises is halved until the one
        text that raises is alone, so one bad event costs one `failed` row and not the whole session's job."""
        if not texts:
            return []
        try:
            return list(self.scorer.logodds(texts))
        except Exception as exc:
            if len(texts) == 1:
                log.error("scoring failed (%s)", type(exc).__name__)
                return [None]
            middle = len(texts) // 2
            return self.logodds_isolated(texts[:middle]) + self.logodds_isolated(texts[middle:])

    def heartbeat(self) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO worker_heartbeats (worker_id, started_at, beat_at, release_tag, runtime, model_loaded)"
                    " VALUES (:id, to_timestamp(:started), now(), :tag, :runtime, :loaded)"
                    " ON CONFLICT (worker_id) DO UPDATE SET beat_at = now(), release_tag = :tag, runtime = :runtime,"
                    " model_loaded = :loaded"
                ),
                {
                    "id": self.worker_id,
                    "started": self.started_at,
                    "tag": self.scorer.tag,
                    "runtime": self.scorer.runtime,
                    "loaded": self.health.model_loaded(),
                },
            )

    def deregister(self) -> None:
        try:
            with self.engine.begin() as conn:
                conn.execute(text("DELETE FROM worker_heartbeats WHERE worker_id = :id"), {"id": self.worker_id})
        except Exception as exc:
            log.warning("deregister failed (%s)", type(exc).__name__)

    def maybe_housekeeping(self) -> None:
        now = time.monotonic()
        if now - self._last_housekeeping < HOUSEKEEPING_EVERY:
            return
        retention = now - self._last_retention >= RETENTION_EVERY or self._last_retention == 0.0
        self._last_housekeeping = now  # also when another worker holds the lock
        if housekeeping(self.engine, self.settings, retention) and retention:
            self._last_retention = now


def housekeeping(engine: Engine, settings: Settings, retention: bool) -> bool:
    """Lease reaping, expired auth rows and (daily) retention, under an advisory lock (any number of workers)."""
    with engine.begin() as conn:
        if not conn.execute(text("SELECT pg_try_advisory_xact_lock(:k)"), {"k": HOUSEKEEPING_LOCK}).scalar():
            return False
        jobs.reap(conn)
        conn.execute(text("SELECT purge_auth_housekeeping()"))
        if retention:
            sessions = conn.execute(
                text("SELECT purge_expired_events(:days)"), {"days": settings.rogue_retention_days}
            ).scalar()
            rows = conn.execute(
                text("SELECT purge_audit(:days)"), {"days": settings.rogue_audit_retention_days}
            ).scalar()
            batches = conn.execute(
                text("SELECT purge_ingest_batches(:days)"), {"days": settings.rogue_ingest_batch_retention_days}
            ).scalar()
            log.info("retention sweep: %s sessions purged, %s ingest batches, %s audit rows", sessions, batches, rows)
    return True
