"""The worker loop: claim session jobs, score pieces that lack a score, finish. Aggregation and alerts: phase 3."""

import logging
import os
import socket
import threading
import time
import uuid

from sqlalchemy import Engine, text

from rogue_server import jobs
from rogue_server.settings import Settings
from rogue_server.worker.health import WorkerHealth
from rogue_server.worker.scorer import Scorer

log = logging.getLogger("rogue.worker")

HOUSEKEEPING_EVERY = 60.0
RETENTION_EVERY = 24 * 3600.0
HOUSEKEEPING_LOCK = 5_207_002

# Only typed lines and `sh -c` strings that no other captured unit contains are scored (copilot-instructions.md).
UNSCORED_PIECES = text(
    """
    SELECT e.id, e.kind, e.text FROM events e
    WHERE e.session_pk = :session_pk AND e.kind IN ('typed_line', 'shell_c') AND e.nested_in IS NULL
      AND e.status = 'ok'
      AND NOT EXISTS (SELECT 1 FROM scores s WHERE s.event_id = e.id AND s.part = 0
                      AND s.model_tag = :tag AND s.runtime = :runtime)
    ORDER BY e.seq
    """
)
INSERT_SCORE = text(
    """
    INSERT INTO scores (event_id, part, kind, model_tag, runtime, status, logodds)
    VALUES (:event_id, 0, :kind, :tag, :runtime, 'scored', :logodds)
    ON CONFLICT DO NOTHING
    """
)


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
        self._last_housekeeping = 0.0
        self._last_retention = 0.0

    def run(self, stop: threading.Event) -> None:
        self.health.set_model_loaded(True)
        log.info("worker started %s", self.worker_id)
        while not stop.is_set():
            try:
                done = self.tick()
            except Exception as exc:  # a database outage must not kill the loop
                log.error("tick failed (%s)", type(exc).__name__)
                done = 0
            if done == 0:
                stop.wait(self.settings.rogue_worker_poll_seconds)
        self.deregister()
        log.info("worker stopped")

    def tick(self) -> int:
        """One poll. Returns the number of jobs processed."""
        self.heartbeat()
        self.health.beat()
        self.maybe_housekeeping()
        with self.engine.begin() as conn:
            claimed = jobs.claim(conn, self.worker_id, self.settings.rogue_worker_claim_sessions)
        for job in claimed:
            self.process(job)
        return len(claimed)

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
        params = {"session_pk": session_pk, "tag": self.scorer.tag, "runtime": self.scorer.runtime}
        with self.engine.connect() as conn:
            pieces = conn.execute(UNSCORED_PIECES, params).all()
        batch_size = self.settings.rogue_score_batch
        for start in range(0, len(pieces), batch_size):
            batch = pieces[start : start + batch_size]
            values = self.scorer.logodds([p.text for p in batch])
            with self.engine.begin() as conn:
                if not jobs.lock_own(conn, job.id, self.worker_id):
                    raise LeaseLostError
                conn.execute(
                    INSERT_SCORE,
                    [
                        {
                            "event_id": p.id,
                            "kind": p.kind,
                            "tag": self.scorer.tag,
                            "runtime": self.scorer.runtime,
                            "logodds": value,
                        }
                        for p, value in zip(batch, values, strict=True)
                    ],
                )
                jobs.extend_lease(conn, job.id, self.worker_id)
        with self.engine.begin() as conn:
            if not jobs.finish(conn, job.id, self.worker_id):
                raise LeaseLostError

    def heartbeat(self) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO worker_heartbeats (worker_id, started_at, beat_at, release_tag, runtime, model_loaded)"
                    " VALUES (:id, to_timestamp(:started), now(), :tag, :runtime, true)"
                    " ON CONFLICT (worker_id) DO UPDATE SET beat_at = now(), release_tag = :tag, runtime = :runtime"
                ),
                {
                    "id": self.worker_id,
                    "started": self.started_at,
                    "tag": self.scorer.tag,
                    "runtime": self.scorer.runtime,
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
