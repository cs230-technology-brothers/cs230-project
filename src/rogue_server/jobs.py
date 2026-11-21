"""The job queue of ADR 0004: one coalesced row per session, claimed with `FOR UPDATE SKIP LOCKED`.

Every claim counts as an attempt (a job that kills its worker stops after MAX_ATTEMPTS tries) and a finish is fenced by
`locked_by` and the lease, so a slow worker cannot overwrite the one that reclaimed its job.
"""

from dataclasses import dataclass

from sqlalchemy import Connection, text

MAX_ATTEMPTS = 5
LEASE_SECONDS = 300
BACKOFF_SECONDS = 30


@dataclass(frozen=True)
class Job:
    id: int
    kind: str
    key: str
    attempts: int


def enqueue_score_session(conn: Connection, session_pk: int) -> None:
    """Called in the transaction that inserts the events. New events for a `failed` job reset its attempts (audited)."""
    key = str(session_pk)
    prior = conn.execute(
        text("SELECT state, attempts, last_error FROM jobs WHERE kind = 'score_session' AND key = :key FOR UPDATE"),
        {"key": key},
    ).one_or_none()
    conn.execute(
        text(
            """
            INSERT INTO jobs (kind, key, state) VALUES ('score_session', :key, 'queued')
            ON CONFLICT (kind, key) DO UPDATE
              SET state = CASE WHEN jobs.state = 'running' THEN 'running' ELSE 'queued' END,
                  attempts = CASE WHEN jobs.state = 'failed' THEN 0 ELSE jobs.attempts END,
                  dirty = (jobs.state = 'running'), run_after = now(), updated_at = now()
            """
        ),
        {"key": key},
    )
    if prior is not None and prior.state == "failed":
        conn.execute(
            text(
                "INSERT INTO audit_log (actor_type, action, target_type, target_id, detail)"
                " VALUES ('system', 'job.requeued', 'session', :key,"
                " jsonb_build_object('attempts', CAST(:attempts AS integer), 'error', CAST(:error AS text)))"
            ),
            {"key": key, "attempts": prior.attempts, "error": prior.last_error},
        )


def claim(conn: Connection, worker_id: str, limit: int, lease_seconds: int = LEASE_SECONDS) -> list[Job]:
    rows = conn.execute(
        text(
            """
            WITH claimed AS (
                UPDATE jobs SET state = 'running', locked_by = :w, dirty = false, attempts = attempts + 1,
                       locked_until = now() + make_interval(secs => :lease), updated_at = now()
                WHERE id IN (SELECT id FROM jobs
                             WHERE attempts < :max
                               AND ((state = 'queued' AND run_after <= now())
                                    OR (state = 'running' AND locked_until < now()))
                             ORDER BY priority DESC, run_after, id LIMIT :n FOR UPDATE SKIP LOCKED)
                RETURNING id, kind, key, attempts, priority, run_after
            )
            SELECT id, kind, key, attempts FROM claimed ORDER BY priority DESC, run_after, id
            """
        ),
        {"w": worker_id, "lease": lease_seconds, "max": MAX_ATTEMPTS, "n": limit},
    ).all()
    return [Job(id=r.id, kind=r.kind, key=r.key, attempts=r.attempts) for r in rows]


def lock_own(conn: Connection, job_id: int, worker_id: str) -> bool:
    """First statement of the transaction that writes a job's results: False means the lease is gone, so roll back."""
    row = conn.execute(
        text(
            "SELECT 1 FROM jobs WHERE id = :id AND state = 'running' AND locked_by = :w AND locked_until > now()"
            " FOR UPDATE"
        ),
        {"id": job_id, "w": worker_id},
    ).first()
    return row is not None


def extend_lease(conn: Connection, job_id: int, worker_id: str, lease_seconds: int = LEASE_SECONDS) -> bool:
    result = conn.execute(
        text(
            "UPDATE jobs SET locked_until = now() + make_interval(secs => :lease)"
            " WHERE id = :id AND state = 'running' AND locked_by = :w AND locked_until > now()"
        ),
        {"id": job_id, "w": worker_id, "lease": lease_seconds},
    )
    return result.rowcount == 1


def extend_leases(conn: Connection, job_ids: list[int], worker_id: str, lease_seconds: int = LEASE_SECONDS) -> int:
    """Renew the leases of the jobs this worker claimed and has not started: they wait behind a long session."""
    if not job_ids:
        return 0
    result = conn.execute(
        text(
            "UPDATE jobs SET locked_until = now() + make_interval(secs => :lease)"
            " WHERE id = ANY(:ids) AND state = 'running' AND locked_by = :w AND locked_until > now()"
        ),
        {"ids": job_ids, "w": worker_id, "lease": lease_seconds},
    )
    return result.rowcount


def finish(conn: Connection, job_id: int, worker_id: str) -> bool:
    """Fenced. A job marked dirty while it ran goes back to `queued`. False means the lease was lost."""
    result = conn.execute(
        text(
            "UPDATE jobs SET state = CASE WHEN dirty THEN 'queued' ELSE 'done' END, attempts = 0, dirty = false,"
            " locked_by = NULL, locked_until = NULL, last_error = NULL, updated_at = now()"
            " WHERE id = :id AND state = 'running' AND locked_by = :w AND locked_until > now()"
        ),
        {"id": job_id, "w": worker_id},
    )
    return result.rowcount == 1


def fail(conn: Connection, job_id: int, worker_id: str, error_class: str) -> bool:
    """Retry later with backoff. `last_error` holds an exception class, never text from a command."""
    result = conn.execute(
        text(
            "UPDATE jobs SET state = 'queued', locked_by = NULL, locked_until = NULL, last_error = :error,"
            " run_after = now() + make_interval(secs => :backoff * attempts), updated_at = now()"
            " WHERE id = :id AND state = 'running' AND locked_by = :w AND locked_until > now()"
        ),
        {"id": job_id, "w": worker_id, "error": error_class[:100], "backoff": BACKOFF_SECONDS},
    )
    return result.rowcount == 1


def reap(conn: Connection) -> int:
    """Housekeeping: jobs that used up their attempts become `failed` (visible on the Model view)."""
    result = conn.execute(
        text(
            "UPDATE jobs SET state = 'failed', locked_by = NULL, locked_until = NULL,"
            " last_error = coalesce(last_error, 'lease_expired'), updated_at = now()"
            " WHERE attempts >= :max AND (state = 'queued' OR (state = 'running' AND locked_until < now()))"
        ),
        {"max": MAX_ATTEMPTS},
    )
    return result.rowcount
