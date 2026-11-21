"""Model view queries: queue depth, worker heartbeats and the registered releases."""

from sqlalchemy import Connection, Engine, text

from rogue_server.api.model.schema import (
    ModelStatus,
    QueueStatus,
    ReleaseEntry,
    ReleaseList,
    WorkerStatus,
)
from rogue_server.api.release import calibration_summary, load, release_thresholds

STALE_AFTER_S = 60.0
MAX_RELEASES = 100


def status(engine: Engine) -> ModelStatus:
    with engine.connect() as conn:
        return status_on(conn)


def status_on(conn: Connection) -> ModelStatus:
    """On the caller's connection: a caller that holds one must not open a second (a small pool would deadlock)."""
    release = load(conn)
    queue = conn.execute(
        text(
            "SELECT count(*) FILTER (WHERE state = 'queued') AS queued,"
            " count(*) FILTER (WHERE state = 'running') AS running,"
            " count(*) FILTER (WHERE state = 'failed') AS failed,"
            " EXTRACT(EPOCH FROM now() - min(run_after) FILTER (WHERE state = 'queued' AND run_after <= now()))"
            " AS oldest FROM jobs WHERE state <> 'done'"
        )
    ).one()
    beats = conn.execute(
        text("SELECT count(*) AS n, EXTRACT(EPOCH FROM now() - max(beat_at)) AS age FROM worker_heartbeats")
    ).one()
    newest = conn.execute(
        text("SELECT release_tag, runtime, model_loaded FROM worker_heartbeats ORDER BY beat_at DESC LIMIT 1")
    ).one_or_none()
    age = float(beats.age) if beats.age is not None else None
    worker = WorkerStatus(
        status="none" if newest is None else "ok" if age is not None and age <= STALE_AFTER_S else "stale",
        workers=beats.n,
        heartbeat_age_s=age,
        release_tag=newest.release_tag if newest else None,
        runtime=newest.runtime if newest else None,
        model_loaded=bool(newest and newest.model_loaded),
        matches_release=(
            None
            if newest is None or release is None
            else (newest.release_tag, newest.runtime) == (release.tag, release.runtime)
        ),
    )
    return ModelStatus(
        release=release,
        alerts_enabled=bool(release and release.calibration and release.calibration.rolling_threshold is not None),
        queue=QueueStatus(
            queued=queue.queued,
            running=queue.running,
            failed=queue.failed,
            oldest_queued_age_s=float(queue.oldest) if queue.oldest is not None else None,
        ),
        worker=worker,
    )


def releases(engine: Engine) -> ReleaseList:
    with engine.connect() as conn:
        active = conn.execute(text("SELECT tag, calibration_hash FROM active_release")).one_or_none()
        rows = conn.execute(
            text(
                "SELECT tag, sha256, scrubber_version, unwrap_version, thresholds, created_at FROM model_releases"
                " ORDER BY created_at DESC, tag LIMIT :limit"
            ),
            {"limit": MAX_RELEASES},
        ).all()
        calibrations = conn.execute(
            text(
                "SELECT calibration_hash, tag, calibration, created_at FROM calibrations"
                " WHERE tag = ANY(:tags) ORDER BY created_at DESC, calibration_hash"
            ),
            {"tags": [r.tag for r in rows]},
        ).all()
    items = []
    for r in rows:
        items.append(
            ReleaseEntry(
                tag=r.tag,
                sha256=r.sha256,
                scrubber_version=r.scrubber_version,
                unwrap_version=r.unwrap_version,
                thresholds=release_thresholds(r.thresholds),
                created_at=r.created_at,
                active=active is not None and active.tag == r.tag,
                active_calibration_hash=active.calibration_hash if active is not None and active.tag == r.tag else None,
                calibrations=[
                    calibration_summary(c.calibration_hash, c.created_at, c.calibration)
                    for c in calibrations
                    if c.tag == r.tag
                ],
            )
        )
    return ReleaseList(items=items)
