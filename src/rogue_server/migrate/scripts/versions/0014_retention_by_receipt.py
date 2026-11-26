"""Retention follows when the server last received an event of a session, not the times the sensor reported.

`sessions.last_received_at` is set by ingest. A session stamped 40 days back used to lose its events on the next purge
although it had just arrived, and one stamped in 2099 was never purged. A session that receives events after it was
purged is purged again once those are old. Existing rows start from their own last event time, capped at now.
"""

import sqlalchemy as sa
from alembic import op

revision = "0014"
down_revision = "0013"
branch_labels = None
depends_on = None

SEARCH_PATH = "SET search_path = pg_catalog, public, pg_temp"
MIN_EVENT_RETENTION_DAYS = 7


def purge(select: str) -> str:
    return f"""
    CREATE OR REPLACE FUNCTION purge_expired_events(retention_days integer) RETURNS bigint
    LANGUAGE plpgsql SECURITY DEFINER {SEARCH_PATH} AS $$
    DECLARE ids bigint[]; n bigint;
    BEGIN
        IF retention_days IS NULL OR retention_days < {MIN_EVENT_RETENTION_DAYS} THEN
            RAISE EXCEPTION 'retention_days must be at least {MIN_EVENT_RETENTION_DAYS}';
        END IF;
        {select}
        IF ids IS NULL THEN RETURN 0; END IF;
        DELETE FROM events WHERE session_pk = ANY (ids);
        DELETE FROM window_scores WHERE session_pk = ANY (ids);
        DELETE FROM session_context WHERE session_pk = ANY (ids);
        UPDATE alert_events SET note = NULL
            WHERE note IS NOT NULL AND alert_id IN (SELECT id FROM alerts WHERE session_pk = ANY (ids));
        UPDATE sessions SET purged_at = now() WHERE id = ANY (ids);
        n := array_length(ids, 1);
        INSERT INTO audit_log (actor_type, action, detail)
            VALUES ('system', 'retention.purge', jsonb_build_object('sessions', n));
        RETURN n;
    END $$
    """


BY_RECEIPT = """SELECT array_agg(id) INTO ids FROM sessions
            WHERE (purged_at IS NULL OR last_received_at > purged_at)
              AND last_received_at < now() - make_interval(days => retention_days);"""
BY_REPORTED_TIME = """SELECT array_agg(id) INTO ids FROM sessions
            WHERE purged_at IS NULL
              AND coalesce(last_event_at, started_at) < now() - make_interval(days => retention_days);"""


def upgrade() -> None:
    op.execute(sa.text("ALTER TABLE sessions ADD COLUMN last_received_at timestamptz NOT NULL DEFAULT now()"))
    op.execute(
        sa.text("UPDATE sessions SET last_received_at = LEAST(now(), coalesce(last_event_at, started_at, now()))")
    )
    op.execute(sa.text("DROP INDEX sessions_retention_idx"))
    op.execute(sa.text("CREATE INDEX sessions_retention_idx ON sessions (last_received_at)"))
    op.execute(sa.text(purge(BY_RECEIPT)))


def downgrade() -> None:
    op.execute(sa.text(purge(BY_REPORTED_TIME)))
    op.execute(sa.text("DROP INDEX sessions_retention_idx"))
    op.execute(sa.text("CREATE INDEX sessions_retention_idx ON sessions (last_event_at) WHERE purged_at IS NULL"))
    op.execute(sa.text("ALTER TABLE sessions DROP COLUMN last_received_at"))
