"""Retention of ingest_batches: purge_ingest_batches(), same pattern as the purges of 0001.

events.batch_id is ON DELETE SET NULL, so purged batches leave their events in place.
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

# The host spool drops unsent data after 7 days, so an older batch id cannot be replayed.
MIN_BATCH_RETENTION_DAYS = 7

PURGE_BATCHES = f"""
    CREATE FUNCTION purge_ingest_batches(retention_days integer) RETURNS bigint
    LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, public, pg_temp AS $$
    DECLARE n bigint;
    BEGIN
        IF retention_days IS NULL OR retention_days < {MIN_BATCH_RETENTION_DAYS} THEN
            RAISE EXCEPTION 'retention_days must be at least {MIN_BATCH_RETENTION_DAYS}';
        END IF;
        DELETE FROM ingest_batches WHERE received_at < now() - make_interval(days => retention_days);
        GET DIAGNOSTICS n = ROW_COUNT;
        IF n > 0 THEN
            INSERT INTO audit_log (actor_type, action, detail)
                VALUES ('system', 'retention.purge_batches', jsonb_build_object('batches', n));
        END IF;
        RETURN n;
    END $$
"""


def upgrade() -> None:
    op.execute(sa.text(PURGE_BATCHES))


def downgrade() -> None:
    op.execute(sa.text("DROP FUNCTION IF EXISTS purge_ingest_batches(integer)"))
