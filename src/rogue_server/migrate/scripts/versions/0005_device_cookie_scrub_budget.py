"""Phase 2 re-review: trusted devices for the login lockout, a per-session password guess count, and the count of
scrub-budget refusals per host."""

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

SEARCH_PATH = "SET search_path = pg_catalog, public, pg_temp"

STATEMENTS = [
    """
    CREATE TABLE trusted_devices (
        id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        user_id uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
        token_sha256 bytea NOT NULL UNIQUE CHECK (octet_length(token_sha256) = 32),
        created_at timestamptz NOT NULL DEFAULT now(),
        last_used_at timestamptz NOT NULL DEFAULT now(),
        expires_at timestamptz NOT NULL
    )
    """,
    "CREATE INDEX trusted_devices_user_idx ON trusted_devices (user_id, created_at)",
    "ALTER TABLE auth_sessions ADD COLUMN password_failures integer NOT NULL DEFAULT 0",
    "ALTER TABLE hosts ADD COLUMN scrub_budget_refusals integer NOT NULL DEFAULT 0",
]

PURGE_WITH_DEVICES = f"""
    CREATE OR REPLACE FUNCTION purge_auth_housekeeping() RETURNS bigint
    LANGUAGE plpgsql SECURITY DEFINER {SEARCH_PATH} AS $$
    DECLARE n bigint; total bigint := 0;
    BEGIN
        DELETE FROM auth_sessions
            WHERE expires_at < now() - interval '1 day' OR revoked_at < now() - interval '1 day';
        GET DIAGNOSTICS n = ROW_COUNT; total := total + n;
        DELETE FROM trusted_devices WHERE expires_at < now();
        GET DIAGNOSTICS n = ROW_COUNT; total := total + n;
        DELETE FROM rate_limits WHERE window_start < now() - interval '1 day';
        GET DIAGNOSTICS n = ROW_COUNT; total := total + n;
        DELETE FROM worker_heartbeats WHERE beat_at < now() - interval '1 day';
        GET DIAGNOSTICS n = ROW_COUNT; total := total + n;
        RETURN total;
    END $$
"""

_DEVICE_PURGE = (
    "        DELETE FROM trusted_devices WHERE expires_at < now();\n"
    "        GET DIAGNOSTICS n = ROW_COUNT; total := total + n;\n"
)
PURGE_WITHOUT_DEVICES = PURGE_WITH_DEVICES.replace(_DEVICE_PURGE, "")


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(sa.text(statement))
    op.execute(sa.text(PURGE_WITH_DEVICES))


def downgrade() -> None:
    op.execute(sa.text(PURGE_WITHOUT_DEVICES))
    op.execute(sa.text("ALTER TABLE hosts DROP COLUMN scrub_budget_refusals"))
    op.execute(sa.text("ALTER TABLE auth_sessions DROP COLUMN password_failures"))
    op.execute(sa.text("DROP TABLE trusted_devices CASCADE"))
