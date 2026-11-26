"""Ingest (phase 2a): Linux uids go up to 2^32 - 1, and the rotation chain is walked by `predecessor_id`."""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(sa.text("ALTER TABLE sessions ALTER COLUMN uid TYPE bigint"))
    op.execute(
        sa.text(
            "CREATE INDEX host_tokens_predecessor_idx ON host_tokens (predecessor_id) WHERE predecessor_id IS NOT NULL"
        )
    )


def downgrade() -> None:
    op.execute(sa.text("DROP INDEX host_tokens_predecessor_idx"))
    op.execute(sa.text("ALTER TABLE sessions ALTER COLUMN uid TYPE integer"))
