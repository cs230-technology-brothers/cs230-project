"""Ingest review fixes (phase 2): count the events a host sent that the re-scrub could not finish in time."""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(sa.text("ALTER TABLE hosts ADD COLUMN scrub_timeouts integer NOT NULL DEFAULT 0"))


def downgrade() -> None:
    op.execute(sa.text("ALTER TABLE hosts DROP COLUMN scrub_timeouts"))
