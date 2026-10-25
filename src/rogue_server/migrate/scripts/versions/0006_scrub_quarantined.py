"""Phase 2 fix round: count per session the events the re-scrub could not finish (`scrub_budget`, `scrub_timeout`), so
an agent that keeps its own commands unscored with slow-to-scrub text leaves a signal for the alert engine."""

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(sa.text("ALTER TABLE sessions ADD COLUMN scrub_quarantined integer NOT NULL DEFAULT 0"))


def downgrade() -> None:
    op.execute(sa.text("ALTER TABLE sessions DROP COLUMN scrub_quarantined"))
