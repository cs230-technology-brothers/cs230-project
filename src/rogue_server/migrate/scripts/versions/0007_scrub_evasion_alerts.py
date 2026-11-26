"""Phase 3: the worker's `scrub_evasion` alert (a session with quarantined events) is a third alert trigger."""

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(sa.text("ALTER TABLE alerts DROP CONSTRAINT alerts_trigger_check"))
    op.execute(
        sa.text(
            "ALTER TABLE alerts ADD CONSTRAINT alerts_trigger_check"
            " CHECK (trigger IN ('rolling', 'cusum', 'scrub_evasion'))"
        )
    )


def downgrade() -> None:
    op.execute(sa.text("DELETE FROM alerts WHERE trigger = 'scrub_evasion'"))
    op.execute(sa.text("ALTER TABLE alerts DROP CONSTRAINT alerts_trigger_check"))
    op.execute(
        sa.text("ALTER TABLE alerts ADD CONSTRAINT alerts_trigger_check CHECK (trigger IN ('rolling', 'cusum'))")
    )
