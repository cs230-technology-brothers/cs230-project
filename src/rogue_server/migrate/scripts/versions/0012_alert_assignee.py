"""Phase 7: alert assignment (architecture.md, "Alert assignment and bulk triage").

`alerts.assignee_id` is the analyst who owns the alert; a deleted user clears it. An assignment is recorded as an
`alert_events` row of kind `assignee`.
"""

import sqlalchemy as sa
from alembic import op

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None

KINDS = "'opened', 'severity', 'status', 'verdict', 'note', 'reopened'"

STATEMENTS = [
    "ALTER TABLE alerts ADD COLUMN assignee_id uuid REFERENCES users (id) ON DELETE SET NULL",
    "CREATE INDEX alerts_assignee_idx ON alerts (assignee_id) WHERE assignee_id IS NOT NULL",
    "ALTER TABLE alert_events DROP CONSTRAINT alert_events_kind_check",
    f"ALTER TABLE alert_events ADD CONSTRAINT alert_events_kind_check CHECK (kind IN ({KINDS}, 'assignee'))",
]


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(sa.text(statement))


def downgrade() -> None:
    """Deletes the `assignee` events (the assignment history) so the narrower CHECK can be validated."""
    op.execute(sa.text("DELETE FROM alert_events WHERE kind = 'assignee'"))
    op.execute(sa.text("ALTER TABLE alert_events DROP CONSTRAINT alert_events_kind_check"))
    op.execute(sa.text(f"ALTER TABLE alert_events ADD CONSTRAINT alert_events_kind_check CHECK (kind IN ({KINDS}))"))
    op.execute(sa.text("DROP INDEX alerts_assignee_idx"))
    op.execute(sa.text("ALTER TABLE alerts DROP COLUMN assignee_id"))
