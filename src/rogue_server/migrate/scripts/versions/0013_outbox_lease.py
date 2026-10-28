"""The notifier claims an outbox row before it sends (status `sending` plus a lease), so SMTP I/O runs outside the
transaction and a crash after a send cannot leave the row `queued` behind a held lock.

A `sending` row whose lease has expired goes back to `queued` (or `failed` after the last attempt). The API shows
`sending` as `queued`.
"""

import sqlalchemy as sa
from alembic import op

revision = "0013"
down_revision = "0012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(sa.text("ALTER TABLE notification_outbox DROP CONSTRAINT notification_outbox_status_check"))
    op.execute(
        sa.text(
            "ALTER TABLE notification_outbox ADD CONSTRAINT notification_outbox_status_check"
            " CHECK (status IN ('queued', 'sending', 'sent', 'failed', 'skipped'))"
        )
    )
    op.execute(sa.text("ALTER TABLE notification_outbox ADD COLUMN lease_expires_at timestamptz"))
    op.execute(
        sa.text(
            "ALTER TABLE notification_outbox ADD CONSTRAINT notification_outbox_lease_check"
            " CHECK ((status = 'sending') = (lease_expires_at IS NOT NULL))"
        )
    )
    op.execute(
        sa.text(
            "CREATE INDEX notification_outbox_lease_idx ON notification_outbox (lease_expires_at)"
            " WHERE status = 'sending'"
        )
    )


def downgrade() -> None:
    """A row that is `sending` when this runs goes back to `queued` (it may be sent again)."""
    op.execute(sa.text("DROP INDEX notification_outbox_lease_idx"))
    op.execute(sa.text("ALTER TABLE notification_outbox DROP CONSTRAINT notification_outbox_lease_check"))
    op.execute(sa.text("UPDATE notification_outbox SET status = 'queued' WHERE status = 'sending'"))
    op.execute(sa.text("ALTER TABLE notification_outbox DROP COLUMN lease_expires_at"))
    op.execute(sa.text("ALTER TABLE notification_outbox DROP CONSTRAINT notification_outbox_status_check"))
    op.execute(
        sa.text(
            "ALTER TABLE notification_outbox ADD CONSTRAINT notification_outbox_status_check"
            " CHECK (status IN ('queued', 'sent', 'failed', 'skipped'))"
        )
    )
