"""Phase 6c: email notifications (architecture.md, "Notifications").

`notification_rules` say who is told about which alerts. `notification_outbox` is the queue and the delivery log of the
`notifier` process: one row per (rule, alert event), so a restart or a second notifier never sends twice. It keeps the
facts an email needs (host name, severity) so a row renders the same later, and never command text or credentials.
"""

import sqlalchemy as sa
from alembic import op

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None

STATEMENTS = [
    # A rule for a deleted group is deleted with it: a null group would widen the rule to every host.
    """
    CREATE TABLE notification_rules (
        id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        name text NOT NULL CHECK (char_length(name) BETWEEN 1 AND 80),
        enabled boolean NOT NULL DEFAULT true,
        recipients text[] NOT NULL CHECK (cardinality(recipients) BETWEEN 1 AND 20),
        min_severity text NOT NULL DEFAULT 'medium' CHECK (min_severity IN ('info', 'low', 'medium', 'high')),
        group_id uuid REFERENCES host_groups (id) ON DELETE CASCADE,
        events text[] NOT NULL CHECK (
            cardinality(events) BETWEEN 1 AND 3 AND events <@ ARRAY['opened', 'severity_raised', 'reopened']
        ),
        mode text NOT NULL DEFAULT 'immediate' CHECK (mode IN ('immediate', 'daily_digest')),
        digest_hour smallint NOT NULL DEFAULT 8 CHECK (digest_hour BETWEEN 0 AND 23),
        include_commands boolean NOT NULL DEFAULT false,
        active_since timestamptz NOT NULL DEFAULT now(),
        created_by uuid REFERENCES users (id) ON DELETE SET NULL,
        created_at timestamptz NOT NULL DEFAULT now(),
        updated_at timestamptz NOT NULL DEFAULT now(),
        CHECK (array_to_string(recipients, ',') !~ '[[:cntrl:][:space:]]')
    )
    """,
    """
    CREATE TABLE notification_outbox (
        id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        kind text NOT NULL CHECK (kind IN ('alert', 'test')),
        rule_id uuid REFERENCES notification_rules (id) ON DELETE SET NULL,
        rule_name text NOT NULL CHECK (char_length(rule_name) BETWEEN 1 AND 80),
        alert_id uuid REFERENCES alerts (id) ON DELETE CASCADE,
        alert_event_id bigint REFERENCES alert_events (id) ON DELETE CASCADE,
        event text CHECK (event IN ('opened', 'severity_raised', 'reopened')),
        facts jsonb NOT NULL DEFAULT '{}',
        recipient text CHECK (char_length(recipient) <= 254),
        requested_by uuid REFERENCES users (id) ON DELETE SET NULL,
        mode text NOT NULL CHECK (mode IN ('immediate', 'digest')),
        status text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'sent', 'failed', 'skipped')),
        attempts integer NOT NULL DEFAULT 0,
        next_attempt_at timestamptz NOT NULL DEFAULT now(),
        last_error text CHECK (char_length(last_error) <= 200),
        created_at timestamptz NOT NULL DEFAULT now(),
        sent_at timestamptz,
        UNIQUE (rule_id, alert_event_id),
        CHECK ((kind = 'alert') = (alert_id IS NOT NULL AND alert_event_id IS NOT NULL AND event IS NOT NULL)),
        CHECK ((kind = 'test') = (recipient IS NOT NULL)),
        CHECK (status <> 'sent' OR sent_at IS NOT NULL)
    )
    """,
    "CREATE INDEX notification_outbox_queue_idx ON notification_outbox (mode, next_attempt_at) WHERE status = 'queued'",
    "CREATE INDEX notification_outbox_recent_idx ON notification_outbox (created_at DESC, id)",
    """
    CREATE INDEX notification_outbox_rate_idx ON notification_outbox (rule_id, sent_at)
        WHERE status = 'sent' AND mode = 'immediate'
    """,
    "CREATE INDEX alert_events_created_idx ON alert_events (created_at)",
]


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(sa.text(statement))


def downgrade() -> None:
    op.execute(sa.text("DROP INDEX alert_events_created_idx"))
    op.execute(sa.text("DROP TABLE notification_outbox"))
    op.execute(sa.text("DROP TABLE notification_rules"))
