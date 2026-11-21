"""Phase 6b: alert suppression rules (architecture.md, "Suppression rules").

A rule matches on what the worker may see (host, host group, user id, a literal command pattern), never on capture
context. `suppression_hits` holds one row per (rule, session): the dedupe behind the rule's once-per-session hit count.
`session_scores.suppressed_by` records the rule that decided a session's outcome.
"""

import sqlalchemy as sa
from alembic import op

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None

STATEMENTS = [
    # A rule on a deleted host or group is deleted with it: a null scope would widen the rule, never narrow it.
    """
    CREATE TABLE suppression_rules (
        id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        name text NOT NULL CHECK (char_length(name) BETWEEN 1 AND 80),
        host_id uuid REFERENCES hosts (id) ON DELETE CASCADE,
        group_id uuid REFERENCES host_groups (id) ON DELETE CASCADE,
        uid bigint CHECK (uid BETWEEN 0 AND 4294967295),
        pattern text CHECK (char_length(pattern) BETWEEN 1 AND 200),
        pattern_kind text CHECK (pattern_kind IN ('contains', 'prefix')),
        effect text NOT NULL CHECK (effect IN ('suppress', 'lower')),
        reason text NOT NULL CHECK (char_length(reason) BETWEEN 1 AND 500),
        expires_at timestamptz NOT NULL,
        enabled boolean NOT NULL DEFAULT true,
        created_by uuid REFERENCES users (id) ON DELETE SET NULL,
        created_at timestamptz NOT NULL DEFAULT now(),
        hit_count integer NOT NULL DEFAULT 0,
        last_hit_at timestamptz,
        CHECK ((pattern IS NULL) = (pattern_kind IS NULL)),
        CHECK (host_id IS NOT NULL OR group_id IS NOT NULL OR uid IS NOT NULL OR pattern IS NOT NULL)
    )
    """,
    "CREATE INDEX suppression_rules_active_idx ON suppression_rules (expires_at) WHERE enabled",
    """
    CREATE TABLE suppression_hits (
        rule_id uuid NOT NULL REFERENCES suppression_rules (id) ON DELETE CASCADE,
        session_pk bigint NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
        effect text NOT NULL CHECK (effect IN ('suppress', 'lower')),
        first_hit_at timestamptz NOT NULL DEFAULT now(),
        last_hit_at timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (rule_id, session_pk)
    )
    """,
    "CREATE INDEX suppression_hits_recent_idx ON suppression_hits (last_hit_at)",
    "CREATE INDEX suppression_hits_session_idx ON suppression_hits (session_pk)",
    "ALTER TABLE session_scores ADD COLUMN suppressed_by uuid REFERENCES suppression_rules (id) ON DELETE SET NULL",
]


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(sa.text(statement))


def downgrade() -> None:
    op.execute(sa.text("ALTER TABLE session_scores DROP COLUMN suppressed_by"))
    op.execute(sa.text("DROP TABLE suppression_hits"))
    op.execute(sa.text("DROP TABLE suppression_rules"))
