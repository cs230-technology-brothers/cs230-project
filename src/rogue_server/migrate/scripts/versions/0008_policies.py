"""Phase 4: versioned detection policies (architecture.md, "Detection policies").

`policies` holds immutable, hash-sealed versions of the alert rule's editable settings; `active_policy` points at the
one in force. `session_scores` and the alert snapshot record which version produced them. `base_calibration_hash` has
no foreign key: the migrate step seeds Balanced from the calibration file before the worker registers that calibration.
"""

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None

STATEMENTS = [
    """
    CREATE TABLE policies (
        id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        group_id uuid,
        version integer NOT NULL CHECK (version >= 1),
        kind text NOT NULL CHECK (kind IN ('preset', 'advanced')),
        preset text CHECK (preset IN ('sensitive', 'balanced', 'conservative')),
        "values" jsonb NOT NULL CHECK (jsonb_typeof("values") = 'object'),
        base_calibration_hash text NOT NULL,
        policy_hash text NOT NULL UNIQUE CHECK (policy_hash ~ '^[0-9a-f]{64}$'),
        note text NOT NULL CHECK (char_length(note) BETWEEN 1 AND 500),
        created_by uuid,
        created_at timestamptz NOT NULL DEFAULT now(),
        CHECK ((kind = 'preset') = (preset IS NOT NULL)),
        UNIQUE NULLS NOT DISTINCT (group_id, version)
    )
    """,
    """
    CREATE TABLE active_policy (
        id smallint PRIMARY KEY DEFAULT 1 CHECK (id = 1),
        policy_id bigint NOT NULL REFERENCES policies (id),
        activated_at timestamptz NOT NULL DEFAULT now(),
        activated_by uuid
    )
    """,
    "ALTER TABLE session_scores ADD COLUMN policy_id bigint REFERENCES policies (id)",
    "ALTER TABLE session_scores ADD COLUMN policy_version integer",
    "ALTER TABLE session_scores ADD COLUMN policy_hash text",
    """
    ALTER TABLE session_scores ADD CONSTRAINT session_scores_key
        UNIQUE NULLS NOT DISTINCT (session_pk, model_tag, runtime, calibration_hash, policy_hash)
    """,
    # Versions are history: nobody edits or removes one, not even the owner by accident.
    """
    CREATE TRIGGER policies_immutable BEFORE UPDATE OR DELETE ON policies
        FOR EACH ROW EXECUTE FUNCTION reject_change()
    """,
    """
    CREATE TRIGGER policies_no_truncate BEFORE TRUNCATE ON policies
        FOR EACH STATEMENT EXECUTE FUNCTION reject_change()
    """,
]


def _old_key() -> str | None:
    return (
        op.get_bind()
        .execute(
            sa.text(
                "SELECT conname FROM pg_constraint WHERE conrelid = 'session_scores'::regclass AND contype = 'u'"
                " AND conname <> 'session_scores_key'"
            )
        )
        .scalar()
    )


def upgrade() -> None:
    old = _old_key()
    if old is not None:
        op.execute(sa.text(f'ALTER TABLE session_scores DROP CONSTRAINT "{old}"'))
    for statement in STATEMENTS:
        op.execute(sa.text(statement))


def downgrade() -> None:
    """Loses data: deletes every policy-scored `session_scores` row and drops all policy versions and the
    active-policy pointer. Back up first."""
    op.execute(sa.text("DELETE FROM session_scores WHERE policy_hash IS NOT NULL"))
    op.execute(sa.text("ALTER TABLE session_scores DROP CONSTRAINT session_scores_key"))
    for column in ("policy_hash", "policy_version", "policy_id"):
        op.execute(sa.text(f"ALTER TABLE session_scores DROP COLUMN {column}"))
    op.execute(
        sa.text(
            "ALTER TABLE session_scores ADD UNIQUE NULLS NOT DISTINCT (session_pk, model_tag, runtime,"
            " calibration_hash)"
        )
    )
    op.execute(sa.text("DROP TABLE active_policy"))
    op.execute(sa.text("DROP TABLE policies"))
