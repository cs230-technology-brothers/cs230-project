"""Phase 6a: host groups and per-group detection policy overrides (architecture.md, "Host groups").

A host belongs to at most one group. `active_policy` holds one row per scope: the global policy (`group_id` null) and
at most one override per group. A group's policy versions live in `policies` (`group_id` already exists there, numbered
per scope); `policies.group_id` has no foreign key because versions are immutable history that outlives the group.
`session_scores` records which scope produced a score.
"""

import sqlalchemy as sa
from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None

STATEMENTS = [
    """
    CREATE TABLE host_groups (
        id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        name text NOT NULL CHECK (char_length(name) BETWEEN 1 AND 64),
        description text NOT NULL DEFAULT '' CHECK (char_length(description) <= 500),
        created_by uuid REFERENCES users (id) ON DELETE SET NULL,
        created_at timestamptz NOT NULL DEFAULT now()
    )
    """,
    "CREATE UNIQUE INDEX host_groups_name_key ON host_groups (lower(name))",
    """
    CREATE TABLE host_group_members (
        host_id uuid PRIMARY KEY REFERENCES hosts (id) ON DELETE CASCADE,
        group_id uuid NOT NULL REFERENCES host_groups (id) ON DELETE RESTRICT,
        assigned_by uuid REFERENCES users (id) ON DELETE SET NULL,
        assigned_at timestamptz NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX host_group_members_group_idx ON host_group_members (group_id)",
    # One row per scope: the singleton `id` becomes the scope (`group_id`, null for the global policy).
    "ALTER TABLE active_policy DROP COLUMN id",
    "ALTER TABLE active_policy ADD COLUMN group_id uuid REFERENCES host_groups (id) ON DELETE CASCADE",
    "ALTER TABLE active_policy ADD CONSTRAINT active_policy_scope_key UNIQUE NULLS NOT DISTINCT (group_id)",
    """
    CREATE FUNCTION active_policy_scope() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
        IF NOT EXISTS (
            SELECT 1 FROM policies p WHERE p.id = NEW.policy_id AND p.group_id IS NOT DISTINCT FROM NEW.group_id) THEN
            RAISE EXCEPTION 'the policy belongs to another scope' USING ERRCODE = 'check_violation';
        END IF;
        RETURN NEW;
    END $$
    """,
    """
    CREATE TRIGGER active_policy_scope BEFORE INSERT OR UPDATE ON active_policy
        FOR EACH ROW EXECUTE FUNCTION active_policy_scope()
    """,
    # The runtime roles may delete a group's override (back to inherit) but never the global pointer.
    """
    CREATE FUNCTION active_policy_keep_global() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
        IF OLD.group_id IS NULL AND current_user <> (
            SELECT pg_get_userbyid(relowner) FROM pg_class WHERE oid = 'active_policy'::regclass) THEN
            RAISE EXCEPTION 'the global policy pointer cannot be deleted' USING ERRCODE = 'insufficient_privilege';
        END IF;
        RETURN OLD;
    END $$
    """,
    """
    CREATE TRIGGER active_policy_keep_global BEFORE DELETE ON active_policy
        FOR EACH ROW EXECUTE FUNCTION active_policy_keep_global()
    """,
    "ALTER TABLE session_scores ADD COLUMN policy_scope text CHECK (policy_scope IN ('global', 'group'))",
    "ALTER TABLE session_scores ADD COLUMN policy_group_id uuid",
]


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(sa.text(statement))


def downgrade() -> None:
    for column in ("policy_group_id", "policy_scope"):
        op.execute(sa.text(f"ALTER TABLE session_scores DROP COLUMN {column}"))
    for name in ("active_policy_keep_global", "active_policy_scope"):
        op.execute(sa.text(f"DROP TRIGGER {name} ON active_policy"))
        op.execute(sa.text(f"DROP FUNCTION {name}()"))
    op.execute(sa.text("DELETE FROM active_policy WHERE group_id IS NOT NULL"))
    op.execute(sa.text("ALTER TABLE active_policy DROP COLUMN group_id"))
    op.execute(sa.text("ALTER TABLE active_policy ADD COLUMN id smallint PRIMARY KEY DEFAULT 1 CHECK (id = 1)"))
    op.execute(sa.text("DROP TABLE host_group_members"))
    op.execute(sa.text("DROP TABLE host_groups"))
