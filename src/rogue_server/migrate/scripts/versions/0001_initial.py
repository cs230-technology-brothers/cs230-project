"""Initial schema: every table of architecture.md section 5, the audit and immutability triggers, the purges.

Created in one revision, ahead of the phase that first writes each table, so the grants of `migrate` stay coherent.
Grants are not here: `rogue_server.migrate.grants` applies them after every upgrade.
"""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TABLES = [
    """
    CREATE TABLE hosts (
        id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        name text NOT NULL,
        kind text NOT NULL CHECK (kind IN ('sensor', 'replay')),
        status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'active', 'disabled')),
        last_seen_at timestamptz,
        last_ip text,
        sensor_version text,
        scrubber_version text,
        capture_stats jsonb NOT NULL DEFAULT '{}',
        clock_skew_s double precision,
        late_redactions integer NOT NULL DEFAULT 0,
        unresolved_causes integer NOT NULL DEFAULT 0,
        created_at timestamptz NOT NULL DEFAULT now(),
        UNIQUE (name)
    )
    """,
    """
    CREATE TABLE enrollment_tokens (
        id text PRIMARY KEY,
        host_id uuid NOT NULL REFERENCES hosts (id) ON DELETE CASCADE,
        secret_sha256 bytea NOT NULL CHECK (octet_length(secret_sha256) = 32),
        status text NOT NULL DEFAULT 'unused' CHECK (status IN ('unused', 'used', 'revoked')),
        created_at timestamptz NOT NULL DEFAULT now(),
        expires_at timestamptz NOT NULL,
        used_at timestamptz
    )
    """,
    "CREATE INDEX enrollment_tokens_host_idx ON enrollment_tokens (host_id)",
    """
    CREATE TABLE host_tokens (
        id text PRIMARY KEY,
        host_id uuid NOT NULL REFERENCES hosts (id) ON DELETE CASCADE,
        secret_sha256 bytea NOT NULL CHECK (octet_length(secret_sha256) = 32),
        status text NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'grace', 'revoked')),
        created_at timestamptz NOT NULL DEFAULT now(),
        expires_at timestamptz NOT NULL,
        last_used_at timestamptz,
        rotation_id text,
        predecessor_id text REFERENCES host_tokens (id),
        grace_until timestamptz
    )
    """,
    "CREATE UNIQUE INDEX host_tokens_one_active_idx ON host_tokens (host_id) WHERE status = 'active'",
    "CREATE INDEX host_tokens_host_idx ON host_tokens (host_id)",
    """
    CREATE TABLE ingest_batches (
        batch_id uuid PRIMARY KEY,
        host_id uuid NOT NULL REFERENCES hosts (id) ON DELETE CASCADE,
        received_at timestamptz NOT NULL DEFAULT now(),
        scrubber_version text,
        n_sessions integer NOT NULL DEFAULT 0,
        n_events integer NOT NULL DEFAULT 0,
        n_duplicates integer NOT NULL DEFAULT 0,
        response jsonb NOT NULL DEFAULT '{}'
    )
    """,
    "CREATE INDEX ingest_batches_host_received_idx ON ingest_batches (host_id, received_at DESC)",
    """
    CREATE TABLE sessions (
        id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        host_id uuid NOT NULL REFERENCES hosts (id) ON DELETE CASCADE,
        session_id uuid NOT NULL,
        parent_session_id uuid,
        root_session_id uuid NOT NULL,
        started_at timestamptz NOT NULL,
        ended_at timestamptz,
        end_reason text CHECK (end_reason IN ('exit', 'idle', 'rotate')),
        last_event_at timestamptz,
        uid integer,
        name_hmac text,
        n_events integer NOT NULL DEFAULT 0,
        verdict text CHECK (verdict IN ('agent', 'human', 'mixed')),
        purged_at timestamptz,
        UNIQUE (host_id, session_id)
    )
    """,
    "CREATE INDEX sessions_host_started_idx ON sessions (host_id, started_at DESC)",
    "CREATE INDEX sessions_root_idx ON sessions (host_id, root_session_id)",
    "CREATE INDEX sessions_retention_idx ON sessions (last_event_at) WHERE purged_at IS NULL",
    """
    CREATE TABLE session_context (
        session_pk bigint PRIMARY KEY REFERENCES sessions (id) ON DELETE CASCADE,
        context jsonb NOT NULL DEFAULT '{}'
    )
    """,
    """
    CREATE TABLE events (
        id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        session_pk bigint NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
        seq integer NOT NULL CHECK (seq >= 0),
        ts timestamptz NOT NULL,
        kind text NOT NULL CHECK (kind IN ('typed_line', 'shell_c', 'exec')),
        text text NOT NULL,
        redactions jsonb NOT NULL DEFAULT '{}',
        truncated boolean NOT NULL DEFAULT false,
        nested_in bigint REFERENCES events (id) ON DELETE SET NULL,
        status text NOT NULL DEFAULT 'ok' CHECK (status IN ('ok', 'quarantined', 'unscored')),
        batch_id uuid REFERENCES ingest_batches (batch_id) ON DELETE SET NULL,
        UNIQUE (session_pk, seq),
        UNIQUE (id, kind),
        CHECK (nested_in IS NULL OR kind = 'shell_c')
    )
    """,
    "CREATE INDEX events_batch_idx ON events (batch_id)",
    """
    CREATE INDEX events_scorable_idx ON events (session_pk, seq)
        WHERE kind IN ('typed_line', 'shell_c') AND nested_in IS NULL AND status = 'ok'
    """,
    """
    CREATE TABLE event_context (
        event_id bigint PRIMARY KEY REFERENCES events (id) ON DELETE CASCADE,
        context jsonb NOT NULL DEFAULT '{}',
        cause_session_id uuid,
        cause_seq integer,
        is_shell boolean
    )
    """,
    """
    CREATE TABLE model_releases (
        tag text PRIMARY KEY,
        sha256 text NOT NULL,
        scrubber_version text NOT NULL,
        unwrap_version text NOT NULL,
        thresholds jsonb NOT NULL,
        created_at timestamptz NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE calibrations (
        calibration_hash text PRIMARY KEY,
        tag text NOT NULL REFERENCES model_releases (tag),
        calibration jsonb NOT NULL,
        created_at timestamptz NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE active_release (
        id smallint PRIMARY KEY DEFAULT 1 CHECK (id = 1),
        tag text NOT NULL REFERENCES model_releases (tag),
        runtime text NOT NULL CHECK (runtime IN ('cpu-fp32', 'cuda-bf16')),
        calibration_hash text REFERENCES calibrations (calibration_hash),
        activated_at timestamptz NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE scores (
        event_id bigint NOT NULL,
        part integer NOT NULL CHECK (part >= 0),
        kind text NOT NULL CHECK (kind IN ('typed_line', 'shell_c')),
        model_tag text NOT NULL,
        runtime text NOT NULL CHECK (runtime IN ('cpu-fp32', 'cuda-bf16')),
        status text NOT NULL CHECK (status IN ('scored', 'masked', 'skipped', 'unscored', 'failed')),
        reason text,
        unwrap_version text,
        unwrap_rule text,
        logodds double precision,
        scored_at timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (event_id, part, model_tag, runtime),
        FOREIGN KEY (event_id, kind) REFERENCES events (id, kind) ON DELETE CASCADE,
        CHECK (status <> 'scored' OR logodds IS NOT NULL)
    )
    """,
    """
    CREATE TABLE window_scores (
        session_pk bigint NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
        model_tag text NOT NULL,
        runtime text NOT NULL CHECK (runtime IN ('cpu-fp32', 'cuda-bf16')),
        window_index integer NOT NULL CHECK (window_index >= 0),
        first_seq integer NOT NULL,
        last_seq integer NOT NULL,
        n_commands integer NOT NULL,
        logodds double precision NOT NULL,
        scored_at timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (session_pk, model_tag, runtime, window_index)
    )
    """,
    """
    CREATE TABLE session_scores (
        id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        session_pk bigint NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
        model_tag text NOT NULL,
        runtime text NOT NULL CHECK (runtime IN ('cpu-fp32', 'cuda-bf16')),
        calibration_hash text REFERENCES calibrations (calibration_hash),
        n_kept integer NOT NULL DEFAULT 0,
        rolling double precision,
        rolling_max double precision,
        cusum double precision,
        cusum_max double precision,
        mean_logodds double precision,
        trigger_seq integer,
        updated_at timestamptz NOT NULL DEFAULT now(),
        UNIQUE NULLS NOT DISTINCT (session_pk, model_tag, runtime, calibration_hash)
    )
    """,
    """
    CREATE TABLE users (
        id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        email text NOT NULL CHECK (char_length(email) <= 254),
        password_hash text,
        role text NOT NULL CHECK (role IN ('analyst', 'admin')),
        disabled boolean NOT NULL DEFAULT false,
        must_change_password boolean NOT NULL DEFAULT true,
        failed_logins integer NOT NULL DEFAULT 0,
        locked_until timestamptz,
        last_login_at timestamptz,
        password_changed_at timestamptz,
        created_at timestamptz NOT NULL DEFAULT now(),
        oidc_issuer text,
        oidc_sub text
    )
    """,
    "CREATE UNIQUE INDEX users_email_lower_idx ON users (lower(email))",
    "CREATE UNIQUE INDEX users_oidc_idx ON users (oidc_issuer, oidc_sub) WHERE oidc_issuer IS NOT NULL",
    """
    CREATE TABLE auth_sessions (
        id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        token_sha256 bytea NOT NULL UNIQUE CHECK (octet_length(token_sha256) = 32),
        user_id uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
        created_at timestamptz NOT NULL DEFAULT now(),
        last_seen_at timestamptz NOT NULL DEFAULT now(),
        expires_at timestamptz NOT NULL,
        revoked_at timestamptz,
        ip text
    )
    """,
    "CREATE INDEX auth_sessions_user_idx ON auth_sessions (user_id) WHERE revoked_at IS NULL",
    """
    CREATE TABLE rate_limits (
        key text NOT NULL,
        window_start timestamptz NOT NULL,
        hits integer NOT NULL DEFAULT 0,
        PRIMARY KEY (key, window_start)
    )
    """,
    """
    CREATE TABLE alerts (
        id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        session_pk bigint NOT NULL UNIQUE REFERENCES sessions (id),
        calibration_hash text REFERENCES calibrations (calibration_hash),
        status text NOT NULL DEFAULT 'new' CHECK (status IN ('new', 'triaged', 'closed')),
        severity text NOT NULL CHECK (severity IN ('info', 'low', 'medium', 'high')),
        closed_severity text CHECK (closed_severity IN ('info', 'low', 'medium', 'high')),
        trigger text NOT NULL CHECK (trigger IN ('rolling', 'cusum')),
        trigger_seq integer NOT NULL,
        snapshot jsonb NOT NULL,
        opened_at timestamptz NOT NULL DEFAULT now(),
        updated_at timestamptz NOT NULL DEFAULT now(),
        closed_at timestamptz
    )
    """,
    "CREATE INDEX alerts_queue_idx ON alerts (status, severity, opened_at)",
    """
    CREATE TABLE alert_events (
        id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        alert_id uuid NOT NULL REFERENCES alerts (id) ON DELETE CASCADE,
        kind text NOT NULL CHECK (kind IN ('opened', 'severity', 'status', 'verdict', 'note', 'reopened')),
        actor_user_id uuid REFERENCES users (id) ON DELETE SET NULL,
        data jsonb NOT NULL DEFAULT '{}',
        note text CHECK (char_length(note) <= 500),
        created_at timestamptz NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX alert_events_alert_idx ON alert_events (alert_id, created_at)",
    """
    CREATE TABLE audit_log (
        id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        ts timestamptz NOT NULL DEFAULT now(),
        actor_type text NOT NULL CHECK (actor_type IN ('user', 'host', 'system')),
        actor_id text,
        action text NOT NULL,
        target_type text,
        target_id text,
        ip text,
        detail jsonb NOT NULL DEFAULT '{}'
    )
    """,
    "CREATE INDEX audit_log_ts_idx ON audit_log (ts)",
    "CREATE INDEX audit_log_action_idx ON audit_log (action, ts)",
    """
    CREATE TABLE jobs (
        id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        kind text NOT NULL CHECK (kind IN ('score_session', 'rescore', 'restat', 'export')),
        key text NOT NULL,
        state text NOT NULL DEFAULT 'queued' CHECK (state IN ('queued', 'running', 'done', 'failed')),
        priority integer NOT NULL DEFAULT 0,
        attempts integer NOT NULL DEFAULT 0,
        run_after timestamptz NOT NULL DEFAULT now(),
        locked_by text,
        locked_until timestamptz,
        dirty boolean NOT NULL DEFAULT false,
        last_error text,
        created_at timestamptz NOT NULL DEFAULT now(),
        updated_at timestamptz NOT NULL DEFAULT now(),
        UNIQUE (kind, key)
    )
    """,
    "CREATE INDEX jobs_claim_idx ON jobs (priority DESC, run_after) WHERE state IN ('queued', 'running')",
    """
    CREATE TABLE exports (
        id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        requested_by uuid REFERENCES users (id) ON DELETE SET NULL,
        status text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'done', 'failed')),
        path text,
        n_rows integer,
        created_at timestamptz NOT NULL DEFAULT now(),
        finished_at timestamptz,
        delete_after timestamptz,
        deleted_at timestamptz
    )
    """,
    """
    CREATE TABLE worker_heartbeats (
        worker_id text PRIMARY KEY,
        started_at timestamptz NOT NULL,
        beat_at timestamptz NOT NULL,
        release_tag text,
        runtime text,
        model_loaded boolean NOT NULL DEFAULT false,
        version text
    )
    """,
]

# The api writes only `unscored` rows into scores (scrubber mismatch at ingest); the worker writes the rest.
SCORES_GUARD = [
    """
    CREATE FUNCTION scores_insert_guard() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
        IF current_user = 'rogue_api' AND NEW.status <> 'unscored' THEN
            RAISE EXCEPTION 'rogue_api may only write unscored score rows' USING ERRCODE = 'insufficient_privilege';
        END IF;
        RETURN NEW;
    END $$
    """,
    """
    CREATE TRIGGER scores_insert_guard BEFORE INSERT ON scores
        FOR EACH ROW EXECUTE FUNCTION scores_insert_guard()
    """,
]

# audit_log is append-only except for purge_audit(), which sets a transaction-local flag.
AUDIT_GUARD = [
    """
    CREATE FUNCTION audit_log_guard() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
        IF TG_OP = 'DELETE' AND current_setting('rogue.purge_audit', true) = 'on'
           AND current_user = (SELECT pg_get_userbyid(relowner) FROM pg_class WHERE oid = 'audit_log'::regclass) THEN
            RETURN OLD;
        END IF;
        RAISE EXCEPTION 'audit_log is append-only' USING ERRCODE = 'insufficient_privilege';
    END $$
    """,
    """
    CREATE TRIGGER audit_log_no_change BEFORE UPDATE OR DELETE ON audit_log
        FOR EACH ROW EXECUTE FUNCTION audit_log_guard()
    """,
    """
    CREATE TRIGGER audit_log_no_truncate BEFORE TRUNCATE ON audit_log
        FOR EACH STATEMENT EXECUTE FUNCTION audit_log_guard()
    """,
]

# model_releases and calibrations are immutable; only active_release changes.
IMMUTABLE = [
    """
    CREATE FUNCTION reject_change() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
        RAISE EXCEPTION '% is immutable', TG_TABLE_NAME USING ERRCODE = 'insufficient_privilege';
    END $$
    """,
    *(
        stmt
        for table in ("model_releases", "calibrations")
        for stmt in (
            (
                f"CREATE TRIGGER {table}_immutable BEFORE UPDATE OR DELETE ON {table}"
                " FOR EACH ROW EXECUTE FUNCTION reject_change()"
            ),
            (
                f"CREATE TRIGGER {table}_no_truncate BEFORE TRUNCATE ON {table}"
                " FOR EACH STATEMENT EXECUTE FUNCTION reject_change()"
            ),
        )
    ),
]

SEARCH_PATH = "SET search_path = pg_catalog, public, pg_temp"

# Owned by rogue_owner and executable by rogue_worker only (grants.py); they bypass the runtime roles' lack of
# DELETE, so each one is narrow and takes only a retention period, which has a floor that a caller cannot lower.
MIN_EVENT_RETENTION_DAYS = 7
MIN_AUDIT_RETENTION_DAYS = 90

PURGES = [
    f"""
    CREATE FUNCTION purge_expired_events(retention_days integer) RETURNS bigint
    LANGUAGE plpgsql SECURITY DEFINER {SEARCH_PATH} AS $$
    DECLARE ids bigint[]; n bigint;
    BEGIN
        IF retention_days IS NULL OR retention_days < {MIN_EVENT_RETENTION_DAYS} THEN
            RAISE EXCEPTION 'retention_days must be at least {MIN_EVENT_RETENTION_DAYS}';
        END IF;
        SELECT array_agg(id) INTO ids FROM sessions
            WHERE purged_at IS NULL
              AND coalesce(last_event_at, started_at) < now() - make_interval(days => retention_days);
        IF ids IS NULL THEN RETURN 0; END IF;
        DELETE FROM events WHERE session_pk = ANY (ids);
        DELETE FROM window_scores WHERE session_pk = ANY (ids);
        DELETE FROM session_context WHERE session_pk = ANY (ids);
        UPDATE alert_events SET note = NULL
            WHERE note IS NOT NULL AND alert_id IN (SELECT id FROM alerts WHERE session_pk = ANY (ids));
        UPDATE sessions SET purged_at = now() WHERE id = ANY (ids);
        n := array_length(ids, 1);
        INSERT INTO audit_log (actor_type, action, detail)
            VALUES ('system', 'retention.purge', jsonb_build_object('sessions', n));
        RETURN n;
    END $$
    """,
    f"""
    CREATE FUNCTION purge_audit(retention_days integer) RETURNS bigint
    LANGUAGE plpgsql SECURITY DEFINER {SEARCH_PATH} AS $$
    DECLARE n bigint;
    BEGIN
        IF retention_days IS NULL OR retention_days < {MIN_AUDIT_RETENTION_DAYS} THEN
            RAISE EXCEPTION 'retention_days must be at least {MIN_AUDIT_RETENTION_DAYS}';
        END IF;
        PERFORM set_config('rogue.purge_audit', 'on', true);
        DELETE FROM audit_log WHERE ts < now() - make_interval(days => retention_days);
        GET DIAGNOSTICS n = ROW_COUNT;
        PERFORM set_config('rogue.purge_audit', 'off', true);
        IF n > 0 THEN
            INSERT INTO audit_log (actor_type, action, detail)
                VALUES ('system', 'audit.purge', jsonb_build_object('rows', n));
        END IF;
        RETURN n;
    END $$
    """,
    f"""
    CREATE FUNCTION purge_auth_housekeeping() RETURNS bigint
    LANGUAGE plpgsql SECURITY DEFINER {SEARCH_PATH} AS $$
    DECLARE n bigint; total bigint := 0;
    BEGIN
        DELETE FROM auth_sessions
            WHERE expires_at < now() - interval '1 day' OR revoked_at < now() - interval '1 day';
        GET DIAGNOSTICS n = ROW_COUNT; total := total + n;
        DELETE FROM rate_limits WHERE window_start < now() - interval '1 day';
        GET DIAGNOSTICS n = ROW_COUNT; total := total + n;
        DELETE FROM worker_heartbeats WHERE beat_at < now() - interval '1 day';
        GET DIAGNOSTICS n = ROW_COUNT; total := total + n;
        RETURN total;
    END $$
    """,
]

DROP_ORDER = [
    "worker_heartbeats",
    "exports",
    "jobs",
    "audit_log",
    "alert_events",
    "alerts",
    "rate_limits",
    "auth_sessions",
    "users",
    "session_scores",
    "window_scores",
    "scores",
    "active_release",
    "calibrations",
    "model_releases",
    "event_context",
    "events",
    "session_context",
    "sessions",
    "ingest_batches",
    "host_tokens",
    "enrollment_tokens",
    "hosts",
]


def upgrade() -> None:
    for statement in [*TABLES, *SCORES_GUARD, *AUDIT_GUARD, *IMMUTABLE, *PURGES]:
        op.execute(sa.text(statement))


def downgrade() -> None:
    for table in DROP_ORDER:
        op.execute(sa.text(f"DROP TABLE {table} CASCADE"))
    for function in (
        "purge_expired_events(integer)",
        "purge_audit(integer)",
        "purge_auth_housekeeping()",
        "scores_insert_guard()",
        "audit_log_guard()",
        "reject_change()",
    ):
        op.execute(sa.text(f"DROP FUNCTION IF EXISTS {function}"))
