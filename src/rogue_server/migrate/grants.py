"""Step 3: the grant matrix of architecture.md section 5, applied as `rogue_owner` after every upgrade.

Default deny: all privileges of the runtime roles are revoked first, so a new table is closed to them until it is
listed here (and apply() refuses to run while a table is unlisted).
"""

from sqlalchemy import Connection, text

from rogue_server.migrate.roles import API, NOTIFIER, WORKER

# rogue_api: DML on what ingest, auth and triage write. `scores` takes only `unscored` rows (a trigger), and
# `audit_log` only INSERT and SELECT. Deletes go through the purge functions, except a trusted device that is locked
# or evicted.
API_TABLES: dict[str, str] = {
    "hosts": "SELECT, INSERT, UPDATE",
    "enrollment_tokens": "SELECT, INSERT, UPDATE",
    "host_tokens": "SELECT, INSERT, UPDATE",
    "ingest_batches": "SELECT, INSERT, UPDATE",
    "sessions": "SELECT, INSERT, UPDATE",
    "session_context": "SELECT, INSERT, UPDATE",
    "events": "SELECT, INSERT",
    "event_context": "SELECT, INSERT",
    "scores": "SELECT, INSERT",
    "window_scores": "SELECT",
    "session_scores": "SELECT",
    "model_releases": "SELECT",
    "calibrations": "SELECT",
    "active_release": "SELECT",
    "policies": "SELECT, INSERT",  # immutable versions: the api adds one, never edits it
    "active_policy": "SELECT, INSERT, UPDATE, DELETE",  # DELETE: a group's override goes back to inherit
    "host_groups": "SELECT, INSERT, UPDATE, DELETE",
    "host_group_members": "SELECT, INSERT, UPDATE, DELETE",
    "suppression_rules": "SELECT, INSERT, UPDATE, DELETE",
    "suppression_hits": "SELECT",  # written by the worker; deleted with its rule or session by the foreign keys
    "alerts": "SELECT, INSERT, UPDATE",
    "alert_events": "SELECT, INSERT",
    "notification_rules": "SELECT, INSERT, UPDATE, DELETE",
    "notification_outbox": "SELECT, INSERT",  # INSERT: a test email; the notifier queues and delivers the rest
    "users": "SELECT, INSERT, UPDATE",
    "auth_sessions": "SELECT, INSERT, UPDATE",
    "trusted_devices": "SELECT, INSERT, UPDATE, DELETE",  # a locked or evicted device is deleted
    "rate_limits": "SELECT, INSERT, UPDATE",
    "audit_log": "SELECT, INSERT",
    "jobs": "SELECT, INSERT, UPDATE",
    "exports": "SELECT, INSERT, UPDATE",
    "worker_heartbeats": "SELECT",
    "alembic_version": "SELECT",
}

# rogue_worker: no privilege on event_context, session_context, ingest_batches, users, host_tokens,
# enrollment_tokens, auth_sessions, trusted_devices and rate_limits, so capture context never reaches the model.
# Of `sessions` it reads four columns (WORKER_COLUMNS) and of `hosts` none: the process tree, the capture-path
# columns and the sensor's health numbers stay out of its reach too.
WORKER_TABLES: dict[str, str] = {
    "jobs": "SELECT, INSERT, UPDATE, DELETE",
    "scores": "SELECT, INSERT, UPDATE, DELETE",
    "window_scores": "SELECT, INSERT, UPDATE, DELETE",
    "session_scores": "SELECT, INSERT, UPDATE, DELETE",
    "alerts": "SELECT, INSERT, UPDATE",
    "alert_events": "SELECT, INSERT",
    "exports": "SELECT, INSERT, UPDATE, DELETE",
    "worker_heartbeats": "SELECT, INSERT, UPDATE, DELETE",
    "model_releases": "SELECT, INSERT",
    "calibrations": "SELECT, INSERT",
    "active_release": "SELECT, INSERT, UPDATE",
    "policies": "SELECT",  # the worker applies the active policy and never writes one
    "active_policy": "SELECT",
    "host_groups": "SELECT",  # the worker resolves a host's group policy; it writes neither
    "host_group_members": "SELECT",
    "suppression_rules": "SELECT",  # plus UPDATE on the hit columns only (WORKER_RULE_HIT_COLUMNS)
    "suppression_hits": "SELECT, INSERT, UPDATE",
    "audit_log": "INSERT",
    "alembic_version": "SELECT",
}
# rogue_notifier: reads what an email says (alerts, their events, the host name and user id, the group) and the rules,
# and owns the outbox. It has no privilege on the context tables, on `users` (it never sees a password hash), on
# `host_tokens` or on `audit_log`; the SMTP password reaches it by environment only, never through the database.
NOTIFIER_TABLES: dict[str, str] = {
    "alerts": "SELECT",
    "alert_events": "SELECT",
    "host_group_members": "SELECT",
    "notification_rules": "SELECT",
    "notification_outbox": "SELECT, INSERT, UPDATE, DELETE",  # DELETE: delivery rows past their retention
    "alembic_version": "SELECT",
}
NOTIFIER_COLUMNS: dict[str, tuple[str, ...]] = {
    "hosts": ("id", "name"),
    "sessions": ("id", "host_id", "uid"),
    "events": ("id", "session_pk", "seq", "kind", "text", "status", "nested_in"),  # redacted text, opt-in rules only
}
WORKER_EVENT_COLUMNS = ("id", "session_pk", "seq", "ts", "kind", "text", "status", "nested_in")
# What worker/alerts.py and worker/suppress.py read: the host and user id of a session (rule matching, the host's
# group) and its scrub-quarantine count (the evasion alert).
WORKER_COLUMNS: dict[str, tuple[str, ...]] = {"sessions": ("id", "host_id", "uid", "scrub_quarantined")}
WORKER_RULE_HIT_COLUMNS = ("hit_count", "last_hit_at")
PURGE_FUNCTIONS = (
    "purge_expired_events(integer)",
    "purge_audit(integer)",
    "purge_auth_housekeeping()",
    "purge_ingest_batches(integer)",
)
# Tables nobody but the owner may read at all (none yet); listed so apply() knows they are deliberate.
NO_RUNTIME_ACCESS: set[str] = set()


def close_new_functions(conn: Connection) -> None:
    """Functions the owner creates from now on start without EXECUTE for PUBLIC."""
    conn.execute(text("ALTER DEFAULT PRIVILEGES REVOKE EXECUTE ON FUNCTIONS FROM PUBLIC"))


def apply(conn: Connection) -> None:
    existing = set(conn.execute(text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")).scalars())
    unlisted = existing - API_TABLES.keys() - NO_RUNTIME_ACCESS
    if unlisted:
        raise RuntimeError(f"tables without a grant decision: {', '.join(sorted(unlisted))}")
    conn.execute(text(f"REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {API}, {WORKER}, {NOTIFIER}"))
    conn.execute(text("REVOKE ALL ON ALL FUNCTIONS IN SCHEMA public FROM PUBLIC"))
    for table, privileges in API_TABLES.items():
        conn.execute(text(f"GRANT {privileges} ON {table} TO {API}"))
    for table, privileges in WORKER_TABLES.items():
        conn.execute(text(f"GRANT {privileges} ON {table} TO {WORKER}"))
    for table, privileges in NOTIFIER_TABLES.items():
        conn.execute(text(f"GRANT {privileges} ON {table} TO {NOTIFIER}"))
    for table, names in NOTIFIER_COLUMNS.items():
        conn.execute(text(f"GRANT SELECT ({', '.join(names)}) ON {table} TO {NOTIFIER}"))
    columns = ", ".join(WORKER_EVENT_COLUMNS)
    conn.execute(text(f"GRANT SELECT ({columns}) ON events TO {WORKER}"))
    for table, names in WORKER_COLUMNS.items():
        conn.execute(text(f"GRANT SELECT ({', '.join(names)}) ON {table} TO {WORKER}"))
    hit_columns = ", ".join(WORKER_RULE_HIT_COLUMNS)
    conn.execute(text(f"GRANT UPDATE ({hit_columns}) ON suppression_rules TO {WORKER}"))
    for function in PURGE_FUNCTIONS:
        conn.execute(text(f"GRANT EXECUTE ON FUNCTION {function} TO {WORKER}"))
