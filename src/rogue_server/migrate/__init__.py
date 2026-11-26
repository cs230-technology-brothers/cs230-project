"""The migrate pipeline (architecture.md section 5): roles, Alembic as the owner, grants, the first admin."""

import logging

import psycopg
from sqlalchemy import text

from rogue_server.db import make_engine
from rogue_server.migrate import grants, roles, schema, seed
from rogue_server.settings import Settings

log = logging.getLogger("rogue.migrate")


def run(settings: Settings) -> None:
    assert settings.rogue_db_admin_url is not None and settings.database_url is not None
    with roles.admin_connection(settings.rogue_db_admin_url) as admin:
        _locked_bootstrap(admin, settings)
    engine = make_engine(settings.database_url, "rogue-migrate", pool_size=1)
    try:
        with engine.begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": roles.LOCK_KEY})
            grants.close_new_functions(conn)
            schema.upgrade_to_head(conn)
            grants.apply(conn)
            seed.bootstrap_admin(conn, settings)
            seed.seed_dev_enroll_token(conn, settings)
            seed.seed_balanced_policy(conn, settings)
    finally:
        engine.dispose()
    log.info("migrations applied", extra={"status": 0})


def _locked_bootstrap(admin: psycopg.Connection, settings: Settings) -> None:
    admin.execute("SELECT pg_advisory_lock(%s)", (roles.LOCK_KEY,))
    try:
        roles.bootstrap_roles(admin, settings)
    finally:
        admin.execute("SELECT pg_advisory_unlock(%s)", (roles.LOCK_KEY,))
