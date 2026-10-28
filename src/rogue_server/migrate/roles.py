"""Step 1: create or update the four database roles with the admin URL (architecture.md section 5)."""

import logging

import psycopg
from psycopg import sql
from pydantic import SecretStr
from sqlalchemy.engine import make_url

from rogue_server.settings import Settings

log = logging.getLogger("rogue.migrate")

OWNER, API, WORKER, NOTIFIER = "rogue_owner", "rogue_api", "rogue_worker", "rogue_notifier"
ROLES = (OWNER, API, WORKER, NOTIFIER)
LOCK_KEY = 5_207_001  # advisory lock: concurrent migrate runs (a cloud rolling deploy) take turns


def admin_connection(admin_url: SecretStr) -> psycopg.Connection:
    url = make_url(admin_url.get_secret_value()).set(drivername="postgresql")
    return psycopg.connect(url.render_as_string(hide_password=False), autocommit=True)


def _passwords(settings: Settings) -> dict[str, SecretStr]:
    passwords = {
        OWNER: settings.rogue_db_owner_password,
        API: settings.rogue_db_api_password,
        WORKER: settings.rogue_db_worker_password,
        NOTIFIER: settings.rogue_db_notifier_password,
    }
    assert all(value is not None for value in passwords.values())  # Settings.check("migrate") guarantees it
    return {role: value for role, value in passwords.items() if value is not None}


class RoleError(RuntimeError):
    """A pre-existing role has attributes the bootstrap refuses to manage."""


def check_role(conn: psycopg.Connection, role: str) -> None:
    """Fail if the role has a privilege it must not have (a managed Postgres may not let us ALTER them away)."""
    attributes = conn.execute(
        "SELECT rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls, rolcanlogin"
        " FROM pg_roles WHERE rolname = %s",
        (role,),
    ).fetchone()
    assert attributes is not None
    names = ("SUPERUSER", "CREATEDB", "CREATEROLE", "REPLICATION", "BYPASSRLS")
    problems = [name for name, on in zip(names, attributes, strict=False) if on]
    if not attributes[5]:
        problems.append("missing LOGIN")
    memberships = [
        row[0]
        for row in conn.execute(
            "SELECT g.rolname FROM pg_auth_members m JOIN pg_roles g ON g.oid = m.roleid"
            " JOIN pg_roles u ON u.oid = m.member WHERE u.rolname = %s ORDER BY 1",
            (role,),
        )
    ]
    if memberships:
        problems.append("member of " + ", ".join(memberships))
    if problems:
        raise RoleError(f"role {role} must be an unprivileged login role: {'; '.join(problems)}")


def bootstrap_roles(conn: psycopg.Connection, settings: Settings) -> None:
    """Idempotent: a rotated password applies on the next run. An existing role only gets its password set."""
    for role, password in _passwords(settings).items():
        exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone() is not None
        # The server receives a SCRAM verifier, not the password.
        verifier = conn.pgconn.encrypt_password(password.get_secret_value().encode(), role.encode()).decode()
        attributes = (
            sql.SQL("PASSWORD {verifier}")
            if exists
            else sql.SQL("LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS PASSWORD {verifier}")
        )
        conn.execute(
            sql.SQL("{verb} ROLE {role} ").format(
                verb=sql.SQL("ALTER" if exists else "CREATE"), role=sql.Identifier(role)
            )
            + attributes.format(verifier=sql.Literal(verifier))
        )
        check_role(conn, role)
    database = sql.Identifier(conn.info.dbname)
    everyone = sql.SQL(", ").join(sql.Identifier(role) for role in ROLES)
    runtime = sql.SQL(", ").join(sql.Identifier(role) for role in (API, WORKER, NOTIFIER))
    statements = [
        sql.SQL("REVOKE ALL ON DATABASE {db} FROM PUBLIC").format(db=database),
        sql.SQL("GRANT CONNECT ON DATABASE {db} TO {everyone}").format(db=database, everyone=everyone),
        sql.SQL("GRANT CREATE ON DATABASE {db} TO {owner}").format(db=database, owner=sql.Identifier(OWNER)),
        sql.SQL("GRANT USAGE, CREATE ON SCHEMA public TO {owner}").format(owner=sql.Identifier(OWNER)),
        sql.SQL("GRANT USAGE ON SCHEMA public TO {runtime}").format(runtime=runtime),
        sql.SQL("REVOKE CREATE ON SCHEMA public FROM PUBLIC"),
    ]
    for statement in statements:
        conn.execute(statement)
    log.info("roles ready")
