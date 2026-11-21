"""A throwaway database on the test cluster and the URLs of the four roles."""

import secrets
import uuid

import psycopg
from pydantic import SecretStr
from sqlalchemy import Engine, text
from sqlalchemy.engine import URL

from rogue_server.db import make_engine
from rogue_server.migrate.roles import API, NOTIFIER, OWNER, WORKER
from rogue_server.settings import Settings


def new_passwords() -> dict[str, str]:
    return {role: secrets.token_urlsafe(32) for role in (OWNER, API, WORKER, NOTIFIER)}


class Cluster:
    """A fresh database on the test cluster, its admin URL and the four role URLs."""

    def __init__(self, admin: URL, database: str, passwords: dict[str, str]) -> None:
        self.admin = admin.set(database=database)
        self.database = database
        self.passwords = passwords

    def role_url(self, role: str, driver: str = "postgresql+psycopg") -> URL:
        return self.admin.set(drivername=driver, username=role, password=self.passwords[role])

    def settings(self, **overrides: object) -> Settings:
        fields: dict[str, object] = {
            "rogue_env": "development",
            "rogue_public_url": "http://localhost:8080",
            "database_url": SecretStr(self.role_url(OWNER).render_as_string(hide_password=False)),
            "rogue_db_admin_url": SecretStr(
                self.admin.set(drivername="postgresql+psycopg").render_as_string(hide_password=False)
            ),
            "rogue_db_owner_password": SecretStr(self.passwords[OWNER]),
            "rogue_db_api_password": SecretStr(self.passwords[API]),
            "rogue_db_worker_password": SecretStr(self.passwords[WORKER]),
            "rogue_db_notifier_password": SecretStr(self.passwords[NOTIFIER]),
            "rogue_bootstrap_admin_email": "admin@rogue.localhost",
            "rogue_bootstrap_admin_password": SecretStr(secrets.token_urlsafe(24)),
        }
        fields.update(overrides)
        return Settings(**fields)  # ty: ignore[invalid-argument-type]

    def connect(self, role: str) -> psycopg.Connection:
        return psycopg.connect(self.role_url(role, "postgresql").render_as_string(hide_password=False), autocommit=True)

    def engine(self, role: str) -> Engine:
        return make_engine(self.role_url(role).render_as_string(hide_password=False), f"test-{role}", pool_size=2)


def seed_session(
    engine: Engine, events: list[tuple[str, str]], nested: dict[int, int] | None = None, status: str = "ok"
) -> tuple[int, list[int]]:
    """Insert a host, a session and its events through the api role. `nested` maps an event index to its parent's."""
    nested = nested or {}
    ids: list[int] = []
    with engine.begin() as conn:
        host = conn.execute(
            text("INSERT INTO hosts (name, kind) VALUES (:name, 'replay') RETURNING id"),
            {"name": f"test-{secrets.token_hex(6)}"},
        ).scalar_one()
        session_id = str(uuid.uuid4())
        session_pk = conn.execute(
            text(
                "INSERT INTO sessions (host_id, session_id, root_session_id, started_at, last_event_at)"
                " VALUES (:host, :sid, :sid, now(), now()) RETURNING id"
            ),
            {"host": host, "sid": session_id},
        ).scalar_one()
        for seq, (kind, body) in enumerate(events):
            parent = ids[nested[seq]] if seq in nested else None
            ids.append(
                conn.execute(
                    text(
                        "INSERT INTO events (session_pk, seq, ts, kind, text, nested_in, status)"
                        " VALUES (:pk, :seq, now(), :kind, :body, :parent, :status) RETURNING id"
                    ),
                    {"pk": session_pk, "seq": seq, "kind": kind, "body": body, "parent": parent, "status": status},
                ).scalar_one()
            )
    return session_pk, ids
