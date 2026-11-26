"""Builders for ingest batches and the requests that carry them."""

import gzip
import json
import secrets
import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from rogue_server.api.ingest import store
from rogue_server.settings import Settings
from rogue_server.tokens import new_token

TS = "2026-10-25T12:00:00Z"


def context(*, pid: int = 100, ppid: int = 1, comm: str = "bash") -> dict[str, Any]:
    return {"pid": pid, "ppid": ppid, "comm": comm, "parent_comm": "sshd", "has_tty": True}


def event(seq: int, kind: str = "typed_line", text: str = "ls -la", **extra: Any) -> dict[str, Any]:
    return {"seq": seq, "ts": TS, "kind": kind, "text": text, "context": context(), **extra}


def session(events: list[dict[str, Any]], session_id: str | None = None, **extra: Any) -> dict[str, Any]:
    return {
        "session_id": session_id or str(uuid.uuid4()),
        "started_at": TS,
        "user": {"uid": 1000, "name_hmac": "a" * 32},
        "context": {"has_tty": True, "anchor_comm": "sshd"},
        "events": events,
        **extra,
    }


def batch(
    host_id: str,
    sessions: list[dict[str, Any]],
    *,
    scrubber_version: str,
    batch_id: str | None = None,
) -> dict[str, Any]:
    return {
        "host_id": host_id,
        "batch_id": batch_id or str(uuid.uuid4()),
        "sent_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "sensor_version": "0.1.0",
        "scrubber_version": scrubber_version,
        "capture_stats": {},
        "sessions": sessions,
    }


def dump(value: Any) -> bytes:
    return json.dumps(value).encode()


def headers(token: str | None = None, *, gzipped: bool = False) -> dict[str, str]:
    out = {"Content-Type": "application/json"}
    if token is not None:
        out["Authorization"] = f"Bearer {token}"
    if gzipped:
        out["Content-Encoding"] = "gzip"
    return out


def gz(data: bytes) -> bytes:
    return gzip.compress(data, mtime=0)


class Ingest:
    """An api app on the migrated database, plus the owner engine to look at what it wrote."""

    def __init__(self, client: TestClient, api: Engine, owner: Engine, settings: Settings) -> None:
        self.client = client
        self.api = api
        self.owner = owner
        self.settings = settings

    @property
    def scrubber_version(self) -> str:
        """What /config tells a sensor to use (a worker test may have activated a release in this database)."""
        with self.owner.connect() as conn:
            return store.active_release(conn, self.settings).scrubber_version

    def q(self, sql: str, **params: Any) -> list[Any]:
        with self.owner.begin() as conn:
            result = conn.execute(text(sql), params)
            return list(result.all()) if result.returns_rows else []

    def host(self, *, kind: str = "sensor") -> tuple[str, str]:
        """A pending host with an unused enrollment token: (host_id, `rge_` token)."""
        token, token_id, digest = new_token("rge")
        with self.owner.begin() as conn:
            host_id = conn.execute(
                text("INSERT INTO hosts (name, kind) VALUES (:name, :kind) RETURNING id"),
                {"name": f"test-{secrets.token_hex(6)}", "kind": kind},
            ).scalar_one()
            conn.execute(
                text(
                    "INSERT INTO enrollment_tokens (id, host_id, secret_sha256, expires_at)"
                    " VALUES (:id, :host, :digest, now() + interval '1 hour')"
                ),
                {"id": token_id, "host": host_id, "digest": digest},
            )
        return str(host_id), token

    def enroll(self, token: str, body: bytes = b'{"sensor_version": "0.1.0"}') -> Any:
        return self.client.post("/api/v1/ingest/enroll", content=body, headers=headers(token))

    def enrolled(self) -> tuple[str, str]:
        """An active host: (host_id, `rgh_` token)."""
        host_id, token = self.host()
        response = self.enroll(token)
        assert response.status_code == 200, response.text
        return host_id, response.json()["host_token"]

    def rotate(self, token: str | None, rotation_id: str = "rotation-0001") -> Any:
        body = dump({"rotation_id": rotation_id})
        return self.client.post("/api/v1/ingest/token/rotate", content=body, headers=headers(token))

    def config(self, token: str | None) -> Any:
        return self.client.get("/api/v1/ingest/config", headers=headers(token))

    def send(self, token: str, data: dict[str, Any], *, gzipped: bool = False) -> Any:
        body = dump(data)
        return self.client.post(
            "/api/v1/ingest/batches", content=gz(body) if gzipped else body, headers=headers(token, gzipped=gzipped)
        )

    def batch(self, host_id: str, sessions: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        version = kwargs.pop("scrubber_version", None) or self.scrubber_version
        return batch(host_id, sessions, scrubber_version=version, **kwargs)
