"""Helpers for the analyst auth tests: users, logins and CSRF-protected requests against the https test app."""

import secrets
from typing import Any

from fastapi.testclient import TestClient

from rogue_server.api.auth import passwords, session

from .ingest_util import Ingest

ORIGIN = "http://localhost:8080"  # ROGUE_PUBLIC_URL of the test settings
PASSWORD = "correct horse battery staple 9"
NEW_PASSWORD = "a brand new passphrase 77"
PASSWORD_HASH = passwords.hash_password(PASSWORD)
JSON = {"Content-Type": "application/json"}


class AuthApp:
    """An `Ingest` fixture plus helpers. Each `client()` has its own cookie jar."""

    def __init__(self, app: Ingest) -> None:
        self.app = app
        self.client = app.client

    def q(self, sql: str, **params: Any) -> list[Any]:
        return self.app.q(sql, **params)

    def user(self, role: str = "analyst", *, must_change: bool = False, password: str = PASSWORD) -> tuple[str, str]:
        email = f"{role}-{secrets.token_hex(5)}@lab.test"
        digest = PASSWORD_HASH if password == PASSWORD else passwords.hash_password(password)
        self.q(
            "INSERT INTO users (email, password_hash, role, must_change_password) VALUES (:e, :h, :r, :m)",
            e=email,
            h=digest,
            r=role,
            m=must_change,
        )
        return email, password

    def new_client(self, ip: str | None = None) -> TestClient:
        """A client with its own cookie jar; `ip` sets the address the server sees."""
        client = ("testclient", 50000) if ip is None else (ip, 50000)
        return TestClient(self.app.client.app, base_url="https://testserver", client=client)

    def login(
        self,
        email: str,
        password: str = PASSWORD,
        *,
        client: TestClient | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        sent = {**JSON, "Origin": ORIGIN, **(headers or {})}
        return (client or self.client).post(
            "/api/v1/auth/login", json={"email": email, "password": password}, headers=sent
        )

    def signed_in(self, role: str = "analyst", *, must_change: bool = False) -> tuple[TestClient, str, str]:
        """(client with a live session, its CSRF token, the email)."""
        email, _ = self.user(role, must_change=must_change)
        client = self.new_client()
        response = self.login(email, client=client)
        assert response.status_code == 200, response.text
        return client, response.json()["csrf_token"], email

    def send(
        self,
        client: TestClient,
        method: str,
        path: str,
        csrf: str | None,
        body: Any = None,
        *,
        headers: dict[str, str] | None = None,
    ) -> Any:
        sent = {**JSON, "Origin": ORIGIN, **(headers or {})}
        if csrf is not None:
            sent[session.CSRF_HEADER] = csrf
        return client.request(method, path, json=body, headers=sent)

    def audit(self, action: str, **where: str) -> list[Any]:
        clause = "".join(f" AND {k} = :{k}" for k in where)
        return self.q(f"SELECT * FROM audit_log WHERE action = :action{clause} ORDER BY id", action=action, **where)
