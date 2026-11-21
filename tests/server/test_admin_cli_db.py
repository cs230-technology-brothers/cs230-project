"""`python -m rogue_server.admin create-host`: stdout is the token alone, and the token enrolls."""

import os
import re
import subprocess
import sys

import pytest

from rogue_server.admin import main
from rogue_server.migrate.roles import API

from .auth_util import AuthApp
from .cluster import Cluster

TOKEN = re.compile(r"rge_[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")


@pytest.fixture
def cli_env(migrated: Cluster, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    env = {
        "ROGUE_ENV": "development",
        "ROGUE_PUBLIC_URL": "http://localhost:8080",
        "DATABASE_URL": migrated.role_url(API).render_as_string(hide_password=False),
        "ROGUE_SECRET_KEY": "k" * 40,
        "ROGUE_NAME_HMAC_KEY": "n" * 40,
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return env


def test_the_cli_prints_only_the_token_and_it_enrolls(
    authapp: AuthApp, cli_env: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["create-host", "--name", "cli host 1"]) == 0
    out, err = capsys.readouterr()
    token = out.strip()
    assert out == token + "\n" and TOKEN.fullmatch(token)
    assert token not in err and "shown once" in err
    response = authapp.app.enroll(token)
    assert response.status_code == 200
    assert authapp.app.config(response.json()["host_token"]).status_code == 200
    (host,) = authapp.q("SELECT id, name, kind, status FROM hosts WHERE name = 'cli host 1'")
    assert (host.kind, host.status) == ("sensor", "active")
    row = authapp.audit("host.created", target_id=str(host.id))[0]
    assert (row.actor_type, row.actor_id) == ("system", "cli")
    stored = authapp.q("SELECT secret_sha256 FROM enrollment_tokens WHERE host_id = :h", h=host.id)
    assert token.encode() not in b"".join(bytes(r.secret_sha256) for r in stored)


def test_the_module_entry_point_prints_only_the_token(authapp: AuthApp, cli_env: dict[str, str]) -> None:
    done = subprocess.run(
        [sys.executable, "-m", "rogue_server.admin", "create-host", "--name", "cli-host-2"],
        env={**os.environ, **cli_env},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert TOKEN.fullmatch(done.stdout.strip()) and done.stdout.count("\n") == 1
    assert done.stdout.strip() not in done.stderr
    assert authapp.app.enroll(done.stdout.strip()).status_code == 200


def test_a_duplicate_or_invalid_name_fails_with_nothing_on_stdout(
    authapp: AuthApp, cli_env: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["create-host", "--name", "cli-dup"]) == 0
    capsys.readouterr()
    assert main(["create-host", "--name", "cli-dup"]) == 1
    assert capsys.readouterr().out == ""
    assert main(["create-host", "--name", "bad/name"]) == 2
    assert capsys.readouterr().out == ""


def test_unlock_user_clears_every_lockout_counter_and_is_audited(
    authapp: AuthApp, cli_env: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    email, _ = authapp.user("admin")
    owner = authapp.new_client("198.51.100.7")
    assert authapp.login(email, client=owner).status_code == 200
    for _ in range(5):
        authapp.login(email, "wrong password 12", client=authapp.new_client("203.0.113.9"))
    assert authapp.login(email, client=authapp.new_client("203.0.113.9")).status_code == 401  # locked
    for _ in range(4):
        authapp.login(email, "wrong password 12", client=owner)  # 4 failures on the trusted device's bucket
    assert main(["unlock-user", "--email", email.upper()]) == 0
    out, err = capsys.readouterr()
    assert out == "" and "cleared 3 lockout counters" in err  # per IP, account-wide and per device
    assert authapp.q("SELECT 1 FROM rate_limits WHERE (key LIKE 'lock%') AND hits > 0") == []
    assert authapp.login(email, client=authapp.new_client("203.0.113.9")).status_code == 200
    (row,) = authapp.audit("user.unlocked")
    assert (row.actor_type, row.actor_id) == ("system", "cli")
    assert row.detail == {"counters_cleared": 3}
    assert main(["unlock-user", "--email", "nobody@lab.test"]) == 1
