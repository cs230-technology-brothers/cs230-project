"""No token or command text in the proxy's logs. Skipped without a docker daemon (like test_proxy_host.py).

Covers the Caddy proxy only: the real image and Caddyfile, in front of a stand-in upstream named `api` that answers
every request with a canary in `Set-Cookie` and in a JSON body (like `/enroll`, `/rotate` and `/auth/login` do).
The api's own logs are covered in-process by `test_ingest_batches_db.py`
(`test_no_log_record_carries_a_token_or_command_text`);
the full stack needs Postgres and the migrate step, too heavy here.
"""

import gzip
import http.client
import json
import shutil
import subprocess
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from .test_proxy_host import docker

DEPLOY = Path(__file__).resolve().parents[2] / "deploy"
IMAGE = "rogue-web:canary-test"
UPSTREAM = "rogue-upstream-canary"
MAX_BODY_KB = 8
TOKEN_SECRET = "CANARYtokenSECRET0123456789abcdefghijklmnopq"
HOST_TOKEN = f"rgh_CANARYid0000.{TOKEN_SECRET}"
ENROLL_TOKEN = f"rge_CANARYid1111.{TOKEN_SECRET[::-1]}"
COMMAND = "canary-command-text --xyzzy curl http://canary.invalid/exfil"
COOKIE_SECRET = "CANARYcookieSESSION9876543210zyxwvutsrqponm"
RESPONSE_TOKEN_SECRET = "CANARYresponseTOKEN1357924680abcdefghijklmn"
RESPONSE_HOST_TOKEN = f"rgh_CANARYid2222.{RESPONSE_TOKEN_SECRET}"
LOGIN_PASSWORD = "canary-Login-Password-hunter2-xyzzy"
LOGIN_EMAIL = "canary.analyst@canary.invalid"
FAKE_UPSTREAM = f"""{{
    auto_https off
    admin off
}}
:8000 {{
    header Set-Cookie "__Host-rogue_session={COOKIE_SECRET}; Path=/; Secure; HttpOnly; SameSite=Strict"
    header Content-Type application/json
    respond `{{"host_token":"{RESPONSE_HOST_TOKEN}","csrf":"{COOKIE_SECRET}"}}` 202
}}
"""


def post(port: int, path: str, headers: dict[str, str], body: bytes) -> int:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("POST", path, body=body, headers={"Host": "localhost:8080", **headers})
        return conn.getresponse().status
    finally:
        conn.close()


def batch(text: str) -> bytes:
    event = {"seq": 0, "ts": "2026-10-25T12:00:00Z", "kind": "typed_line", "text": text}
    return json.dumps({"host_id": str(uuid.uuid4()), "sessions": [{"events": [event]}]}).encode()


@pytest.fixture(scope="module")
def stack() -> Iterator[tuple[int, str]]:
    """(published port, proxy container name); the proxy forwards `api:8000` to the stand-in upstream."""
    if shutil.which("docker") is None or subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        pytest.skip("no docker daemon (the proxy image is built and run for this test)")
    docker("build", "-q", "-t", IMAGE, "-f", str(DEPLOY / "proxy/Dockerfile"), str(DEPLOY.parent))
    suffix = uuid.uuid4().hex[:8]
    network, proxy = f"rogue-canary-{suffix}", f"rogue-canary-proxy-{suffix}"
    docker("network", "create", network)
    scratch = ["--tmpfs", "/data:uid=65532,gid=65532,mode=0700", "--tmpfs", "/config:uid=65532,gid=65532,mode=0700"]
    try:
        docker(
            *("run", "-d", "--rm", "--name", f"{UPSTREAM}-{suffix}", "--network", network, "--network-alias", "api"),
            *("--read-only", "--cap-drop", "ALL", *scratch, "--tmpfs", "/tmp:uid=65532,gid=65532,mode=0700"),
            *("-e", f"UPSTREAM_CADDYFILE={FAKE_UPSTREAM}"),
            *(
                IMAGE,
                "sh",
                "-c",
                'printf "%s" "$UPSTREAM_CADDYFILE" > /tmp/Caddyfile && exec caddy run --config /tmp/Caddyfile',
            ),
        )
        docker(
            *("run", "-d", "--rm", "--name", proxy, "--network", network, "--read-only", "--cap-drop", "ALL", *scratch),
            *(
                "-e",
                "ROGUE_HOSTNAME=rogue.test",
                "-e",
                "ROGUE_HTTP_PORT=8080",
                "-e",
                f"ROGUE_INGEST_MAX_BODY_KB={MAX_BODY_KB}",
            ),
            *("-p", "127.0.0.1::8080", IMAGE),
        )
        port = int(docker("port", proxy, "8080/tcp").splitlines()[0].rsplit(":", 1)[1])
        for _ in range(50):
            try:
                if post(port, "/api/v1/ingest/batches", {}, b"{}") == 202:
                    break
            except OSError:
                pass
            time.sleep(0.2)
        else:
            pytest.fail("the proxy and its upstream did not come up")
        yield port, proxy
    finally:
        docker("rm", "-f", proxy, f"{UPSTREAM}-{suffix}", check=False)
        docker("network", "rm", network, check=False)


def logs(container: str) -> str:
    done = subprocess.run(["docker", "logs", container], capture_output=True, text=True, timeout=60)
    return done.stdout + done.stderr


def test_the_proxy_logs_requests_but_neither_tokens_nor_command_text(stack: tuple[int, str]) -> None:
    port, proxy = stack
    auth = {"Authorization": f"Bearer {HOST_TOKEN}", "Content-Type": "application/json"}
    plain = batch(COMMAND)
    login = json.dumps({"email": LOGIN_EMAIL, "password": LOGIN_PASSWORD, "current_password": LOGIN_PASSWORD}).encode()
    packed = gzip.compress(plain, mtime=0)
    statuses = [
        post(port, "/api/v1/ingest/batches", auth, plain),
        post(port, "/api/v1/ingest/batches", {**auth, "Content-Encoding": "gzip"}, packed),
        post(port, "/api/v1/ingest/enroll", {**auth, "Authorization": f"Bearer {ENROLL_TOKEN}"}, plain),
        post(port, "/api/v1/ingest/token/rotate", {**auth, "Cookie": f"s={HOST_TOKEN}"}, plain),
        post(port, "/api/v1/ingest/batches", auth, batch(COMMAND + " " + "x" * MAX_BODY_KB * 1024)),  # over the cap
        post(port, "/api/v1/ingest/batches", {**auth, "Host": "evil.example"}, plain),  # the Host guard
        post(port, "/api/v1/auth/login", {"Content-Type": "application/json"}, login),
        post(
            port,
            "/api/v1/auth/password",
            {"Content-Type": "application/json", "Cookie": f"__Host-rogue_session={COOKIE_SECRET}"},
            login,
        ),
    ]
    assert statuses == [202, 202, 202, 202, 413, 421, 202, 202]
    output = logs(proxy)
    # The access log is on, so absence means something.
    assert output.count('"uri":"/api/v1/ingest/') >= 6
    assert output.count('"uri":"/api/v1/auth/') >= 2
    for secret in (
        TOKEN_SECRET,
        TOKEN_SECRET[::-1],
        HOST_TOKEN,
        ENROLL_TOKEN,
        COOKIE_SECRET,  # a response Set-Cookie and a body echo
        RESPONSE_TOKEN_SECRET,  # a token in a response body
        RESPONSE_HOST_TOKEN,
        LOGIN_PASSWORD,  # a password in a login request body
        LOGIN_EMAIL,
        "rgh_",
        "rge_",
        "Bearer",
        "Authorization",
    ):
        assert secret not in output, secret
    for text in ("canary-command-text", "xyzzy", "canary.invalid", "exfil", "typed_line"):
        assert text not in output, text
