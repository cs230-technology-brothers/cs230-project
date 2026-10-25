"""The Caddy Host allow-list, run against the built proxy image. Skipped without a docker daemon (like the DB tests)."""

import http.client
import shutil
import subprocess
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[2] / "deploy"
IMAGE = "rogue-web:host-guard-test"
HOSTNAME = "rogue.test"

ALLOWED = [
    "localhost:8080",
    "localhost",
    "127.0.0.1:8080",
    "127.0.0.1",
    f"{HOSTNAME}:8080",
    HOSTNAME,
    "proxy:8080",
]
REJECTED = [
    "evil.example",
    "evil.example:8080",
    "localhost:18080",
    f"{HOSTNAME}:18080",
    "127.0.0.1:18080",
    "[::1]:8080",
    "LOCALHOST:8080",
    "localhost.:8080",
    "localhost.evil.example",
    "proxy",
    "proxy:80",
]


def docker(*args: str, check: bool = True) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True, check=check, timeout=300)
    return done.stdout.strip()


def status(port: int, host: str, path: str) -> int:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest("GET", path, skip_host=True)
        conn.putheader("Host", host)
        conn.endheaders()
        return conn.getresponse().status
    finally:
        conn.close()


@pytest.fixture(scope="module")
def proxy_port() -> Iterator[int]:
    if shutil.which("docker") is None or subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        pytest.skip("no docker daemon (the proxy image is built and run for this test)")
    docker("build", "-q", "-t", IMAGE, "-f", str(DEPLOY / "proxy/Dockerfile"), str(DEPLOY.parent))
    name = f"rogue-host-guard-{uuid.uuid4().hex[:8]}"
    docker(
        *("run", "-d", "--rm", "--name", name, "--read-only", "--cap-drop", "ALL"),
        *("--tmpfs", "/data:uid=65532,gid=65532,mode=0700", "--tmpfs", "/config:uid=65532,gid=65532,mode=0700"),
        *("-e", f"ROGUE_HOSTNAME={HOSTNAME}", "-e", "ROGUE_HTTP_PORT=8080", "-p", "127.0.0.1::8080", IMAGE),
    )
    try:
        port = int(docker("port", name, "8080/tcp").splitlines()[0].rsplit(":", 1)[1])
        for _ in range(50):
            try:
                if status(port, "localhost:8080", "/") == 200:
                    break
            except OSError:
                pass
            time.sleep(0.2)
        else:
            pytest.fail("the proxy did not come up")
        yield port
    finally:
        docker("rm", "-f", name, check=False)


@pytest.mark.parametrize("host", ALLOWED)
def test_an_expected_host_is_served(proxy_port: int, host: str) -> None:
    assert status(proxy_port, host, "/") == 200


@pytest.mark.parametrize("host", REJECTED)
@pytest.mark.parametrize("path", ["/", "/healthz", "/api/v1/ingest/events"])
def test_any_other_host_gets_421_before_any_route(proxy_port: int, host: str, path: str) -> None:
    assert status(proxy_port, host, path) == 421
