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
PUBLIC_URL = "http://localhost:8080"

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


def fetch(
    port: int, host: str, path: str, method: str = "GET", headers: dict[str, str] | None = None
) -> tuple[int, str | None]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest(method, path, skip_host=True)
        conn.putheader("Host", host)
        for name, value in (headers or {}).items():
            conn.putheader(name, value)
        conn.endheaders()
        response = conn.getresponse()
        return response.status, response.getheader("Location")
    finally:
        conn.close()


def status(port: int, host: str, path: str) -> int:
    return fetch(port, host, path)[0]


@pytest.fixture(scope="module")
def proxy_port() -> Iterator[int]:
    if shutil.which("docker") is None or subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        pytest.skip("no docker daemon (the proxy image is built and run for this test)")
    docker("build", "-q", "-t", IMAGE, "-f", str(DEPLOY / "proxy/Dockerfile"), str(DEPLOY.parent))
    name = f"rogue-host-guard-{uuid.uuid4().hex[:8]}"
    docker(
        *("run", "-d", "--rm", "--name", name, "--read-only", "--cap-drop", "ALL"),
        *("--tmpfs", "/data:uid=65532,gid=65532,mode=0700", "--tmpfs", "/config:uid=65532,gid=65532,mode=0700"),
        *("-e", f"ROGUE_HOSTNAME={HOSTNAME}", "-e", "ROGUE_HTTP_PORT=8080", "-e", f"ROGUE_PUBLIC_URL={PUBLIC_URL}"),
        *("-p", "127.0.0.1::8080", IMAGE),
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


NAVIGATE = {"Sec-Fetch-Mode": "navigate"}


@pytest.mark.parametrize("host", ["127.0.0.1:8080", "127.0.0.1", f"{HOSTNAME}:8080", HOSTNAME, "localhost"])
def test_a_page_navigation_on_another_allowed_host_goes_to_the_public_url(proxy_port: int, host: str) -> None:
    assert fetch(proxy_port, host, "/login?next=%2Fhosts", headers=NAVIGATE) == (
        308,
        f"{PUBLIC_URL}/login?next=%2Fhosts",
    )


def test_a_page_navigation_on_the_public_host_is_served(proxy_port: int) -> None:
    assert fetch(proxy_port, "localhost:8080", "/login", headers=NAVIGATE) == (200, None)


@pytest.mark.parametrize("path", ["/", "/healthz", "/api/v1/auth/login", "/api/v1/ingest/events"])
@pytest.mark.parametrize("headers", [{}, {"Sec-Fetch-Mode": "cors"}, {"Sec-Fetch-Mode": "same-origin"}])
def test_other_requests_on_another_allowed_host_are_never_redirected(
    proxy_port: int, path: str, headers: dict[str, str]
) -> None:
    for host in ("127.0.0.1:8080", "proxy:8080"):
        assert fetch(proxy_port, host, path, headers=headers)[0] != 308


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE"])
def test_other_methods_are_not_redirected(proxy_port: int, method: str) -> None:
    assert fetch(proxy_port, "127.0.0.1:8080", "/login", method, NAVIGATE)[0] != 308


def test_the_host_guard_still_comes_first(proxy_port: int) -> None:
    assert fetch(proxy_port, "evil.example", "/login", headers=NAVIGATE) == (421, None)
