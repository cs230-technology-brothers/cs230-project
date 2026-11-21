"""The /downloads/sensor/ route of the Caddyfile, run against the built proxy image with a stub upstream standing in
for the api (the bytes, their types and the symlink refusal are the api's: test_sensor_unit). Checks what reaches the
upstream. Skipped without a docker daemon (like test_proxy_host)."""

import http.client
import posixpath
import re
import shutil
import socket
import subprocess
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[2] / "deploy"
IMAGE = "rogue-web:downloads-test"
STUB_IMAGE = "caddy:2.11.7-alpine"
PACKAGE = "rogue-sensor-0.1.0-linux-arm64.tar.gz"
ALLOWED = re.compile(rf"/downloads/sensor/(?:SHA256SUMS|{re.escape(PACKAGE)})")
SECURITY = {
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "cross-origin-resource-policy": "same-origin",
}
STUB = ':8000 {\n\trespond "upstream {http.request.method} {http.request.uri.path}"\n}\n'


def docker(*args: str, check: bool = True) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True, check=check, timeout=300)
    return done.stdout.strip()


def request(
    port: int, path: str, method: str = "GET", host: str = "localhost:8080"
) -> tuple[int, dict[str, str], bytes]:
    """The path is sent as is (http.client does not normalise it), so `..` and `%2f` reach Caddy."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest(method, path, skip_host=True)
        conn.putheader("Host", host)
        conn.endheaders()
        response = conn.getresponse()
        return response.status, {k.lower(): v for k, v in response.getheaders()}, response.read()
    finally:
        conn.close()


def raw_get(port: int, target: str) -> bytes:
    """The first bytes of the response to a hand-written request line."""
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(f"GET {target} HTTP/1.1\r\nHost: localhost:8080\r\nConnection: close\r\n\r\n".encode())
        data = b""
        while chunk := sock.recv(65536):
            data += chunk
        return data


def reached(body: bytes) -> str | None:
    """The upstream path the stub saw, or None when the request did not get there."""
    match = re.fullmatch(rb"upstream \w+ (\S+)", body)
    return match[1].decode() if match else None


@pytest.fixture(scope="module")
def proxy_port(tmp_path_factory: pytest.TempPathFactory) -> Iterator[int]:
    if shutil.which("docker") is None or subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        pytest.skip("no docker daemon (the proxy image is built and run for this test)")
    docker("build", "-q", "-t", IMAGE, "-f", str(DEPLOY / "proxy/Dockerfile"), str(DEPLOY.parent))
    suffix = uuid.uuid4().hex[:8]
    network, stub, name = (
        f"rogue-downloads-{suffix}",
        f"rogue-downloads-stub-{suffix}",
        f"rogue-downloads-{suffix}-proxy",
    )
    stub_conf = tmp_path_factory.mktemp("stub") / "Caddyfile"
    stub_conf.write_text(STUB)
    stub_conf.chmod(0o644)
    docker("network", "create", network)
    try:
        docker(
            *("run", "-d", "--rm", "--name", stub, "--network", network, "--network-alias", "api"),
            *("-v", f"{stub_conf}:/etc/caddy/Caddyfile:ro", STUB_IMAGE),
        )
        docker(
            *("run", "-d", "--rm", "--name", name, "--network", network, "--read-only", "--cap-drop", "ALL"),
            *("--tmpfs", "/data:uid=65532,gid=65532,mode=0700", "--tmpfs", "/config:uid=65532,gid=65532,mode=0700"),
            *("-e", "ROGUE_HOSTNAME=rogue.test", "-e", "ROGUE_HTTP_PORT=8080", "-p", "127.0.0.1::8080", IMAGE),
        )
        port = int(docker("port", name, "8080/tcp").splitlines()[0].rsplit(":", 1)[1])
        for _ in range(50):
            try:
                if request(port, "/")[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(0.2)
        else:
            pytest.fail("the proxy did not come up")
        yield port
    finally:
        docker("rm", "-f", name, stub, check=False)
        docker("network", "rm", network, check=False)


@pytest.mark.parametrize("path", ["/downloads/sensor/SHA256SUMS", f"/downloads/sensor/{PACKAGE}"])
def test_the_two_artifact_shapes_reach_the_api_for_get_and_head(proxy_port: int, path: str) -> None:
    status, headers, body = request(proxy_port, path)
    assert (status, reached(body)) == (200, path)
    for name, value in SECURITY.items():
        assert headers[name] == value, name
    assert "server" not in headers
    assert request(proxy_port, path, "HEAD")[0] == 200
    assert request(proxy_port, path, "POST")[0] == 404
    assert request(proxy_port, path, "DELETE")[0] == 404


@pytest.mark.parametrize(
    "path", ["/downloads", "/downloads/", "/downloads/sensor", "/downloads/sensor/", "/downloads/x"]
)
def test_nothing_lists_a_directory(proxy_port: int, path: str) -> None:
    status, headers, body = request(proxy_port, path)
    assert status == 404 and reached(body) is None and "text/html" not in headers.get("content-type", "")


@pytest.mark.parametrize(
    "name",
    [
        "notes.txt",
        "rogue-sensor-0.1.0-linux-arm64.tar.gz.sig",
        "rogue-sensor-0.1.0-linux-riscv.tar.gz",
        ".env",
        "sha256sums",
        "SHA256SUMS/",
        f"{PACKAGE}/",
    ],
)
def test_only_the_two_artifact_shapes_reach_the_api(proxy_port: int, name: str) -> None:
    status, _, body = request(proxy_port, f"/downloads/sensor/{name}")
    assert status == 404 and reached(body) is None, name


@pytest.mark.parametrize(
    "path",
    [
        "/downloads/sensor/../SHA256SUMS",
        "/downloads/sensor/../../etc/passwd",
        "/downloads/sensor/..%2fSHA256SUMS",
        "/downloads/sensor/%2e%2e/SHA256SUMS",
        "/downloads/sensor/%2E%2E%2F%2E%2E%2Fetc%2Fpasswd",
        "/downloads/sensor//SHA256SUMS",
        "/downloads/sensor/./SHA256SUMS",
        "/downloads/../etc/passwd",
        "/downloads/sensor/SHA256SUMS%00.txt",
        f"/downloads/sensor/sub%2f{PACKAGE}",
        f"/downloads/sensor/sub\\{PACKAGE}",
    ],
)
def test_traversal_reaches_no_other_path_of_the_api(proxy_port: int, path: str) -> None:
    reply = raw_get(proxy_port, path)
    assert b"root:" not in reply
    # A path that is normalised out of /downloads may land on the SPA (index.html, 200); the api sees only an artifact.
    assert reply.startswith((b"HTTP/1.1 404", b"HTTP/1.1 400", b"HTTP/1.1 308", b"HTTP/1.1 301", b"HTTP/1.1 200"))
    body = reply.partition(b"\r\n\r\n")[2]
    seen = reached(body)
    # Caddy matches on the cleaned path and forwards the original; the api's `{name}` takes no slash, so it answers 404.
    assert seen is None or ALLOWED.fullmatch(posixpath.normpath(seen)), seen


def test_another_host_is_still_refused(proxy_port: int) -> None:
    assert request(proxy_port, f"/downloads/sensor/{PACKAGE}", host="evil.example")[0] == 421
    assert request(proxy_port, f"/downloads/sensor/{PACKAGE}", host="proxy:8080")[0] == 200
