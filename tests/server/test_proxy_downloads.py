"""The /downloads/sensor/ route of the Caddyfile, run against the built proxy image with a temp directory mounted as
/srv/dist. Skipped without a docker daemon (like test_proxy_host)."""

import http.client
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
PACKAGE = "rogue-sensor-0.1.0-linux-arm64.tar.gz"
SUMS = "0" * 64 + f"  {PACKAGE}\n"
SECURITY = {
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "cross-origin-resource-policy": "same-origin",
    "content-security-policy": "default-src 'none'; frame-ancestors 'none'",
}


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


@pytest.fixture(scope="module")
def dist(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("dist")
    root.chmod(0o755)
    (root / "sensor").mkdir()
    (root / "sensor").chmod(0o755)
    return root


@pytest.fixture(scope="module")
def proxy_port(dist: Path) -> Iterator[int]:
    if shutil.which("docker") is None or subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        pytest.skip("no docker daemon (the proxy image is built and run for this test)")
    docker("build", "-q", "-t", IMAGE, "-f", str(DEPLOY / "proxy/Dockerfile"), str(DEPLOY.parent))
    name = f"rogue-downloads-{uuid.uuid4().hex[:8]}"
    docker(
        *("run", "-d", "--rm", "--name", name, "--read-only", "--cap-drop", "ALL"),
        *("--tmpfs", "/data:uid=65532,gid=65532,mode=0700", "--tmpfs", "/config:uid=65532,gid=65532,mode=0700"),
        *("-v", f"{dist}:/srv/dist:ro"),
        *("-e", "ROGUE_HOSTNAME=rogue.test", "-e", "ROGUE_HTTP_PORT=8080", "-p", "127.0.0.1::8080", IMAGE),
    )
    try:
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
        docker("rm", "-f", name, check=False)


def put(dist: Path, name: str, data: bytes) -> None:
    path = dist / "sensor" / name
    path.write_bytes(data)
    path.chmod(0o644)


def test_nothing_is_served_while_no_package_exists(proxy_port: int) -> None:
    for path in ("/downloads/sensor/SHA256SUMS", f"/downloads/sensor/{PACKAGE}"):
        status, _, body = request(proxy_port, path)
        assert status == 404 and b"<html" not in body.lower()


def test_the_package_and_the_checksums_are_served_with_their_types(proxy_port: int, dist: Path) -> None:
    put(dist, PACKAGE, b"\x1f\x8bpackage")
    put(dist, "SHA256SUMS", SUMS.encode())
    status, headers, body = request(proxy_port, "/downloads/sensor/SHA256SUMS")
    assert (status, body) == (200, SUMS.encode())
    assert headers["content-type"] == "text/plain; charset=utf-8"
    status, headers, body = request(proxy_port, f"/downloads/sensor/{PACKAGE}")
    assert (status, body) == (200, b"\x1f\x8bpackage")
    assert headers["content-type"] == "application/gzip"
    assert headers["content-disposition"] == "attachment" and headers["cache-control"] == "no-cache"
    for name, value in SECURITY.items():
        assert headers[name] == value, name
    assert "server" not in headers
    assert request(proxy_port, f"/downloads/sensor/{PACKAGE}", "HEAD")[0] == 200
    assert request(proxy_port, f"/downloads/sensor/{PACKAGE}", "POST")[0] == 404


@pytest.mark.parametrize(
    "path", ["/downloads", "/downloads/", "/downloads/sensor", "/downloads/sensor/", "/downloads/x"]
)
def test_nothing_lists_a_directory(proxy_port: int, dist: Path, path: str) -> None:
    put(dist, PACKAGE, b"data")
    status, headers, body = request(proxy_port, path)
    assert status == 404
    assert PACKAGE.encode() not in body and "text/html" not in headers.get("content-type", "")


def test_only_the_two_artifact_shapes_are_served(proxy_port: int, dist: Path) -> None:
    for name in (
        "notes.txt",
        "rogue-sensor-0.1.0-linux-arm64.tar.gz.sig",
        "rogue-sensor-0.1.0-linux-riscv.tar.gz",
        ".env",
    ):
        put(dist, name, b"private")
        assert request(proxy_port, f"/downloads/sensor/{name}")[0] == 404, name
    for path in ("/downloads/sensor/sha256sums", "/downloads/sensor/SHA256SUMS/", f"/downloads/sensor/{PACKAGE}/"):
        assert request(proxy_port, path)[0] == 404, path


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
def test_traversal_does_not_reach_anything(proxy_port: int, dist: Path, path: str) -> None:
    (dist / "secret.txt").write_text("outside-of-sensor")
    reply = raw_get(proxy_port, path)
    assert b"root:" not in reply and b"outside-of-sensor" not in reply
    # A path that is normalised out of /downloads may land on the SPA (index.html, 200); none reaches a file.
    assert reply.startswith((b"HTTP/1.1 404", b"HTTP/1.1 400", b"HTTP/1.1 308", b"HTTP/1.1 301", b"HTTP/1.1 200"))


def test_another_host_is_still_refused(proxy_port: int) -> None:
    assert request(proxy_port, f"/downloads/sensor/{PACKAGE}", host="evil.example")[0] == 421
    assert request(proxy_port, f"/downloads/sensor/{PACKAGE}", host="proxy:8080")[0] == 200
