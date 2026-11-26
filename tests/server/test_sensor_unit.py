"""The sensor package listing without a database: the SHA256SUMS parser, file-name rules and the setting's check."""

import hashlib
import os
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from rogue_server.api.app import create_app
from rogue_server.api.sensor import packages
from rogue_server.settings import Settings

from .test_auth_unit import settings

SHA_A = hashlib.sha256(b"a").hexdigest()
SHA_B = hashlib.sha256(b"b").hexdigest()
SHA_C = hashlib.sha256(b"c").hexdigest()


def write(directory: Path, name: str, data: bytes = b"x") -> None:
    (directory / name).write_bytes(data)


def sums(directory: Path, *lines: str) -> None:
    write(directory, "SHA256SUMS", ("\n".join(lines) + "\n").encode())


def test_an_unconfigured_or_missing_directory_lists_nothing(tmp_path: Path) -> None:
    assert packages.list_packages("") == []
    assert packages.list_packages(str(tmp_path / "missing")) == []
    assert packages.list_packages(str(tmp_path)) == []  # no SHA256SUMS


def test_a_package_needs_a_checksum_line_and_the_file(tmp_path: Path) -> None:
    write(tmp_path, "rogue-sensor-0.1.0-linux-arm64.tar.gz", b"12345")
    write(tmp_path, "rogue-sensor-0.1.0-linux-amd64.tar.gz")  # no checksum line: not listed
    sums(
        tmp_path,
        f"{SHA_A}  rogue-sensor-0.1.0-linux-arm64.tar.gz",
        f"{SHA_B}  rogue-sensor-0.2.0-linux-arm64.tar.gz",  # no file: not listed
    )
    [only] = packages.list_packages(str(tmp_path))
    assert (only.file, only.version, only.arch, only.size, only.sha256) == (
        "rogue-sensor-0.1.0-linux-arm64.tar.gz",
        "0.1.0",
        "arm64",
        5,
        SHA_A,
    )


def test_binary_mode_lines_and_newest_first(tmp_path: Path) -> None:
    for name in ("rogue-sensor-0.2.0-linux-arm64.tar.gz", "rogue-sensor-0.10.0-linux-arm64.tar.gz"):
        write(tmp_path, name)
    write(tmp_path, "rogue-sensor-0.2.0-linux-amd64.tar.gz")
    sums(
        tmp_path,
        f"{SHA_A} *rogue-sensor-0.2.0-linux-arm64.tar.gz",
        f"{SHA_B}  rogue-sensor-0.10.0-linux-arm64.tar.gz",
        f"{SHA_C}  rogue-sensor-0.2.0-linux-amd64.tar.gz",
    )
    listed = [(p.version, p.arch) for p in packages.list_packages(str(tmp_path))]
    assert listed[0] == ("0.10.0", "arm64")
    assert sorted(listed[1:]) == [("0.2.0", "amd64"), ("0.2.0", "arm64")]


def built(directory: Path, name: str, mtime: int) -> None:
    write(directory, name)
    os.utime(directory / name, (mtime, mtime))


def test_builds_of_one_version_are_ordered_by_build_time_not_by_the_commit_digits(tmp_path: Path) -> None:
    # The newest build has the smallest digits in its commit hash, and a `.dirty` one sits between.
    built(tmp_path, "rogue-sensor-0.1.0+gcf8505d-linux-arm64.tar.gz", 1_000)
    built(tmp_path, "rogue-sensor-0.1.0+g1a69f46-linux-arm64.tar.gz", 3_000)
    built(tmp_path, "rogue-sensor-0.1.0+gafeb657.dirty-linux-arm64.tar.gz", 2_000)
    sums(tmp_path, *(f"{SHA_A}  {p.name}" for p in tmp_path.iterdir() if p.name != "SHA256SUMS"))
    listed = packages.list_packages(str(tmp_path))
    assert [p.version for p in listed] == ["0.1.0+g1a69f46", "0.1.0+gafeb657.dirty", "0.1.0+gcf8505d"]
    assert [p.built_at.timestamp() for p in listed] == [3_000, 2_000, 1_000]


def test_a_higher_version_beats_a_newer_build_of_a_lower_one(tmp_path: Path) -> None:
    built(tmp_path, "rogue-sensor-0.2.0-linux-arm64.tar.gz", 1_000)
    built(tmp_path, "rogue-sensor-0.1.0+g1a69f46-linux-arm64.tar.gz", 9_000)
    sums(tmp_path, *(f"{SHA_A}  {p.name}" for p in tmp_path.iterdir() if p.name != "SHA256SUMS"))
    assert [p.version for p in packages.list_packages(str(tmp_path))] == ["0.2.0", "0.1.0+g1a69f46"]


@pytest.mark.parametrize(
    "name",
    [
        "../rogue-sensor-0.1.0-linux-arm64.tar.gz",
        "sub/rogue-sensor-0.1.0-linux-arm64.tar.gz",
        "..%2frogue-sensor-0.1.0-linux-arm64.tar.gz",
        "rogue-sensor-0.1.0-linux-riscv.tar.gz",
        "rogue-sensor--linux-arm64.tar.gz",
        "rogue-sensor-0.1.0-linux-arm64.tar.gz.sig",
        "rogue-sensor-0.1.0-linux-arm64.tgz",
        "evil-0.1.0-linux-arm64.tar.gz",
        "rogue-sensor-<b>-linux-arm64.tar.gz",
        "rogue-sensor-0.1.0 x-linux-arm64.tar.gz",
        "ROGUE-SENSOR-0.1.0-linux-arm64.tar.gz",
    ],
)
def test_names_outside_the_strict_shape_are_never_listed(tmp_path: Path, name: str) -> None:
    sums(tmp_path, f"{SHA_A}  {name}")
    assert packages.list_packages(str(tmp_path)) == []


def test_a_traversal_name_in_the_sums_file_does_not_read_outside(tmp_path: Path) -> None:
    inner = tmp_path / "dist"
    inner.mkdir()
    write(tmp_path, "rogue-sensor-0.1.0-linux-arm64.tar.gz")  # one level up
    sums(inner, f"{SHA_A}  ../rogue-sensor-0.1.0-linux-arm64.tar.gz")
    assert packages.list_packages(str(inner)) == []


def test_symlinks_and_directories_are_not_packages(tmp_path: Path) -> None:
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"secret")
    dist = tmp_path / "dist"
    dist.mkdir()
    os.symlink(outside, dist / "rogue-sensor-0.1.0-linux-arm64.tar.gz")
    (dist / "rogue-sensor-0.1.0-linux-amd64.tar.gz").mkdir()
    sums(dist, f"{SHA_A}  rogue-sensor-0.1.0-linux-arm64.tar.gz", f"{SHA_B}  rogue-sensor-0.1.0-linux-amd64.tar.gz")
    assert packages.list_packages(str(dist)) == []


def test_a_symlinked_or_oversized_sums_file_is_ignored(tmp_path: Path) -> None:
    write(tmp_path, "rogue-sensor-0.1.0-linux-arm64.tar.gz")
    real = tmp_path / "real-sums"
    real.write_text(f"{SHA_A}  rogue-sensor-0.1.0-linux-arm64.tar.gz\n")
    os.symlink(real, tmp_path / "SHA256SUMS")
    assert packages.list_packages(str(tmp_path)) == []
    (tmp_path / "SHA256SUMS").unlink()
    write(
        tmp_path,
        "SHA256SUMS",
        f"{SHA_A}  rogue-sensor-0.1.0-linux-arm64.tar.gz\n".encode() + b"#" * packages.MAX_CHECKSUMS_BYTES,
    )
    assert packages.list_packages(str(tmp_path)) == []


def test_bad_lines_are_skipped_and_the_first_line_per_file_wins(tmp_path: Path) -> None:
    write(tmp_path, "rogue-sensor-0.1.0-linux-arm64.tar.gz")
    sums(
        tmp_path,
        "# comment",
        f"{SHA_A.upper()}  rogue-sensor-0.1.0-linux-arm64.tar.gz",  # sha256sum writes lower case
        f"{SHA_A[:-1]}  rogue-sensor-0.1.0-linux-arm64.tar.gz",
        f"{SHA_B}  rogue-sensor-0.1.0-linux-arm64.tar.gz",
        f"{SHA_C}  rogue-sensor-0.1.0-linux-arm64.tar.gz",
    )
    [only] = packages.list_packages(str(tmp_path))
    assert only.sha256 == SHA_B


def test_the_route_needs_a_session() -> None:
    with TestClient(create_app(settings(), create_engine("sqlite://"))) as client:
        assert client.get("/api/v1/sensor/package").status_code == 401


@pytest.mark.parametrize(
    ("url", "bad"),
    [
        ("", False),
        ("http://proxy:8080", False),
        ("https://rogue.example", False),
        ("http://proxy:8080/", False),
        ("http://proxy:8080/path", True),
        ("http://user:pw@proxy:8080", True),
        ("proxy:8080", True),
        ("ftp://proxy", True),
        ("http://proxy:8080?x=1", True),
        ("http://proxy:8080 --evil", True),
    ],
)
def test_the_server_url_must_be_a_bare_origin(url: str, bad: bool) -> None:
    problems = Settings(rogue_env="development", rogue_public_url="http://localhost:8080", rogue_sensor_server_url=url)
    assert ("ROGUE_SENSOR_SERVER_URL" in problems.check("worker")) is bad


PACKAGE_FILE = "rogue-sensor-0.1.0-linux-arm64.tar.gz"


@pytest.fixture
def downloads_client() -> Iterator[Callable[[Path | str], TestClient]]:
    """Clients with the lifespan running (it sets the app's settings), closed after the test."""
    with ExitStack() as stack:

        def make(directory: Path | str) -> TestClient:
            app = create_app(settings(rogue_sensor_dist_dir=str(directory)), create_engine("sqlite://"))
            return stack.enter_context(TestClient(app))

        yield make


def test_the_package_and_the_checksums_are_served_without_a_session(
    tmp_path: Path, downloads_client: Callable[[Path | str], TestClient]
) -> None:
    write(tmp_path, PACKAGE_FILE, b"\x1f\x8bpackage")
    sums(tmp_path, f"{SHA_A}  {PACKAGE_FILE}")
    client = downloads_client(tmp_path)
    reply = client.get(f"/downloads/sensor/{PACKAGE_FILE}")
    assert (reply.status_code, reply.content) == (200, b"\x1f\x8bpackage")
    assert reply.headers["content-type"] == "application/gzip"
    assert reply.headers["content-disposition"] == "attachment" and reply.headers["content-length"] == "9"
    assert reply.headers["x-content-type-options"] == "nosniff"
    reply = client.get("/downloads/sensor/SHA256SUMS")
    assert reply.status_code == 200 and reply.text == f"{SHA_A}  {PACKAGE_FILE}\n"
    assert reply.headers["content-type"] == "text/plain; charset=utf-8"
    head = client.head(f"/downloads/sensor/{PACKAGE_FILE}")
    assert (head.status_code, head.content, head.headers["content-length"]) == (200, b"", "9")
    assert client.post(f"/downloads/sensor/{PACKAGE_FILE}").status_code == 405


def test_a_symlink_in_the_dist_directory_is_never_served(
    tmp_path: Path, downloads_client: Callable[[Path | str], TestClient]
) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("outside-of-dist")
    dist = tmp_path / "dist"
    dist.mkdir()
    os.symlink(secret, dist / PACKAGE_FILE)
    os.symlink(secret, dist / "SHA256SUMS")
    client = downloads_client(dist)
    for name in (PACKAGE_FILE, "SHA256SUMS"):
        reply = client.get(f"/downloads/sensor/{name}")
        assert reply.status_code == 404 and b"outside-of-dist" not in reply.content, name


def test_a_directory_named_like_a_package_is_not_served(
    tmp_path: Path, downloads_client: Callable[[Path | str], TestClient]
) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / PACKAGE_FILE).mkdir()
    assert downloads_client(dist).get(f"/downloads/sensor/{PACKAGE_FILE}").status_code == 404


@pytest.mark.parametrize(
    "name", ["notes.txt", f"{PACKAGE_FILE}.sig", "rogue-sensor-0.1.0-linux-riscv.tar.gz", ".env", "sha256sums"]
)
def test_only_the_two_artifact_shapes_are_served(
    tmp_path: Path, downloads_client: Callable[[Path | str], TestClient], name: str
) -> None:
    write(tmp_path, name, b"private")
    assert downloads_client(tmp_path).get(f"/downloads/sensor/{name}").status_code == 404


def test_nothing_is_served_when_unconfigured_or_missing(
    tmp_path: Path, downloads_client: Callable[[Path | str], TestClient]
) -> None:
    assert downloads_client(tmp_path / "missing").get(f"/downloads/sensor/{PACKAGE_FILE}").status_code == 404
    assert downloads_client("").get("/downloads/sensor/SHA256SUMS").status_code == 404
    assert downloads_client(tmp_path).get("/downloads/sensor/").status_code == 404
