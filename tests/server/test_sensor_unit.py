"""The sensor package listing without a database: the SHA256SUMS parser, file-name rules and the setting's check."""

import hashlib
import os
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
    assert listed == [("0.10.0", "arm64"), ("0.2.0", "amd64"), ("0.2.0", "arm64")]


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
