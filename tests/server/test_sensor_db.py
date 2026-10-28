"""GET /api/v1/sensor/package over the https test app: auth, the server URL and the listed packages."""

import os
from pathlib import Path

from .auth_util import AuthApp

PATH = "/api/v1/sensor/package"
SHA = "a" * 64


def test_the_route_needs_a_session_and_any_role_may_read_it(authapp_sensor: tuple[AuthApp, Path]) -> None:
    authapp, _ = authapp_sensor
    assert authapp.client.get(PATH).status_code == 401
    for role in ("analyst", "admin"):
        client, _, _ = authapp.signed_in(role)
        assert client.get(PATH).status_code == 200


def test_it_lists_the_packages_with_the_server_url(authapp_sensor: tuple[AuthApp, Path]) -> None:
    authapp, dist = authapp_sensor
    client, _, _ = authapp.signed_in("analyst")
    empty = client.get(PATH)
    assert empty.json() == {"server_url": "http://proxy:8080", "checksums_file": "SHA256SUMS", "packages": []}
    assert empty.headers["cache-control"] == "no-store"

    package = dist / "rogue-sensor-0.1.0-linux-arm64.tar.gz"
    package.write_bytes(b"0" * 7)
    os.utime(package, (1_700_000_000, 1_700_000_000))
    (dist / "SHA256SUMS").write_text(f"{SHA}  rogue-sensor-0.1.0-linux-arm64.tar.gz\n")
    assert client.get(PATH).json()["packages"] == [
        {
            "file": "rogue-sensor-0.1.0-linux-arm64.tar.gz",
            "version": "0.1.0",
            "arch": "arm64",
            "size": 7,
            "sha256": SHA,
            "built_at": "2023-11-14T22:13:20Z",
        }
    ]


def test_an_unset_server_url_is_null(authapp: AuthApp) -> None:
    client, _, _ = authapp.signed_in("analyst")
    assert client.get(PATH).json() == {"server_url": None, "checksums_file": "SHA256SUMS", "packages": []}
