"""Sensor package schemas: what the Add host dialog needs to print the install steps."""

from typing import Literal

from pydantic import BaseModel


class SensorPackage(BaseModel):
    file: str
    version: str
    arch: Literal["arm64", "amd64"]
    size: int
    sha256: str


class SensorPackages(BaseModel):
    """`server_url` is where hosts reach the server (ROGUE_SENSOR_SERVER_URL); null means the UI uses its own origin.
    Packages are served unauthenticated at /downloads/sensor/<file>, next to /downloads/sensor/SHA256SUMS."""

    server_url: str | None
    checksums_file: str
    packages: list[SensorPackage]
