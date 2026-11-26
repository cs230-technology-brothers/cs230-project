"""Sensor package schemas: what the Add host dialog needs to print the install steps."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class SensorPackage(BaseModel):
    file: str
    version: str
    arch: Literal["arm64", "amd64"]
    size: int
    sha256: str
    built_at: datetime


class SensorPackages(BaseModel):
    """`server_url` is where hosts reach the server (ROGUE_SENSOR_SERVER_URL); null means the UI uses its own origin.
    Packages are served unauthenticated by the api at /downloads/sensor/<file>, next to /downloads/sensor/SHA256SUMS.
    The list is newest first: numeric version, then `built_at` (the file's mtime)."""

    server_url: str | None
    checksums_file: str
    packages: list[SensorPackage]
