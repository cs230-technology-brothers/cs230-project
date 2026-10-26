"""Sensor package routes (architecture.md sections 5 and 8): the packages the proxy serves and the server URL."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from rogue_server.api.auth import guard, session
from rogue_server.api.deps import settings_of
from rogue_server.api.sensor import packages
from rogue_server.api.sensor.schema import SensorPackage, SensorPackages
from rogue_server.api.shared import ErrorBody

router = APIRouter(
    prefix="/api/v1/sensor",
    tags=["sensor"],
    responses={401: {"model": ErrorBody}, 403: {"model": ErrorBody}, 429: {"model": ErrorBody}},
)
Analyst = Annotated[session.Principal, Depends(guard.analyst)]


@router.get("/package", response_model=SensorPackages)
def get_packages(request: Request, _: Analyst) -> SensorPackages:
    settings = settings_of(request)
    return SensorPackages(
        server_url=settings.rogue_sensor_server_url.rstrip("/") or None,
        checksums_file=packages.CHECKSUMS,
        packages=[SensorPackage(**vars(p)) for p in packages.list_packages(settings.rogue_sensor_dist_dir)],
    )
