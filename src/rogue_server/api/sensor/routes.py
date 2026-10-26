"""Sensor package routes (architecture.md sections 5 and 8): the package list and the public download files."""

from collections.abc import Iterator
from typing import Annotated, BinaryIO

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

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


# Public (the files hold no secrets) and outside /api; the proxy's allow-list matcher is the first filter.
downloads = APIRouter(prefix="/downloads/sensor", tags=["sensor"], include_in_schema=False)
CHUNK = 256 * 1024


def _stream(handle: BinaryIO, size: int) -> Iterator[bytes]:
    with handle:
        left = size
        while left > 0 and (chunk := handle.read(min(CHUNK, left))):
            left -= len(chunk)
            yield chunk


@downloads.api_route("/{name}", methods=["GET", "HEAD"])
def download(name: str, request: Request) -> Response:
    found = packages.open_download(settings_of(request).rogue_sensor_dist_dir, name)
    if found is None:
        raise HTTPException(status_code=404)
    handle, size = found
    text = name == packages.CHECKSUMS
    headers = {"content-length": str(size)}
    if not text:
        headers["content-disposition"] = "attachment"
    media_type = "text/plain" if text else "application/gzip"
    if request.method == "HEAD":
        handle.close()
        return Response(headers=headers, media_type=media_type)
    return StreamingResponse(_stream(handle, size), media_type=media_type, headers=headers)
