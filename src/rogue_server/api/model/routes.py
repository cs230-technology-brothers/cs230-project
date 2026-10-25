"""Model routes (architecture.md sections 5 and 11): the active release, its thresholds and calibration, the queue
depth and the worker heartbeat."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from rogue_server.api.auth import guard, session
from rogue_server.api.deps import engine_of
from rogue_server.api.model import store
from rogue_server.api.model.schema import ModelStatus, ReleaseList
from rogue_server.api.shared import ErrorBody

router = APIRouter(
    prefix="/api/v1/model",
    tags=["model"],
    responses={401: {"model": ErrorBody}, 403: {"model": ErrorBody}, 429: {"model": ErrorBody}},
)
Analyst = Annotated[session.Principal, Depends(guard.analyst)]


@router.get("", response_model=ModelStatus)
def get_model(request: Request, _: Analyst) -> ModelStatus:
    return store.status(engine_of(request))


@router.get("/releases", response_model=ReleaseList)
def list_releases(request: Request, _: Analyst) -> ReleaseList:
    return store.releases(engine_of(request))
