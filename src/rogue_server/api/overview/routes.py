"""`GET /api/v1/overview` (analyst): the landing page's aggregates."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request

from rogue_server.api.auth import guard, session
from rogue_server.api.deps import engine_of
from rogue_server.api.overview import store
from rogue_server.api.overview.schema import DEFAULT_DAYS, MAX_DAYS, Overview
from rogue_server.api.shared import ErrorBody

router = APIRouter(
    prefix="/api/v1/overview",
    tags=["overview"],
    responses={401: {"model": ErrorBody}, 403: {"model": ErrorBody}, 429: {"model": ErrorBody}},
)
Analyst = Annotated[session.Principal, Depends(guard.analyst)]


@router.get("", response_model=Overview)
def get_overview(
    request: Request,
    principal: Analyst,
    days: Annotated[int, Query(ge=1, le=MAX_DAYS)] = DEFAULT_DAYS,
    include_test: bool = False,
) -> Overview:
    """Counts only. `days` sets the length of the daily trend (the 7 and 30 day totals are fixed). Replay (test) hosts
    are left out of every count unless `include_test` is true. `attention` starts with the caller's own open alerts."""
    return store.overview(engine_of(request), days=days, include_test=include_test, user_id=principal.user_id)
