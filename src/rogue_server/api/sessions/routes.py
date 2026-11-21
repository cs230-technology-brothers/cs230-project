"""Session routes (architecture.md section 5): analysts read sessions, their events and the per-command scores."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Path, Query, Request

from rogue_server.api.auth import guard, session
from rogue_server.api.deps import engine_of, not_found
from rogue_server.api.sessions import store
from rogue_server.api.sessions.schema import EventKind, EventPage, SessionDetail, SessionPage, Strip
from rogue_server.api.shared import ErrorBody, Severity, VerdictFilter
from rogue_server.likelihood import Bucket

router = APIRouter(
    prefix="/api/v1/sessions",
    tags=["sessions"],
    responses={401: {"model": ErrorBody}, 403: {"model": ErrorBody}, 429: {"model": ErrorBody}},
)
Analyst = Annotated[session.Principal, Depends(guard.analyst)]
SessionId = Annotated[int, Path(ge=1, le=9_223_372_036_854_775_807)]
MAX_PAGE = 200
MAX_EVENTS = 500


@router.get("", response_model=SessionPage)
def list_sessions(
    request: Request,
    _: Analyst,
    host: Annotated[UUID | None, Query()] = None,
    verdict: Annotated[VerdictFilter | None, Query()] = None,
    has_alert: Annotated[bool | None, Query()] = None,
    min_severity: Annotated[Severity | None, Query()] = None,
    band: Annotated[Bucket | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 50,
    cursor: Annotated[str | None, Query(max_length=256)] = None,
) -> SessionPage:
    """Newest activity first (`last_event_at`, else the start). `band` is the Overview bucket of the latest score."""
    return store.list_sessions(
        engine_of(request),
        host=str(host) if host else None,
        verdict=verdict,
        has_alert=has_alert,
        min_severity=min_severity,
        band=band,
        after=cursor,
        limit=limit,
    )


@router.get("/{id}", response_model=SessionDetail, responses={404: {"model": ErrorBody}})
def get_session(id: SessionId, request: Request, _: Analyst) -> SessionDetail:
    try:
        return store.get_session(engine_of(request), id)
    except store.SessionNotFoundError:
        raise not_found() from None


@router.get("/{id}/strip", response_model=Strip, responses={404: {"model": ErrorBody}})
def get_strip(id: SessionId, request: Request, _: Analyst) -> Strip:
    """Every command's AI-likelihood band and trace point in `seq` order, for the session strip. Never any text."""
    try:
        return store.get_strip(engine_of(request), id)
    except store.SessionNotFoundError:
        raise not_found() from None


@router.get("/{id}/events", response_model=EventPage, responses={404: {"model": ErrorBody}})
def list_events(
    id: SessionId,
    request: Request,
    _: Analyst,
    after_seq: Annotated[int, Query(ge=-1, le=2_147_483_647)] = -1,
    kind: Annotated[list[EventKind] | None, Query(max_length=3)] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_EVENTS)] = 200,
) -> EventPage:
    """Events in `seq` order after `after_seq`; `next_after_seq` is set while more remain."""
    try:
        return store.list_events(engine_of(request), id, after_seq=after_seq, kinds=kind, limit=limit)
    except store.SessionNotFoundError:
        raise not_found() from None
