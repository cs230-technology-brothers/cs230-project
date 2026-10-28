"""Alert routes (architecture.md section 5): the queue and detail for reading; status, verdict and notes for triage.

The triage routes take JSON and a CSRF token like every unsafe analyst route (`guard.analyst`). Lifecycle:
`new` to `triaged`, `new` or `triaged` to `closed`, and `closed` back to `triaged` (the analyst's reopen); anything else
is a 409. Reopening on a higher severity is the worker's rule, not an API call.
"""

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request

from rogue_server.api.alerts import store
from rogue_server.api.alerts.schema import AlertDetail, AlertPage, NoteCreate, StatusUpdate, VerdictSet
from rogue_server.api.auth import guard, session
from rogue_server.api.deps import ApiError, engine_of, ip_of, not_found
from rogue_server.api.shared import AlertStatus, ErrorBody, Severity

router = APIRouter(
    prefix="/api/v1/alerts",
    tags=["alerts"],
    responses={401: {"model": ErrorBody}, 403: {"model": ErrorBody}, 429: {"model": ErrorBody}},
)
Analyst = Annotated[session.Principal, Depends(guard.analyst)]
MAX_PAGE = 200
NOT_FOUND: dict[int | str, dict[str, Any]] = {404: {"model": ErrorBody}}


def _actor(request: Request, principal: session.Principal) -> store.Actor:
    return store.Actor(principal.user_id, ip_of(request))


@router.get("", response_model=AlertPage)
def list_alerts(
    request: Request,
    _: Analyst,
    status: Annotated[list[AlertStatus] | None, Query(max_length=3)] = None,
    severity: Annotated[list[Severity] | None, Query(max_length=4)] = None,
    q: Annotated[str | None, Query(max_length=64)] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 50,
    cursor: Annotated[str | None, Query(max_length=256)] = None,
) -> AlertPage:
    """Highest severity first, then newest. `severity` and `status` take several values. `q` matches the host name
    (contains) or the session's user id (`1000` or `uid 1000`). `new_count` counts every `new` alert, whatever the
    filter; `counts` the open alerts matching `q`."""
    return store.list_alerts(engine_of(request), statuses=status, severities=severity, q=q, after=cursor, limit=limit)


@router.get("/{alert_id}", response_model=AlertDetail, responses=NOT_FOUND)
def get_alert(alert_id: UUID, request: Request, _: Analyst) -> AlertDetail:
    try:
        return store.get_alert(engine_of(request), alert_id)
    except store.AlertNotFoundError:
        raise not_found() from None


@router.patch("/{alert_id}", response_model=AlertDetail, responses={**NOT_FOUND, 409: {"model": ErrorBody}})
def update_alert(alert_id: UUID, body: StatusUpdate, request: Request, principal: Analyst) -> AlertDetail:
    try:
        return store.set_status(engine_of(request), alert_id, body.status, _actor(request, principal))
    except store.AlertNotFoundError:
        raise not_found() from None
    except store.InvalidTransitionError:
        raise ApiError(409, "invalid_transition") from None


@router.post("/{alert_id}/verdict", response_model=AlertDetail, responses=NOT_FOUND)
def set_verdict(alert_id: UUID, body: VerdictSet, request: Request, principal: Analyst) -> AlertDetail:
    try:
        return store.set_verdict(engine_of(request), alert_id, body.verdict, _actor(request, principal))
    except store.AlertNotFoundError:
        raise not_found() from None


@router.post("/{alert_id}/notes", status_code=201, response_model=AlertDetail, responses=NOT_FOUND)
def add_note(alert_id: UUID, body: NoteCreate, request: Request, principal: Analyst) -> AlertDetail:
    try:
        return store.add_note(engine_of(request), alert_id, body.note, _actor(request, principal))
    except store.AlertNotFoundError:
        raise not_found() from None
