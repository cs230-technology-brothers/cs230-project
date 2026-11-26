"""Alert routes (architecture.md section 5): the queue and detail for reading; status, verdict and notes for triage.

The triage routes take JSON and a CSRF token like every unsafe analyst route (`guard.analyst`). Lifecycle:
`new` to `triaged`, `new` or `triaged` to `closed`, and `closed` back to `triaged` (the analyst's reopen); anything else
is a 409. Reopening on a higher severity is the worker's rule, not an API call.
"""

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse

from rogue_server.api.alerts import store
from rogue_server.api.alerts.schema import (
    AlertDetail,
    AlertPage,
    AssigneeSet,
    BulkConflict,
    BulkRequest,
    BulkResult,
    NoteCreate,
    StatusUpdate,
    VerdictSet,
)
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
UUID_PATTERN = "[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
NOT_FOUND: dict[int | str, dict[str, Any]] = {404: {"model": ErrorBody}}


def _actor(request: Request, principal: session.Principal) -> store.Actor:
    return store.Actor(principal.user_id, ip_of(request))


@router.get("", response_model=AlertPage)
def list_alerts(
    request: Request,
    principal: Analyst,
    status: Annotated[list[AlertStatus] | None, Query(max_length=3)] = None,
    severity: Annotated[list[Severity] | None, Query(max_length=4)] = None,
    q: Annotated[str | None, Query(max_length=64, pattern=r"^[^\x00]*$")] = None,
    assignee: Annotated[str | None, Query(pattern=f"^(me|none|{UUID_PATTERN})$")] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 50,
    cursor: Annotated[str | None, Query(max_length=256)] = None,
) -> AlertPage:
    """Highest severity first, then newest. `severity` and `status` take several values. `q` matches the host name
    (contains) or the session's user id (`1000` or `uid 1000`). `new_count` counts every `new` alert, whatever the
    filter; `counts` the open alerts matching `q`. `assignee` is `me`, `none` (unassigned) or a user id."""
    return store.list_alerts(
        engine_of(request),
        statuses=status,
        severities=severity,
        q=q,
        assignee=assignee,
        me=principal.user_id,
        after=cursor,
        limit=limit,
    )


@router.post(
    "/bulk",
    response_model=BulkResult,
    responses={409: {"model": BulkConflict}, 422: {"model": ErrorBody}},
)
def bulk_triage(body: BulkRequest, request: Request, principal: Analyst) -> BulkResult | JSONResponse:
    """All or nothing: `start_review`, `close` (with a verdict) or `assign` for 1 to 100 distinct alerts. A 409 lists
    the ids that cannot take the action and applies nothing."""
    try:
        return store.bulk(engine_of(request), body, _actor(request, principal))
    except store.BulkFailedError as failed:
        conflict = BulkConflict(error="bulk_failed", failures=failed.failures)
        return JSONResponse(conflict.model_dump(mode="json"), status_code=409)
    except store.InvalidAssigneeError:
        raise ApiError(422, "invalid_assignee") from None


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


@router.put("/{alert_id}/assignee", response_model=AlertDetail, responses={**NOT_FOUND, 422: {"model": ErrorBody}})
def set_assignee(alert_id: UUID, body: AssigneeSet, request: Request, principal: Analyst) -> AlertDetail:
    """Any active user may be assigned; `user_id` null clears the assignee."""
    try:
        return store.set_assignee(engine_of(request), alert_id, body.user_id, _actor(request, principal))
    except store.AlertNotFoundError:
        raise not_found() from None
    except store.InvalidAssigneeError:
        raise ApiError(422, "invalid_assignee") from None
