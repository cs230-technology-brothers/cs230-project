"""Detection policy routes (architecture.md, "Detection policies").

Analysts read the policy, the presets and the history. Admins preview, create and restore; those are unsafe, so they
carry a CSRF token like every unsafe analyst route (`guard.admin`). A policy the server will not save is a 422 with the
reason codes (`PolicyRejected`); the messages are fixed text and never echo the request.
"""

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, Path, Query, Request
from fastapi.responses import JSONResponse

from rogue_server.api.auth import guard, session
from rogue_server.api.deps import ApiError, engine_of, ip_of, not_found
from rogue_server.api.detection import preview as previews
from rogue_server.api.detection import store
from rogue_server.api.detection.schema import (
    ActivePolicy,
    InheritRequest,
    PolicyChange,
    PolicyHistory,
    PolicyOverview,
    PolicyRejected,
    PreviewRequest,
    PreviewResult,
    RestoreRequest,
)
from rogue_server.api.hostgroups.store import GroupNotFoundError
from rogue_server.api.shared import ErrorBody

router = APIRouter(
    prefix="/api/v1/detection",
    tags=["detection"],
    responses={401: {"model": ErrorBody}, 403: {"model": ErrorBody}, 429: {"model": ErrorBody}},
)
Analyst = Annotated[session.Principal, Depends(guard.analyst)]
Admin = Annotated[session.Principal, Depends(guard.admin)]
NO_CALIBRATION: dict[int | str, dict[str, Any]] = {404: {"model": ErrorBody}, 409: {"model": ErrorBody}}
GroupQuery = Annotated[UUID | None, Query(description="A host group; omitted: the global policy.")]
POLICY_ID = Path(ge=1, le=2**63 - 1)


def _actor(request: Request, principal: session.Principal) -> store.Actor:
    return store.Actor(principal.user_id, ip_of(request))


def _rejected(rejected: store.RejectedError) -> JSONResponse:
    body = PolicyRejected(error=rejected.error, errors=rejected.errors, missing_acknowledgements=rejected.missing)
    return JSONResponse(body.model_dump(), status_code=422)


def _group_not_found() -> ApiError:
    return ApiError(404, "group_not_found")


@router.get("/policy", response_model=PolicyOverview, responses=NO_CALIBRATION)
def get_policy(request: Request, _: Analyst, group_id: GroupQuery = None) -> PolicyOverview:
    """The policy in force and the presets to choose from. With `group_id`, the group's override, or (`inherited`) the
    global policy its hosts follow."""
    try:
        return store.overview(engine_of(request), str(group_id) if group_id else None)
    except store.NoCalibrationError:
        raise ApiError(409, "no_calibration") from None
    except GroupNotFoundError:
        raise _group_not_found() from None


@router.get("/policy/history", response_model=PolicyHistory, responses={404: {"model": ErrorBody}})
def get_history(request: Request, _: Analyst, group_id: GroupQuery = None) -> PolicyHistory:
    """Every version of the scope (global, or the group's), newest first."""
    try:
        return store.history(engine_of(request), str(group_id) if group_id else None)
    except GroupNotFoundError:
        raise _group_not_found() from None


@router.post("/policy/preview", response_model=PreviewResult, responses=NO_CALIBRATION)
def preview_policy(body: PreviewRequest, request: Request, _: Admin) -> PreviewResult:
    """What a candidate would have done over the last `days`, next to the policy in force. Bounded; never any command
    text. Invalid values are a 200 with `valid: false` and the error codes. With `group_id` only that group's hosts are
    replayed."""
    try:
        return previews.preview(
            engine_of(request), body, body.days, group_id=str(body.group_id) if body.group_id else None
        )
    except store.NoCalibrationError:
        raise ApiError(409, "no_calibration") from None
    except GroupNotFoundError:
        raise _group_not_found() from None


@router.post(
    "/policy",
    status_code=201,
    response_model=ActivePolicy,
    responses={**NO_CALIBRATION, 422: {"model": PolicyRejected}},
)
def create_policy(body: PolicyChange, request: Request, principal: Admin) -> ActivePolicy | JSONResponse:
    """Create a new version from a preset or advanced values and make it the active policy. Advanced values need
    every warning acknowledged (`acknowledged_warnings`). With `group_id` it becomes that group's override."""
    try:
        return store.create(
            engine_of(request),
            body,
            note=body.note,
            acknowledged=body.acknowledged_warnings,
            confirmation=body.confirmation,
            actor=_actor(request, principal),
            group_id=str(body.group_id) if body.group_id else None,
        )
    except store.RejectedError as rejected:
        return _rejected(rejected)
    except store.NoCalibrationError:
        raise ApiError(409, "no_calibration") from None
    except GroupNotFoundError:
        raise _group_not_found() from None


@router.post(
    "/policy/{policy_id}/restore",
    status_code=201,
    response_model=ActivePolicy,
    responses={**NO_CALIBRATION, 404: {"model": ErrorBody}},
)
def restore_policy(
    policy_id: Annotated[int, POLICY_ID], body: RestoreRequest, request: Request, principal: Admin
) -> ActivePolicy:
    """A new version copying `policy_id`, which becomes the active policy."""
    try:
        return store.restore(engine_of(request), policy_id, note=body.note, actor=_actor(request, principal))
    except store.PolicyNotFoundError:
        raise not_found() from None
    except store.ConflictError as conflict:
        raise ApiError(409, conflict.code) from None
    except store.NoCalibrationError:
        raise ApiError(409, "no_calibration") from None


@router.post(
    "/policy/inherit",
    response_model=ActivePolicy,
    responses={**NO_CALIBRATION, 404: {"model": ErrorBody}},
)
def inherit_policy(body: InheritRequest, request: Request, principal: Admin) -> ActivePolicy:
    """Remove a group's override so its hosts follow the global policy again; returns that global policy. 409
    `no_override` when the group has none. The note is kept in the audit row."""
    try:
        return store.inherit(engine_of(request), str(body.group_id), note=body.note, actor=_actor(request, principal))
    except GroupNotFoundError:
        raise _group_not_found() from None
    except store.ConflictError as conflict:
        raise ApiError(409, conflict.code) from None
    except store.NoCalibrationError:
        raise ApiError(409, "no_calibration") from None
