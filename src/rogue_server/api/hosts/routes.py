"""The host routes (architecture.md section 5): analysts read, admins create, enroll, revoke and rename.

Admin routes depend on `guard.admin`, which also enforces CSRF on the unsafe methods. Token values appear only in the
response of the call that issues them.
"""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request

from rogue_server.api.auth import guard, session
from rogue_server.api.deps import ApiError, engine_of, ip_of, not_found, settings_of
from rogue_server.api.hostgroups import store as group_store
from rogue_server.api.hostgroups.schema import SetGroup
from rogue_server.api.hosts import store
from rogue_server.api.hosts.schema import (
    CreateHost,
    EnrollmentIssued,
    Host,
    HostPage,
    Revoked,
    UpdateHost,
)
from rogue_server.api.shared import ErrorBody

router = APIRouter(
    prefix="/api/v1/hosts",
    tags=["hosts"],
    responses={code: {"model": ErrorBody} for code in (401, 403, 404, 409, 429)},
)
Analyst = Annotated[session.Principal, Depends(guard.analyst)]
Admin = Annotated[session.Principal, Depends(guard.admin)]
MAX_PAGE = 200


def _actor(request: Request, principal: session.Principal) -> store.Actor:
    return store.Actor("user", principal.user_id, ip_of(request))


def _issued(issued: store.Issued) -> EnrollmentIssued:
    return EnrollmentIssued(host_id=issued.host_id, enrollment_token=issued.token, expires_at=issued.expires_at)


@router.get("", response_model=HostPage)
def list_hosts(
    request: Request,
    _: Analyst,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 100,
    after: Annotated[str | None, Query(max_length=64, pattern=r"^[^\x00]*$")] = None,
) -> HostPage:
    items, cursor = store.list_hosts(engine_of(request), settings_of(request), after, limit)
    return HostPage(items=items, next_cursor=cursor)


@router.get("/{host_id}", response_model=Host)
def get_host(host_id: UUID, request: Request, _: Analyst) -> Host:
    try:
        return Host(**store.get_host(engine_of(request), settings_of(request), str(host_id)))
    except store.HostNotFoundError:
        raise not_found() from None


@router.post("", status_code=201, response_model=EnrollmentIssued)
def create_host(body: CreateHost, request: Request, principal: Admin) -> EnrollmentIssued:
    try:
        issued = store.create_host(engine_of(request), settings_of(request), body.name, _actor(request, principal))
    except store.NameTakenError:
        raise ApiError(409, "name_taken") from None
    return _issued(issued)


@router.post("/{host_id}/enrollment-tokens", status_code=201, response_model=EnrollmentIssued)
def issue_enrollment(host_id: UUID, request: Request, principal: Admin) -> EnrollmentIssued:
    try:
        issued = store.issue_enrollment(
            engine_of(request), settings_of(request), str(host_id), _actor(request, principal)
        )
    except store.HostNotFoundError:
        raise not_found() from None
    except store.HostDisabledError:
        raise ApiError(409, "host_disabled") from None
    return _issued(issued)


@router.post("/{host_id}/revoke", response_model=Revoked)
def revoke_host(host_id: UUID, request: Request, principal: Admin) -> Revoked:
    try:
        return Revoked(**store.revoke_host(engine_of(request), str(host_id), _actor(request, principal)))
    except store.HostNotFoundError:
        raise not_found() from None


@router.patch("/{host_id}", response_model=Host)
def update_host(host_id: UUID, body: UpdateHost, request: Request, principal: Admin) -> Host:
    try:
        store.rename_host(engine_of(request), str(host_id), body.name, _actor(request, principal))
        return Host(**store.get_host(engine_of(request), settings_of(request), str(host_id)))
    except store.HostNotFoundError:
        raise not_found() from None
    except store.NameTakenError:
        raise ApiError(409, "name_taken") from None


@router.put("/{host_id}/group", response_model=Host)
def set_group(host_id: UUID, body: SetGroup, request: Request, principal: Admin) -> Host:
    """Put the host in a group, or take it out (`group_id` null). The host's detection policy is its group's override
    if the group has one, else the global policy; it applies from the host's next scoring pass."""
    try:
        group_store.set_host_group(
            engine_of(request), str(host_id), str(body.group_id) if body.group_id else None, _actor(request, principal)
        )
        return Host(**store.get_host(engine_of(request), settings_of(request), str(host_id)))
    except store.HostNotFoundError:
        raise not_found() from None
    except group_store.GroupNotFoundError:
        raise ApiError(404, "group_not_found") from None
