"""Host group routes (architecture.md, "Host groups"): analysts read; admins create, rename, delete and assign hosts.

Admin routes depend on `guard.admin`, which also enforces CSRF on the unsafe methods. Deleting a group that still has
hosts is a 409 `group_not_empty`: move the hosts out first.
"""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response

from rogue_server.api.auth import guard, session
from rogue_server.api.deps import ApiError, engine_of, ip_of, not_found
from rogue_server.api.hostgroups import store
from rogue_server.api.hostgroups.schema import CreateGroup, HostGroup, HostGroupList, UpdateGroup
from rogue_server.api.hosts.store import Actor
from rogue_server.api.shared import ErrorBody

router = APIRouter(
    prefix="/api/v1/host-groups",
    tags=["host-groups"],
    responses={code: {"model": ErrorBody} for code in (401, 403, 404, 409, 429)},
)
Analyst = Annotated[session.Principal, Depends(guard.analyst)]
Admin = Annotated[session.Principal, Depends(guard.admin)]


def _actor(request: Request, principal: session.Principal) -> Actor:
    return Actor("user", principal.user_id, ip_of(request))


@router.get("", response_model=HostGroupList)
def list_groups(request: Request, _: Analyst) -> HostGroupList:
    """Every group with its host count and whether it has its own detection policy (`override`)."""
    return HostGroupList(items=store.list_groups(engine_of(request)))


@router.post("", status_code=201, response_model=HostGroup)
def create_group(body: CreateGroup, request: Request, principal: Admin) -> HostGroup:
    try:
        return store.create_group(engine_of(request), body.name, body.description, _actor(request, principal))
    except store.NameTakenError:
        raise ApiError(409, "name_taken") from None
    except store.TooManyGroupsError:
        raise ApiError(409, "too_many_groups") from None


@router.patch("/{group_id}", response_model=HostGroup)
def update_group(group_id: UUID, body: UpdateGroup, request: Request, principal: Admin) -> HostGroup:
    try:
        return store.update_group(
            engine_of(request), str(group_id), body.name, body.description, _actor(request, principal)
        )
    except store.GroupNotFoundError:
        raise not_found() from None
    except store.NameTakenError:
        raise ApiError(409, "name_taken") from None


@router.delete("/{group_id}", status_code=204)
def delete_group(group_id: UUID, request: Request, principal: Admin) -> Response:
    """Only an empty group can be deleted (409 `group_not_empty` otherwise). Its policy override goes with it."""
    try:
        store.delete_group(engine_of(request), str(group_id), _actor(request, principal))
    except store.GroupNotFoundError:
        raise not_found() from None
    except store.GroupNotEmptyError:
        raise ApiError(409, "group_not_empty") from None
    return Response(status_code=204)
