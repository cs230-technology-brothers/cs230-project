"""User management routes (architecture.md, "Users and audit"): admin only, except `GET /assignable`.

`guard.admin` also enforces the CSRF token on the unsafe methods. Create and reset return a one-time temporary password
(never logged, only its hash stored); the user must change it at first sign-in. Emailing invites is for the notifier
later. The last active admin can't be demoted or disabled (409 `last_admin`); disabling or resetting ends the user's
sessions.
"""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request

from rogue_server.api.auth import guard, session
from rogue_server.api.deps import ApiError, engine_of, ip_of, not_found
from rogue_server.api.hosts.store import Actor
from rogue_server.api.shared import ErrorBody
from rogue_server.api.users import store
from rogue_server.api.users.schema import AssignableList, CreateUser, UpdateUser, UserItem, UserList, UserWithPassword

router = APIRouter(
    prefix="/api/v1/users",
    tags=["users"],
    responses={code: {"model": ErrorBody} for code in (401, 403, 404, 409, 429)},
)
Admin = Annotated[session.Principal, Depends(guard.admin)]
Analyst = Annotated[session.Principal, Depends(guard.analyst)]


def _actor(request: Request, principal: session.Principal) -> Actor:
    return Actor("user", principal.user_id, ip_of(request))


@router.get("/assignable", response_model=AssignableList)
def assignable(request: Request, _: Analyst) -> AssignableList:
    """Active users, id and email only: the assignee picker for any analyst."""
    return AssignableList(items=store.list_assignable(engine_of(request)))


@router.get("", response_model=UserList)
def list_users(request: Request, _: Admin) -> UserList:
    return UserList(items=store.list_users(engine_of(request)))


@router.post("", status_code=201, response_model=UserWithPassword)
def create_user(body: CreateUser, request: Request, principal: Admin) -> UserWithPassword:
    """409 `email_taken` when the address exists (compared without case)."""
    try:
        return store.create_user(engine_of(request), body.email, body.role, _actor(request, principal))
    except store.EmailTakenError:
        raise ApiError(409, "email_taken") from None


@router.patch("/{user_id}", response_model=UserItem)
def update_user(user_id: UUID, body: UpdateUser, request: Request, principal: Admin) -> UserItem:
    try:
        return store.update_user(engine_of(request), str(user_id), body.role, body.disabled, _actor(request, principal))
    except store.UserNotFoundError:
        raise not_found() from None
    except store.LastAdminError:
        raise ApiError(409, "last_admin") from None


@router.post("/{user_id}/reset-password", response_model=UserWithPassword)
def reset_password(user_id: UUID, request: Request, principal: Admin) -> UserWithPassword:
    """A new temporary password; the user must change it, and every session and remembered browser of theirs ends.
    Not for your own account (409 `self_reset`): that would sign you out and show the password nowhere you can read it
    from; change your own password in Settings."""
    if str(user_id) == principal.user_id:
        raise ApiError(409, "self_reset")
    try:
        return store.reset_password(engine_of(request), str(user_id), _actor(request, principal))
    except store.UserNotFoundError:
        raise not_found() from None


@router.post("/{user_id}/unlock", response_model=UserItem)
def unlock(user_id: UUID, request: Request, principal: Admin) -> UserItem:
    """Clears the login lockout counters, like the `unlock-user` command."""
    try:
        return store.unlock(engine_of(request), str(user_id), _actor(request, principal))
    except store.UserNotFoundError:
        raise not_found() from None
