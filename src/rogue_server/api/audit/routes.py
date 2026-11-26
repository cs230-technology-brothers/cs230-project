"""`GET /api/v1/audit` (admin): the audit log, newest first. Read only; nothing in the API writes or deletes rows."""

from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request

from rogue_server.api.audit import store
from rogue_server.api.audit.schema import AuditPage
from rogue_server.api.auth import guard, session
from rogue_server.api.deps import engine_of
from rogue_server.api.shared import ErrorBody

router = APIRouter(
    prefix="/api/v1/audit",
    tags=["audit"],
    responses={401: {"model": ErrorBody}, 403: {"model": ErrorBody}, 429: {"model": ErrorBody}},
)
Admin = Annotated[session.Principal, Depends(guard.admin)]
MAX_PAGE = 200
Name = Annotated[str | None, Query(max_length=64, pattern=r"^[a-z0-9_.]+$")]
NO_NUL = r"^[^\x00]*$"  # Postgres text cannot hold NUL: a bind with one raises, so it is a 422 here


def _utc(value: datetime | None) -> datetime | None:
    return value if value is None or value.tzinfo else value.replace(tzinfo=UTC)


@router.get("", response_model=AuditPage)
def list_audit(
    request: Request,
    _: Admin,
    actor: Annotated[str | None, Query(max_length=254, pattern=NO_NUL)] = None,
    action: Name = None,
    target_type: Name = None,
    target_id: Annotated[str | None, Query(max_length=128, pattern=NO_NUL)] = None,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 50,
    cursor: Annotated[str | None, Query(max_length=256)] = None,
) -> AuditPage:
    """`actor` is a user or host id (exact) or part of a user's email. `action` is a prefix (`alert.`, `user.created`).
    `since` is inclusive, `until` exclusive; a time without a zone is UTC."""
    return store.list_audit(
        engine_of(request),
        actor=actor,
        action=action,
        target_type=target_type,
        target_id=target_id,
        since=_utc(since),
        until=_utc(until),
        after=cursor,
        limit=limit,
    )
