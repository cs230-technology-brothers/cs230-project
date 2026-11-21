"""Suppression rule routes (architecture.md, "Suppression rules"): analysts read; admins write and preview.

A rule only changes whether the worker opens or raises an alert; the session is still scored and stored.
Admin routes depend on `guard.admin`, which also enforces CSRF on the unsafe methods. The preview is a POST (it takes
a body) and so is CSRF-checked too, but it writes nothing. It scans sessions and events, so it is admin only (only
admins can save a rule) and bounded: a statement timeout and two at once.
"""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response

from rogue_server.api.auth import guard, session
from rogue_server.api.deps import ApiError, engine_of, ip_of, not_found
from rogue_server.api.hosts.store import Actor
from rogue_server.api.shared import ErrorBody
from rogue_server.api.suppressions import store
from rogue_server.api.suppressions.schema import CreateRule, Preview, PreviewRequest, Rule, RuleList, UpdateRule

router = APIRouter(
    prefix="/api/v1/suppressions",
    tags=["suppressions"],
    responses={code: {"model": ErrorBody} for code in (401, 403, 404, 409, 422, 429, 503)},
)
Analyst = Annotated[session.Principal, Depends(guard.analyst)]
Admin = Annotated[session.Principal, Depends(guard.admin)]


def _actor(request: Request, principal: session.Principal) -> Actor:
    return Actor("user", principal.user_id, ip_of(request))


@router.get("", response_model=RuleList)
def list_rules(request: Request, _: Analyst) -> RuleList:
    """Every rule, newest first, with its hit count (sessions, once each) and whether it is `active`."""
    return RuleList(items=store.list_rules(engine_of(request)))


@router.post("", status_code=201, response_model=Rule)
def create_rule(body: CreateRule, request: Request, principal: Admin) -> Rule:
    """Conditions are ANDed. A pattern is a literal (`contains` or `prefix`, case-sensitive) and the session matches
    only when every command that would be scored matches it. `expires_at` is required, at most 90 days ahead.
    A pattern needs a host, host group or user id as well (422 `pattern_needs_scope`).
    422 `unknown_host` / `unknown_group` for a missing target; 409 `too_many_rules` at the cap."""
    if body.pattern_without_scope:
        raise ApiError(422, "pattern_needs_scope")
    try:
        return store.create_rule(engine_of(request), body, _actor(request, principal))
    except store.UnknownScopeError as exc:
        raise ApiError(422, f"unknown_{exc.what}") from None
    except store.TooManyRulesError:
        raise ApiError(409, "too_many_rules") from None


@router.post("/preview", response_model=Preview)
def preview_rule(body: PreviewRequest, request: Request, _: Admin) -> Preview:
    """Which sessions of the last `days` (1 to 30) the conditions would match now. Session ids only. 429
    `preview_busy` when two previews are running; 503 `preview_timeout` when the scan exceeds its time limit.
    The same 422 `pattern_needs_scope` as create."""
    if body.pattern_without_scope:
        raise ApiError(422, "pattern_needs_scope")
    return store.preview(engine_of(request), body, body.days)


@router.patch("/{rule_id}", response_model=Rule)
def update_rule(rule_id: UUID, body: UpdateRule, request: Request, principal: Admin) -> Rule:
    """Change the name, effect, reason, expiry or enabled flag. Conditions are fixed: delete and create instead."""
    try:
        return store.update_rule(engine_of(request), str(rule_id), body, _actor(request, principal))
    except store.RuleNotFoundError:
        raise not_found() from None


@router.delete("/{rule_id}", status_code=204)
def delete_rule(rule_id: UUID, request: Request, principal: Admin) -> Response:
    """Removes the rule, its hit rows and the mark on the scores it decided. Alerts keep their snapshot."""
    try:
        store.delete_rule(engine_of(request), str(rule_id), _actor(request, principal))
    except store.RuleNotFoundError:
        raise not_found() from None
    return Response(status_code=204)
