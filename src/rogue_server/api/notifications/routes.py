"""Notification routes (architecture.md, "Notifications"): analysts read; admins write.

The SMTP settings come from the environment and cannot be changed here; `/status` says whether mail is set up (the
SMTP address is for admins).
Admin routes depend on `guard.admin`, which also enforces CSRF on the unsafe methods. Rules can be edited while mail is
not configured; nothing is sent until it is.
"""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, Response

from rogue_server.api.auth import guard, session
from rogue_server.api.deps import ApiError, engine_of, ip_of, not_found, settings_of
from rogue_server.api.hosts.store import Actor
from rogue_server.api.ingest.errors import retry_later
from rogue_server.api.notifications import store
from rogue_server.api.notifications.schema import (
    CreateRule,
    Delivery,
    DeliveryPage,
    Rule,
    RuleList,
    SendTest,
    Status,
    UpdateRule,
)
from rogue_server.api.shared import ErrorBody

router = APIRouter(
    prefix="/api/v1/notifications",
    tags=["notifications"],
    responses={code: {"model": ErrorBody} for code in (401, 403, 404, 409, 422, 429)},
)
Analyst = Annotated[session.Principal, Depends(guard.analyst)]
Admin = Annotated[session.Principal, Depends(guard.admin)]
MAX_PAGE = 200


def _actor(request: Request, principal: session.Principal) -> Actor:
    return Actor("user", principal.user_id, ip_of(request))


@router.get("/status", response_model=Status)
def get_status(request: Request, principal: Analyst) -> Status:
    """Whether mail is set up (from the environment), the sender, and what the last 24 hours of deliveries came to.
    The SMTP host, port and security are shown to admins only. No credentials."""
    return store.status(engine_of(request), settings_of(request), admin=principal.role == "admin")


@router.get("/rules", response_model=RuleList)
def list_rules(request: Request, _: Analyst) -> RuleList:
    return store.list_rules(engine_of(request))


@router.post("/rules", status_code=201, response_model=Rule)
def create_rule(body: CreateRule, request: Request, principal: Admin) -> Rule:
    """Up to 20 recipients, plain addresses only. 422 `unknown_group`; 409 `too_many_rules` at the cap of 100."""
    try:
        return store.create_rule(engine_of(request), body, _actor(request, principal))
    except store.UnknownGroupError:
        raise ApiError(422, "unknown_group") from None
    except store.TooManyRulesError:
        raise ApiError(409, "too_many_rules") from None


@router.patch("/rules/{rule_id}", response_model=Rule)
def update_rule(rule_id: UUID, body: UpdateRule, request: Request, principal: Admin) -> Rule:
    """Only the fields sent change; `group_id: null` widens the rule to every host. Turning a rule on starts it from
    now."""
    try:
        return store.update_rule(engine_of(request), str(rule_id), body, _actor(request, principal))
    except store.RuleNotFoundError:
        raise not_found() from None
    except store.UnknownGroupError:
        raise ApiError(422, "unknown_group") from None


@router.delete("/rules/{rule_id}", status_code=204)
def delete_rule(rule_id: UUID, request: Request, principal: Admin) -> Response:
    try:
        store.delete_rule(engine_of(request), str(rule_id), _actor(request, principal))
    except store.RuleNotFoundError:
        raise not_found() from None
    return Response(status_code=204)


@router.post("/test", status_code=202, response_model=Delivery)
def send_test(body: SendTest, request: Request, principal: Admin) -> Delivery:
    """Queue a test email; the notifier sends it within seconds (see `/deliveries`). The recipient must be on a rule or
    be your own address. 409 `not_configured`, 422 `recipient_not_allowed`, 429 `rate_limited` after 5 an hour."""
    if not settings_of(request).smtp_configured:
        raise ApiError(409, "not_configured")
    try:
        return store.queue_test(engine_of(request), body.recipient, _actor(request, principal), principal.email)
    except store.RecipientNotAllowedError:
        raise ApiError(422, "recipient_not_allowed") from None
    except store.RateLimitedError:
        raise retry_later(429, "rate_limited", 600) from None


@router.get("/deliveries", response_model=DeliveryPage)
def list_deliveries(
    request: Request,
    _: Analyst,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 50,
    cursor: Annotated[str | None, Query(max_length=256)] = None,
) -> DeliveryPage:
    """Newest first: one row per alert event and rule, and the test emails."""
    return store.deliveries(engine_of(request), cursor, limit)
