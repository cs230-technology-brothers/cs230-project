"""Audit log schema: plain fields and a summary rendered on the server."""

from datetime import datetime

from pydantic import BaseModel


class AuditItem(BaseModel):
    """`actor_email` is set when the actor is a user who still exists; `target_label` is the email of a user, the name
    of a host or of a host group when it still exists. `summary` is built from known detail fields only: never a
    password, token or command."""

    id: int
    when: datetime
    actor_type: str
    actor_id: str | None
    actor_email: str | None
    action: str
    target_type: str | None
    target_id: str | None
    target_label: str | None
    ip: str | None
    summary: str  # in plain words ("Marked as AI agent"); the codes are `action` and `detail`
    detail: dict[str, str | int | float | bool | list[str]]  # the allowlisted detail keys, raw


class AuditPage(BaseModel):
    items: list[AuditItem]
    next_cursor: str | None
