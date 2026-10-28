"""Notification rule, test email and delivery schemas (architecture.md, "Notifications").

Recipients are validated as plain ASCII addresses (`notify.check_address`), so none can carry a line break into a
header. Unknown fields are refused.
"""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    StringConstraints,
    field_validator,
    model_validator,
)

from rogue_server import notify
from rogue_server.api.shared import Severity
from rogue_server.api.suppressions.schema import ScopeRef
from rogue_server.notify import Mode, RuleEvent

Name = Annotated[StrictStr, StringConstraints(strip_whitespace=True, min_length=1, max_length=notify.MAX_NAME)]
Recipients = Annotated[list[StrictStr], Field(min_length=1, max_length=notify.MAX_RECIPIENTS)]
Events = Annotated[list[RuleEvent], Field(min_length=1, max_length=len(notify.RULE_EVENTS))]
Hour = Annotated[StrictInt, Field(ge=0, le=23)]
DeliveryStatus = Literal["queued", "sent", "failed", "skipped"]


def _addresses(values: list[str]) -> list[str]:
    seen: dict[str, str] = {}
    for value in values:
        try:
            address = notify.check_address(value)
        except notify.AddressError:
            raise ValueError("not an email address") from None
        seen.setdefault(address.lower(), address)
    return list(seen.values())


def _printable(value: str) -> str:
    if any(not c.isprintable() for c in value):
        raise ValueError("control character")
    return value


def _unique_events(values: list[RuleEvent]) -> list[RuleEvent]:
    return [event for event in notify.RULE_EVENTS if event in values]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreateRule(Strict):
    """`group_id` null means every host. `include_commands` adds up to three redacted commands to an immediate email
    (never to a digest); it is off unless asked for. `digest_hour` is the UTC hour a `daily_digest` goes out."""

    name: Name
    recipients: Recipients
    min_severity: Severity = "medium"
    group_id: UUID | None = None
    events: Events = Field(default_factory=lambda: list(notify.RULE_EVENTS))
    mode: Mode = "immediate"
    digest_hour: Hour = notify.DEFAULT_DIGEST_HOUR
    include_commands: StrictBool = False
    enabled: StrictBool = True

    _recipients_ok = field_validator("recipients")(_addresses)
    _events_ok = field_validator("events")(_unique_events)
    _name_ok = field_validator("name")(_printable)


class UpdateRule(Strict):
    """Only the fields sent change; at least one. `group_id: null` widens the rule to every host."""

    name: Name | None = None
    recipients: Recipients | None = None
    min_severity: Severity | None = None
    group_id: UUID | None = None
    events: Events | None = None
    mode: Mode | None = None
    digest_hour: Hour | None = None
    include_commands: StrictBool | None = None
    enabled: StrictBool | None = None

    @field_validator("recipients")
    @classmethod
    def recipients_ok(cls, value: list[str] | None) -> list[str] | None:
        return None if value is None else _addresses(value)

    @field_validator("events")
    @classmethod
    def events_ok(cls, value: list[RuleEvent] | None) -> list[RuleEvent] | None:
        return None if value is None else _unique_events(value)

    @field_validator("name")
    @classmethod
    def name_ok(cls, value: str | None) -> str | None:
        return None if value is None else _printable(value)

    @model_validator(mode="after")
    def something(self) -> "UpdateRule":
        if not self.model_fields_set:
            raise ValueError("nothing to change")
        if any(getattr(self, f) is None for f in self.model_fields_set - {"group_id"}):
            raise ValueError("null")
        return self


class SendTest(Strict):
    """The recipient must be on a rule or be the admin's own address."""

    recipient: StrictStr = Field(max_length=notify.MAX_ADDRESS)

    @field_validator("recipient")
    @classmethod
    def recipient_ok(cls, value: str) -> str:
        return _addresses([value])[0]


class Rule(BaseModel):
    id: UUID
    name: str
    enabled: bool
    recipients: list[str]
    min_severity: Severity
    group: ScopeRef | None
    events: list[RuleEvent]
    mode: Mode
    digest_hour: int
    include_commands: bool
    created_by: str | None  # the admin's email
    created_at: datetime
    updated_at: datetime


class RuleList(BaseModel):
    items: list[Rule]


class DeliveryCounts(BaseModel):
    queued: int
    sent: int
    failed: int
    skipped: int


class Status(BaseModel):
    """What the notifier is set up to do. Credentials never appear. `host`, `port` and `security` (the SMTP server's
    address) are set for admins only; an analyst gets `configured` and the sender. `last_error` is a short code
    (`auth_failed`, `connect_failed`, ...) of the latest failed delivery."""

    configured: bool
    from_address: str | None
    host: str | None
    port: int | None
    security: Literal["starttls", "tls", "none"] | None
    max_per_rule_hour: int
    window_hours: int
    counts: DeliveryCounts
    last_sent_at: datetime | None
    last_failed_at: datetime | None
    last_error: str | None
    last_error_text: str | None  # `last_error` in plain words


class DeliveryRule(BaseModel):
    id: UUID | None  # null once the rule is deleted
    name: str


class Delivery(BaseModel):
    """One queue row: an alert event for a rule (kind `alert`) or a test email. `recipient` is set for tests only; an
    alert goes to the rule's recipients. A digest row is `mode: digest` and shares its email with the others sent at
    the same time."""

    id: UUID
    title: str  # the alert's title ("Possible AI agent on web-01"), or "Test email"
    kind: Literal["alert", "test"]
    rule: DeliveryRule
    alert_id: UUID | None
    event: RuleEvent | None
    host: str | None
    severity: Severity | None
    mode: Literal["immediate", "digest"]
    status: DeliveryStatus
    attempts: int
    last_error: str | None
    status_text: str  # `status` in plain words ("Waiting to be sent")
    error_text: str | None  # `last_error` in plain words ("Couldn't connect to the mail server")
    recipient: str | None
    created_at: datetime
    sent_at: datetime | None


class DeliveryPage(BaseModel):
    items: list[Delivery]
    next_cursor: str | None
