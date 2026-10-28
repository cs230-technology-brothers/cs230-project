"""Detection policy schemas: the active policy, the presets, the history, the preview and the change requests.

Policy values are typed (strict, no NaN) so malformed input is a plain 422; range checks are `policy.validate`, whose
codes come back in `PolicyRejected`. Nothing here carries command text.
"""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints, field_validator, model_validator

from rogue_server.api.alerts.schema import Strict
from rogue_server.api.shared import GroupRef
from rogue_server.policy import NOTE_MAX

PresetName = Literal["sensitive", "balanced", "conservative"]
Basis = Literal["calibrated", "estimated", "custom"]
PolicyState = Literal["stored", "implicit", "refused"]
MAX_DAYS = 90
DEFAULT_DAYS = 30
MAX_ACKNOWLEDGEMENTS = 32
Note = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=NOTE_MAX)]
Code = Annotated[str, StringConstraints(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")]


class PolicyValues(BaseModel):
    """The editable settings (`policy.VALUE_FIELDS`). `clip` and the reference level come from the calibration."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    k: int
    n_min: int
    T_R: float  # noqa: N815 (the design's name)
    h: float
    kappa: float
    bands: Annotated[list[float], Field(min_length=3, max_length=3)]
    rolling: bool
    cusum: bool
    scrub_evasion: bool


class Issue(BaseModel):
    field: str
    code: str
    message: str


class PolicyVersion(BaseModel):
    id: int | None
    version: int | None
    kind: Literal["preset", "advanced"]
    preset: PresetName | None
    name: str
    basis: Basis
    values: PolicyValues
    note: str | None
    created_by: str | None  # the admin's email; null for the seed
    created_at: datetime | None
    policy_hash: str | None
    base_calibration_hash: str | None
    active: bool


class ActivePolicy(PolicyVersion):
    """`implicit`: no stored policy, so the worker applies Balanced from the calibration. `refused`: the stored
    version was not accepted (another calibration, a hash mismatch or invalid values) and the worker applies the
    implicit Balanced instead; the fields describe the stored version."""

    state: PolicyState
    activated_at: datetime | None
    activated_by: str | None
    scope: Literal["global", "group"] = "global"  # where this policy is defined: all hosts, or one group's override
    group_id: UUID | None = None


class AlertedOf(BaseModel):
    alerted: int
    n: int


class PresetMetrics(BaseModel):
    """Stress-model results of the presets file (dev split only; `estimated` unless the preset is calibrated)."""

    dev_exercise_humans_alerting: AlertedOf
    alert_delay_commands: int
    handoff_delay_commands: int
    dev_ai_sessions_alerting_share: float
    false_alarm_estimate: dict[str, float]
    detection_with_half_human_looking_commands: float


class PresetInfo(BaseModel):
    name: PresetName
    label: str
    one_liner: str
    basis: Basis
    values: PolicyValues
    metrics: PresetMetrics | None


class PolicyOverview(BaseModel):
    """`group` is the group asked for (null: the global policy). A group without an override has `inherited` true and
    `active` is then the global policy its hosts follow."""

    active: ActivePolicy
    group: GroupRef | None = None
    inherited: bool = False
    presets: list[PresetInfo]
    advanced_one_liner: str
    footnote: str
    notes: list[str]
    release_tag: str
    calibration_hash: str
    presets_hash: str | None
    preview_max_days: int
    preview_default_days: int


class PolicyHistory(BaseModel):
    items: list[PolicyVersion]


class Choice(BaseModel):
    """A preset by name, or advanced values. Exactly one."""

    model_config = ConfigDict(extra="forbid")

    preset: PresetName | None = None
    values: PolicyValues | None = None

    @model_validator(mode="after")
    def one_of(self) -> "Choice":
        if (self.preset is None) == (self.values is None):
            raise ValueError("preset or values")
        return self


class PreviewRequest(Choice):
    """With `group_id` the replay covers that group's hosts and compares with what the group is judged by now; without
    it, every host not covered by a group override."""

    days: Annotated[StrictInt, Field(ge=1, le=MAX_DAYS)] = DEFAULT_DAYS
    group_id: UUID | None = None


class SeverityMix(BaseModel):
    info: int
    low: int
    medium: int
    high: int


class AlertCounts(BaseModel):
    total: int
    by_severity: SeverityMix


class Changed(BaseModel):
    count: int
    example_session_ids: list[int]  # up to 20; the sessions' ids, never their commands


class VerdictCounts(BaseModel):
    """What analysts marked the changed sessions as (`unmarked`: no verdict)."""

    agent: int
    human: int
    mixed: int
    unmarked: int


class Excluded(BaseModel):
    """Sessions a replay cannot judge the way production would; they are left out of the alert counts.

    `closed`: an analyst closed the session's alert (it reopens only above the closing level). `held`: the open
    alert's severity differs from what the active policy calls for now (opened earlier or under another policy).
    `scoring`: commands of the session are not scored yet.
    """

    closed: int
    held: int
    scoring: int


class Delay(BaseModel):
    """Median number of commands before the alert fires (the commands up to and including the trigger)."""

    now: float | None
    candidate: float | None


class Impact(BaseModel):
    days: int
    since: datetime
    sessions_in_window: int
    sessions_evaluated: int
    compared: int
    excluded: Excluded
    now: AlertCounts
    candidate: AlertCounts
    added: Changed
    removed: Changed
    changed_verdicts: dict[Literal["added", "removed"], VerdictCounts]
    median_delay_commands: Delay
    truncated: bool
    truncated_reason: Literal["session_cap", "time_budget"] | None
    session_cap: int
    elapsed_ms: int


class PreviewResult(BaseModel):
    valid: bool
    errors: list[Issue]
    warnings: list[Issue]
    impact_warnings: list[Issue]
    acknowledgements_required: list[str]  # codes a save of these values must acknowledge
    candidate: PolicyValues | None
    candidate_kind: Literal["preset", "advanced"] | None
    impact: Impact | None


class PolicyChange(Choice):
    """With `group_id` this creates that group's override; without it, the global policy."""

    group_id: UUID | None = None
    note: Note
    acknowledged_warnings: Annotated[list[Code], Field(max_length=MAX_ACKNOWLEDGEMENTS)] = []
    confirmation: Annotated[str, StringConstraints(max_length=64)] | None = None

    @field_validator("note")
    @classmethod
    def no_nul(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("NUL")
        return value


class RestoreRequest(Strict):
    note: Note

    @field_validator("note")
    @classmethod
    def no_nul(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("NUL")
        return value


class InheritRequest(BaseModel):
    """Remove a group's override so its hosts follow the global policy again."""

    model_config = ConfigDict(extra="forbid")

    group_id: UUID
    note: Note

    @field_validator("note")
    @classmethod
    def no_nul(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("NUL")
        return value


class PolicyRejected(BaseModel):
    """A 422 about the policy itself (`error`: `invalid_policy` or `acknowledgement_required`), or the plain
    `invalid_request` of a malformed body (both lists empty)."""

    error: str
    errors: list[Issue] = []
    missing_acknowledgements: list[str] = []
