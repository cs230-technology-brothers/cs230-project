"""Detection policy queries: what is in force, the presets, the history and the two writes (create, restore).

Each write is one transaction: the next version (numbered under a lock), the pointer move and the audit row commit
together. The audit detail has codes, ids and the note's length, never the note, except when a group override is
removed: that leaves no policy row to hold the note, so the audit row keeps it.

Scopes: the global policy (`group_id` None) and one override per host group. A group without an override inherits the
global policy; a group's versions are numbered apart from the global ones.
"""

import logging
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Connection, Engine, text

from rogue_server import policy, policy_store
from rogue_server.api.detection.schema import (
    DEFAULT_DAYS,
    MAX_DAYS,
    ActivePolicy,
    Basis,
    Choice,
    Issue,
    PolicyHistory,
    PolicyOverview,
    PolicyValues,
    PolicyVersion,
    PresetInfo,
    PresetMetrics,
)
from rogue_server.api.hostgroups.store import GroupNotFoundError
from rogue_server.api.ingest.auth import audit
from rogue_server.api.shared import GroupRef, PolicyRef
from rogue_server.calibration import presets as presets_file

log = logging.getLogger("rogue.policy")

CALIBRATION_FIELDS = ("calibration_hash", "k", "n_min", "clip", "kappa", "T_R", "h", "A_ref")
HISTORY_MAX = 1000
CONFIRMATION_CODE = "detection_off_confirmation"


class NoCalibrationError(Exception):
    """No active release with a usable calibration: nothing to build a policy on."""


class PolicyNotFoundError(Exception):
    pass


class ConflictError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class RejectedError(Exception):
    """A policy the server will not save: hard errors, or warnings that were not acknowledged."""

    def __init__(self, error: str, errors: list[Issue] | None = None, missing: list[str] | None = None) -> None:
        super().__init__(error)
        self.error = error
        self.errors = errors or []
        self.missing = missing or []


@dataclass(frozen=True)
class Context:
    """The release the worker scores with, its calibration and its presets file (None: only Balanced is offered)."""

    tag: str
    runtime: str
    calibration: dict[str, Any]
    presets: dict[str, Any] | None

    @property
    def calibration_hash(self) -> str:
        return self.calibration["calibration_hash"]


@dataclass(frozen=True)
class Actor:
    user_id: str
    ip: str | None


def context(conn: Connection) -> Context:
    row = conn.execute(
        text(
            "SELECT a.tag, a.runtime, a.calibration_hash, c.calibration FROM active_release a"
            " JOIN calibrations c ON c.calibration_hash = a.calibration_hash"
        )
    ).one_or_none()
    if row is None or not isinstance(row.calibration, dict):
        raise NoCalibrationError
    calibration = {**row.calibration, "calibration_hash": row.calibration_hash}
    if not all(field in calibration for field in CALIBRATION_FIELDS):
        raise NoCalibrationError
    try:
        presets = presets_file.load_presets(row.tag, calibration)
    except ValueError:
        log.error("presets file of %s is invalid; offering Balanced only", row.tag)
        presets = None
    return Context(row.tag, row.runtime, calibration, presets)


def preset_values(ctx: Context, name: str) -> dict[str, Any] | None:
    if ctx.presets is not None:
        return ctx.presets["presets"][name]["values"]
    return policy.balanced_values(ctx.calibration) if name == "balanced" else None


def basis_of(kind: str, preset: str | None) -> Basis:
    return "custom" if kind == "advanced" else "calibrated" if preset == "balanced" else "estimated"


def candidate(ctx: Context, choice: Choice) -> tuple[str, str | None, dict[str, Any]]:
    """(kind, preset, values) of a request. Presets take their values from the server's file, not from the client."""
    if choice.values is not None:
        return "advanced", None, choice.values.model_dump()
    assert choice.preset is not None
    values = preset_values(ctx, choice.preset)
    if values is None:
        raise RejectedError(
            "invalid_policy",
            [
                Issue(
                    field="preset", code="preset_unavailable", message="That preset is not available for this release."
                )
            ],
        )
    return "preset", choice.preset, values


def issues(found: list[policy.Issue]) -> list[Issue]:
    return [Issue(field=i.field, code=i.code, message=i.message) for i in found]


def acknowledgements_required(kind: str, warnings: list[policy.Issue]) -> list[str]:
    """The warning codes a save must acknowledge: those of advanced values (presets are reviewed, not acknowledged),
    plus the typed confirmation for switching detection off."""
    if kind != "advanced":
        return []
    codes = sorted({w.code for w in warnings})
    return [*codes, CONFIRMATION_CODE] if "detection_off" in codes else codes


def _values(raw: Any) -> PolicyValues:
    return PolicyValues.model_validate(raw)


def _version(row: Any, active_id: int | None, created_by: str | None) -> PolicyVersion:
    found = policy_store.stored(row)
    return PolicyVersion(
        id=found.id,
        version=found.version,
        kind=found.kind,  # ty: ignore[invalid-argument-type]
        preset=found.preset,  # ty: ignore[invalid-argument-type]
        name=found.name,
        basis=basis_of(found.kind, found.preset),
        values=_values(found.values),
        note=found.note,
        created_by=created_by,
        created_at=found.created_at,
        policy_hash=found.policy_hash,
        base_calibration_hash=found.base_calibration_hash,
        active=found.id == active_id,
    )


def _implicit(ctx: Context) -> ActivePolicy:
    return ActivePolicy(
        id=None,
        version=None,
        kind="preset",
        preset="balanced",
        name="Balanced",
        basis="calibrated",
        values=_values(policy.balanced_values(ctx.calibration)),
        note=None,
        created_by=None,
        created_at=None,
        policy_hash=None,
        base_calibration_hash=ctx.calibration_hash,
        active=True,
        state="implicit",
        activated_at=None,
        activated_by=None,
    )


def _stored_active(conn: Connection, ctx: Context, group_id: str | None) -> ActivePolicy | None:
    """The policy active in exactly this scope, or None."""
    row = conn.execute(
        text(
            f"SELECT {policy_store.COLUMNS}, a.activated_at, u.email AS created_by_email,"
            " au.email AS activated_by_email FROM active_policy a JOIN policies p ON p.id = a.policy_id"
            " LEFT JOIN users u ON u.id = p.created_by LEFT JOIN users au ON au.id = a.activated_by"
            " WHERE a.group_id IS NOT DISTINCT FROM CAST(:group AS uuid)"
        ),
        {"group": group_id},
    ).one_or_none()
    if row is None:
        return None
    found = policy_store.stored(row)
    refused = policy_store.refusal(found, ctx.calibration)
    base = _version(row, found.id, row.created_by_email)
    return ActivePolicy(
        **base.model_dump(),
        state="stored" if refused is None else "refused",
        activated_at=row.activated_at,
        activated_by=row.activated_by_email,
        scope="group" if group_id is not None else "global",
        group_id=group_id,
    )


def _active(conn: Connection, ctx: Context, group_id: str | None = None) -> tuple[ActivePolicy, bool]:
    """The policy shown for a scope, and whether it is inherited (a group with no override shows the global one)."""
    found = _stored_active(conn, ctx, group_id)
    if found is not None:
        return found, False
    if group_id is None:
        return _implicit(ctx), False
    return _active(conn, ctx)[0], True


def group_ref(conn: Connection, group_id: str | None) -> GroupRef | None:
    """The group, None for the global scope; GroupNotFoundError when it does not exist."""
    if group_id is None:
        return None
    row = conn.execute(text("SELECT id, name FROM host_groups WHERE id = :id"), {"id": group_id}).one_or_none()
    if row is None:
        raise GroupNotFoundError
    return GroupRef(id=row.id, name=row.name)


def active_ref(conn: Connection) -> PolicyRef | None:
    """The policy the worker applies (the implicit Balanced when the stored one is refused); null without a
    calibration."""
    try:
        active = _active(conn, context(conn))[0]
    except NoCalibrationError:
        return None
    if active.state == "refused":
        return PolicyRef(name="Balanced", version=None, kind="preset")
    return PolicyRef(name=active.name, version=active.version, kind=active.kind)


def in_force(conn: Connection, ctx: Context, group_id: str | None = None) -> dict[str, Any]:
    """The values the worker applies right now to a group's hosts (None: hosts outside any override): the group's
    override if it accepts it, else the global policy if it accepts it, else the implicit Balanced."""
    for scope in (group_id, None) if group_id is not None else (None,):
        found = policy_store.load_active(conn, scope)
        if found is not None and policy_store.refusal(found, ctx.calibration) is None:
            return found.values
    return policy.balanced_values(ctx.calibration)


def preset_infos(ctx: Context) -> list[PresetInfo]:
    if ctx.presets is None:
        return [
            PresetInfo(
                name="balanced",
                label=presets_file.LABELS["balanced"],
                one_liner=presets_file.ONE_LINERS["balanced"],
                basis="calibrated",
                values=_values(policy.balanced_values(ctx.calibration)),
                metrics=None,
            )
        ]
    out = []
    for name in policy.PRESETS:
        entry = ctx.presets["presets"][name]
        out.append(
            PresetInfo(
                name=name,
                label=entry["label"],
                one_liner=entry["one_liner"],
                basis=entry["basis"],
                values=_values(entry["values"]),
                metrics=PresetMetrics.model_validate(entry["metrics"]) if entry["metrics"] else None,
            )
        )
    return out


def overview(engine: Engine, group_id: str | None = None) -> PolicyOverview:
    with engine.connect() as conn:
        ctx = context(conn)
        group = group_ref(conn, group_id)
        active, inherited = _active(conn, ctx, group_id)
    return PolicyOverview(
        active=active,
        group=group,
        inherited=inherited,
        presets=preset_infos(ctx),
        advanced_one_liner=presets_file.ADVANCED_ONE_LINER,
        footnote=presets_file.FOOTNOTE,
        notes=ctx.presets["notes"] if ctx.presets else [],
        release_tag=ctx.tag,
        calibration_hash=ctx.calibration_hash,
        presets_hash=ctx.presets["presets_hash"] if ctx.presets else None,
        preview_max_days=MAX_DAYS,
        preview_default_days=DEFAULT_DAYS,
    )


def history(engine: Engine, group_id: str | None = None) -> PolicyHistory:
    """The versions of one scope, newest first."""
    with engine.connect() as conn:
        group_ref(conn, group_id)
        active_id = conn.execute(
            text("SELECT policy_id FROM active_policy WHERE group_id IS NOT DISTINCT FROM CAST(:group AS uuid)"),
            {"group": group_id},
        ).scalar()
        rows = conn.execute(
            text(
                f"SELECT {policy_store.COLUMNS}, u.email AS created_by_email FROM policies p"
                " LEFT JOIN users u ON u.id = p.created_by"
                " WHERE p.group_id IS NOT DISTINCT FROM CAST(:group AS uuid) ORDER BY p.id DESC LIMIT :limit"
            ),
            {"group": group_id, "limit": HISTORY_MAX},
        ).all()
    return PolicyHistory(items=[_version(r, active_id, r.created_by_email) for r in rows])


def _audit(conn: Connection, action: str, created: policy_store.Stored, actor: Actor, detail: dict[str, Any]) -> None:
    audit(
        conn,
        action,
        actor_type="user",
        actor_id=actor.user_id,
        target_type="policy",
        target_id=str(created.id),
        ip=actor.ip,
        detail={
            "group_id": created.group_id,
            "version": created.version,
            "policy_hash": created.policy_hash,
            "kind": created.kind,
            "preset": created.preset,
            **detail,
        },
    )


def _activate(
    conn: Connection,
    ctx: Context,
    kind: str,
    preset: str | None,
    values: dict[str, Any],
    note: str,
    actor: Actor,
    group_id: str | None,
) -> tuple[policy_store.Stored, int | None]:
    created = policy_store.insert_version(
        conn,
        kind=kind,
        preset=preset,
        values=values,
        base_calibration_hash=ctx.calibration_hash,
        note=note,
        created_by=actor.user_id,
        group_id=group_id,
    )
    return created, policy_store.activate(conn, created.id, actor.user_id, group_id)


def _action(base: str, group_id: str | None) -> str:
    """`policy.create` for the global policy, `policy.override.create` for a group's."""
    return base if group_id is None else base.replace("policy.", "policy.override.")


def _lock_group(conn: Connection, group_id: str | None) -> None:
    """The group must exist and stay until this transaction ends."""
    if group_id is not None and (
        conn.execute(text("SELECT 1 FROM host_groups WHERE id = :id FOR KEY SHARE"), {"id": group_id}).first() is None
    ):
        raise GroupNotFoundError


def create(
    engine: Engine,
    choice: Choice,
    *,
    note: str,
    acknowledged: list[str],
    confirmation: str | None,
    actor: Actor,
    group_id: str | None = None,
) -> ActivePolicy:
    """A new version in a scope (the global one, or a group's override) that becomes its active policy."""
    with engine.begin() as conn:
        ctx = context(conn)
        _lock_group(conn, group_id)
        kind, preset, values = candidate(ctx, choice)
        found = policy.validate(values, ctx.calibration)
        if found.errors:
            raise RejectedError("invalid_policy", issues(found.errors))
        required = acknowledgements_required(kind, found.warnings)
        missing = [c for c in required if c != CONFIRMATION_CODE and c not in acknowledged]
        if CONFIRMATION_CODE in required and confirmation != policy.CONFIRM_DETECTION_OFF:
            missing.append(CONFIRMATION_CODE)
        if missing:
            raise RejectedError("acknowledgement_required", missing=missing)
        created, previous = _activate(conn, ctx, kind, preset, values, note, actor, group_id)
        _audit(
            conn,
            _action("policy.create", group_id),
            created,
            actor,
            {"previous_policy_id": previous, "acknowledged": sorted(set(acknowledged)), "note_length": len(note)},
        )
        return _stored_active(conn, ctx, group_id) or _implicit(ctx)


def restore(engine: Engine, policy_id: int, *, note: str, actor: Actor) -> ActivePolicy:
    """A new version copying an old one, which becomes the active policy of the same scope."""
    with engine.begin() as conn:
        ctx = context(conn)
        source = policy_store.get(conn, policy_id)
        if source is None:
            raise PolicyNotFoundError
        try:
            _lock_group(conn, source.group_id)
        except GroupNotFoundError:
            raise PolicyNotFoundError from None
        if source.base_calibration_hash != ctx.calibration_hash:
            raise ConflictError("other_calibration")
        if not policy_store.intact(source):
            raise ConflictError("hash_mismatch")
        if not policy.validate(source.values, ctx.calibration).ok:
            raise ConflictError("invalid_policy")
        created, previous = _activate(
            conn, ctx, source.kind, source.preset, source.values, note, actor, source.group_id
        )
        _audit(
            conn,
            _action("policy.restore", source.group_id),
            created,
            actor,
            {
                "restored_from": source.id,
                "restored_version": source.version,
                "previous_policy_id": previous,
                "note_length": len(note),
            },
        )
        return _stored_active(conn, ctx, source.group_id) or _implicit(ctx)


def inherit(engine: Engine, group_id: str, *, note: str, actor: Actor) -> ActivePolicy:
    """Remove a group's override: its hosts follow the global policy again. Returns the global policy."""
    with engine.begin() as conn:
        ctx = context(conn)
        _lock_group(conn, group_id)
        removed_id = policy_store.deactivate(conn, group_id)
        removed = policy_store.get(conn, removed_id) if removed_id is not None else None
        if removed is None:
            raise ConflictError("no_override")
        audit(
            conn,
            "policy.override.remove",
            actor_type="user",
            actor_id=actor.user_id,
            target_type="host_group",
            target_id=group_id,
            ip=actor.ip,
            detail={"removed_policy_id": removed.id, "removed_version": removed.version, "note": note},
        )
        return _active(conn, ctx)[0]
