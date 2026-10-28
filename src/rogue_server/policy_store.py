"""Detection policy versions in the database: the immutable `policies` table and the `active_policy` pointer.

Plain SQL on a Connection, used by the migrate seed (owner), the API (insert and activate) and the worker (read only).
A version is sealed by `policy.policy_hash`; `intact` recomputes it, so a row edited behind the app's back is refused.
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import Connection, text

from rogue_server import policy
from rogue_server.aggregate import Policy

log = logging.getLogger("rogue.policy")

POLICY_LOCK = 5_207_004
COLUMNS = (
    'p.id, p.group_id, p.version, p.kind, p.preset, p."values" AS policy_values, p.base_calibration_hash,'
    " p.policy_hash, p.note, p.created_by, p.created_at"
)


@dataclass(frozen=True)
class Stored:
    id: int
    group_id: str | None
    version: int
    kind: str  # preset or advanced
    preset: str | None  # sensitive, balanced or conservative; None for advanced
    values: dict[str, Any]
    base_calibration_hash: str
    policy_hash: str
    note: str
    created_by: str | None
    created_at: datetime

    @property
    def name(self) -> str:
        return self.preset.capitalize() if self.preset else "Advanced"

    @property
    def key(self) -> str:
        return preset_key(self.kind, self.preset)


def preset_key(kind: str, preset: str | None) -> str:
    """What the hash records as the preset: its name, or `advanced`."""
    return preset if kind == "preset" and preset else "advanced"


def stored(row: Any) -> Stored:
    return Stored(
        id=row.id,
        group_id=str(row.group_id) if row.group_id is not None else None,
        version=row.version,
        kind=row.kind,
        preset=row.preset,
        values=row.policy_values,
        base_calibration_hash=row.base_calibration_hash,
        policy_hash=row.policy_hash,
        note=row.note,
        created_by=str(row.created_by) if row.created_by is not None else None,
        created_at=row.created_at,
    )


def hash_of(found: Stored) -> str:
    return policy.policy_hash(
        base_calibration_hash=found.base_calibration_hash,
        scope=found.group_id,
        version=found.version,
        preset=found.key,
        values=found.values,
    )


def intact(found: Stored) -> bool:
    return hash_of(found) == found.policy_hash


def load_active(conn: Connection) -> Stored | None:
    row = conn.execute(
        text(f"SELECT {COLUMNS} FROM active_policy a JOIN policies p ON p.id = a.policy_id")
    ).one_or_none()
    return stored(row) if row is not None else None


def get(conn: Connection, policy_id: int) -> Stored | None:
    row = conn.execute(text(f"SELECT {COLUMNS} FROM policies p WHERE p.id = :id"), {"id": policy_id}).one_or_none()
    return stored(row) if row is not None else None


def insert_version(
    conn: Connection,
    *,
    kind: str,
    preset: str | None,
    values: dict[str, Any],
    base_calibration_hash: str,
    note: str,
    created_by: str | None,
) -> Stored:
    """The next version (all hosts), sealed. Versions are numbered under a lock, so two writers cannot collide."""
    conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": POLICY_LOCK})
    version = conn.execute(
        text("SELECT coalesce(max(version), 0) + 1 FROM policies WHERE group_id IS NULL")
    ).scalar_one()
    sealed = policy.policy_hash(
        base_calibration_hash=base_calibration_hash,
        scope=None,
        version=version,
        preset=preset_key(kind, preset),
        values=values,
    )
    row = conn.execute(
        text(
            'INSERT INTO policies (version, kind, preset, "values", base_calibration_hash, policy_hash, note,'
            " created_by) VALUES (:version, :kind, :preset, CAST(:values AS jsonb), :base, :hash, :note, :by)"
            f" RETURNING {COLUMNS.replace('p.', '')}"
        ),
        {
            "version": version,
            "kind": kind,
            "preset": preset,
            "values": json.dumps(values),
            "base": base_calibration_hash,
            "hash": sealed,
            "note": note,
            "by": created_by,
        },
    ).one()
    return stored(row)


def activate(conn: Connection, policy_id: int, user_id: str | None) -> int | None:
    """Make `policy_id` the active policy; returns the id it replaced."""
    previous = conn.execute(text("SELECT policy_id FROM active_policy FOR UPDATE")).scalar()
    conn.execute(
        text(
            "INSERT INTO active_policy (id, policy_id, activated_at, activated_by) VALUES (1, :id, now(), :by)"
            " ON CONFLICT (id) DO UPDATE SET policy_id = :id, activated_at = now(), activated_by = :by"
        ),
        {"id": policy_id, "by": user_id},
    )
    return previous


@dataclass(frozen=True)
class Resolved:
    """The rule the worker applies, with what it records next to every score and alert. `id`, `version` and `hash` are
    None for the implicit Balanced (no usable active policy), which is the calibration's own rule."""

    rule: Policy
    id: int | None
    version: int | None
    preset: str  # sensitive, balanced, conservative or advanced
    name: str
    hash: str | None

    def snapshot(self) -> dict[str, Any]:
        return {
            "policy_id": self.id,
            "policy_version": self.version,
            "policy_hash": self.hash,
            "policy_preset": self.preset,
            "policy_name": self.name,
        }


def implicit_balanced(calibration: dict) -> Resolved:
    return Resolved(Policy.from_calibration(calibration), None, None, "balanced", "Balanced", None)


def refusal(active: Stored, calibration: dict) -> str | None:
    """Why the worker will not apply a stored policy under this calibration (None: it will)."""
    if active.base_calibration_hash != calibration["calibration_hash"]:
        return "another calibration"
    if not intact(active):
        return "hash mismatch"
    if not policy.validate(active.values, calibration).ok:
        return "invalid values"
    return None


class PolicyCache:
    """The active policy for one calibration. One cheap query per call; the checks and the rule are rebuilt only when
    the active hash changes."""

    def __init__(self) -> None:
        self._built: dict[tuple[str, str], Resolved] = {}
        self._refused: set[str] = set()

    def resolve(self, conn: Connection, calibration: dict) -> Resolved:
        active = load_active(conn)
        if active is None:
            return implicit_balanced(calibration)
        key = (active.policy_hash, calibration["calibration_hash"])
        found = self._built.get(key)
        if found is None:
            found = self._build(active, calibration)
            if found is None:
                return implicit_balanced(calibration)
            self._built = {key: found}
        return found

    def _build(self, active: Stored, calibration: dict) -> Resolved | None:
        reason = refusal(active, calibration)
        if reason is not None:
            if active.policy_hash not in self._refused:
                self._refused.add(active.policy_hash)
                log.error("active policy %s refused (%s); using the implicit Balanced", active.version, reason)
            return None
        return Resolved(
            policy.policy_of(active.values, calibration),
            active.id,
            active.version,
            active.key,
            active.name,
            active.policy_hash,
        )
