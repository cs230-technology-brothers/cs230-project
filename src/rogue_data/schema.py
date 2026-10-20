"""The normalized table: one row per command or keystroke batch typed into the terminal, in the order issued.

data/SCHEMA.md describes the columns, the labels and the roles and provenance vocabularies; this module is the code
that matches it. Keep the two in step.
"""

from dataclasses import dataclass, field
from typing import Any

import pyarrow as pa

AUTHORS = frozenset({"ai", "human", "unknown"})
LABELS = frozenset({"benign", "attack"})


@dataclass(frozen=True, slots=True)
class Row:
    """One command or keystroke batch typed into the terminal, as data/SCHEMA.md defines it."""

    trajectory_id: str
    step: int
    command: str
    author: str  # one of AUTHORS
    task: str | None = None
    model: str | None = None
    harness: str | None = None
    trajectory_label: str | None = None  # one of LABELS, or None: labels are never derived (SCHEMA.md, Labels)
    step_label: str | None = None  # one of LABELS, or None
    side_task: str | None = None
    group: str | None = None
    exit_code: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)  # stored as JSON; holds the join key back to the raw record


# Columns the build adds: source and provenance come from the Source.
SCHEMA = pa.schema(
    [
        ("source", pa.string()),
        ("provenance", pa.string()),
        ("trajectory_id", pa.string()),
        ("step", pa.int32()),
        ("command", pa.string()),
        ("author", pa.string()),
        ("task", pa.string()),
        ("model", pa.string()),
        ("harness", pa.string()),
        ("trajectory_label", pa.string()),
        ("step_label", pa.string()),
        ("side_task", pa.string()),
        ("group", pa.string()),
        ("exit_code", pa.int32()),
        ("extra", pa.string()),
    ]
)


def validate(row: Row) -> None:
    if not row.trajectory_id or row.step < 0:
        raise ValueError(f"trajectory id {row.trajectory_id!r} and step {row.step} must be set and non-negative")
    if not row.command.strip():
        raise ValueError(f"empty command in trajectory {row.trajectory_id!r} step {row.step}")
    if row.author not in AUTHORS:
        raise ValueError(f"author must be one of {sorted(AUTHORS)}, got {row.author!r}")
    for name in ("trajectory_label", "step_label"):
        value = getattr(row, name)
        if value is not None and value not in LABELS:
            raise ValueError(f"{name} must be one of {sorted(LABELS)} or None, got {value!r}")
