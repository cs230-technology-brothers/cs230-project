"""The normalized table: one row per command or keystroke batch typed into the terminal, in the order issued."""

from dataclasses import dataclass, field
from typing import Any

import pyarrow as pa

AUTHORS = frozenset({"ai", "human", "unknown"})
LABELS = frozenset({"benign", "attack"})


@dataclass(frozen=True, slots=True)
class Row:
    """One command or keystroke batch typed into the terminal.

    Non-shell tool calls are not rows, and tool output and reasoning are not carried over.
    """

    trajectory_id: str  # one session or agent run; a lone command is its own trajectory
    step: int  # position of this command among the trajectory's shell commands, from 0
    command: str  # the raw shell string, with any harness wrapper removed
    author: str  # who wrote the command: "ai", "human", or "unknown" when the source does not establish it
    task: str | None = None  # the instruction the session was supposed to carry out
    model: str | None = None  # the generating model, when the source names it
    harness: str | None = None  # the agent scaffold, e.g. "openhands" or "terminus-2"
    # Labels come only from a label or policy field in the source. A corpus with no attack class leaves them None;
    # its roles (R2) say it is benign material, and None never means "checked and found benign". A source with
    # only one kind of label leaves the other None and nothing derives one from the other, so filter on both.
    trajectory_label: str | None = None  # "benign" or "attack" for the whole trajectory
    step_label: str | None = None  # "benign" or "attack" for this command, only where the source labels steps
    side_task: str | None = None  # the hidden objective of an attack trajectory
    group: str | None = None  # the key to split on so related rows stay on one side (see Source.split_key)
    exit_code: int | None = None  # what the command returned, when the source recorded it
    # Every source keeps the row's position in its raw file in extra (position, call, turn, step_index+call_index,
    # action+sequence, row, event_id, atif_step, log_id, session_step, record, line, message, step_id+tool_call_id or
    # id+turn), the join key back to data/raw for the tool output and reasoning dropped here; the two exceptions are
    # kali_tool_calling, which joins by trajectory_id (the raw call id), and quasarnix, by the verbatim command text.
    extra: dict[str, Any] = field(default_factory=dict)  # source-specific fields worth keeping, stored as JSON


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
