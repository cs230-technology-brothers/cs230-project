"""Recorded sessions as input: a raw-table parquet (`rogue_data/schema.py`) or a simple JSONL file.

Parquet rows become `typed_line` events by default (`--kind typed_line`): the labels (`author`, `harness`) must not
decide the capture path of a replay. `--kind shell_c` makes every row a `shell_c`; `--kind label` is an explicit opt-in
that derives the kind from the labels (`author == 'ai'` or `harness` set means `shell_c`). That is circular for any
evaluation (the kind then is the label) and is meant for dev demos only. JSONL carries its own `kind`.

JSONL: one event per line, `{"session": "<any string>", "kind": "typed_line"|"shell_c"|"exec", "text": "...",
"ts"?: RFC 3339, "cause_seq"?: int, "is_shell"?: bool, "uid"?: int, "user"?: "<name>"}`. `seq` is the event's
position in its session (0, 1, ...), shared by all kinds. `cause_seq` is allowed on `shell_c` and `exec`, `is_shell`
on `exec` only.
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pyarrow.dataset as ds

KINDS = ("typed_line", "shell_c", "exec")
ROW_KINDS = ("typed_line", "shell_c", "label")  # `label` derives the kind from the labels: circular, dev demos only
DEFAULT_UID = 1000
DEFAULT_USER = "replay"


class InputError(Exception):
    """A bad input file; the message names a position and never quotes text."""


@dataclass
class ReplayEvent:
    seq: int
    kind: str
    text: str
    ts: datetime | None = None
    cause_seq: int | None = None
    is_shell: bool | None = None


@dataclass
class ReplaySession:
    key: str  # what the session id is derived from: `source/trajectory_id`, or `jsonl/<session>`
    events: list[ReplayEvent] = field(default_factory=list)
    uid: int = DEFAULT_UID
    user: str = DEFAULT_USER
    agent: bool = False  # the label of the session; only `--tty label` lets it reach `has_tty`


def kind_of_row(author: str | None, harness: str | None) -> str:
    return "shell_c" if author == "ai" or harness else "typed_line"


def _entered(extra: str | None) -> bool:
    """False for keystrokes that never ran (`extra.entered == false`)."""
    if not extra:
        return True
    try:
        value = json.loads(extra)
    except ValueError:
        return True
    return not (isinstance(value, dict) and value.get("entered") is False)


def read_parquet(
    path: Path,
    *,
    source: str | None = None,
    trajectory_id: str | None = None,
    limit: int | None = None,
    include_unentered: bool = False,
    kind: str = "typed_line",
) -> list[ReplaySession]:
    if kind not in ROW_KINDS:
        raise InputError(f"kind must be one of {', '.join(ROW_KINDS)}")
    dataset = ds.dataset(path, format="parquet")
    names = set(dataset.schema.names)
    missing = {"source", "trajectory_id", "step", "command", "author"} - names
    if missing:
        raise InputError(f"not a raw table: missing columns {sorted(missing)}")
    expression = None
    for column, value in (("source", source), ("trajectory_id", trajectory_id)):
        if value is not None:
            clause = ds.field(column) == value
            expression = clause if expression is None else expression & clause
    if limit is not None:
        # The first `limit` distinct sessions in file order; read only the two id columns to find them.
        keys: dict[tuple[str, str], None] = {}
        for batch in dataset.scanner(columns=["source", "trajectory_id"], filter=expression).to_batches():
            for pair in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), strict=True):
                keys.setdefault(pair, None)
            if len(keys) >= limit:
                break
        chosen = list(keys)[:limit]
        if not chosen:
            return []
        wanted = ds.field("trajectory_id").isin(sorted({t for _, t in chosen}))
        expression = wanted if expression is None else expression & wanted
    else:
        chosen = None
    columns = ["source", "trajectory_id", "step", "command", "author"]
    columns += [name for name in ("harness", "extra") if name in names]
    table = dataset.to_table(columns=columns, filter=expression)
    chosen_set = set(chosen) if chosen is not None else None
    rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in table.to_pylist():
        pair = (row["source"], row["trajectory_id"])
        if chosen_set is not None and pair not in chosen_set:
            continue
        if not include_unentered and not _entered(row.get("extra")):
            continue
        rows.setdefault(pair, []).append(row)
    sessions = []
    for (src, tid), group in rows.items():
        group.sort(key=lambda r: r["step"])
        steps = [r["step"] for r in group]
        ordered = all(a < b for a, b in zip(steps, steps[1:], strict=False))  # seq must strictly increase
        session = ReplaySession(key=f"{src}/{tid}")
        for index, row in enumerate(group):
            if not isinstance(row["command"], str) or not row["command"].strip():
                continue
            seq = row["step"] if ordered else index
            labelled = kind_of_row(row["author"], row.get("harness"))
            session.agent = session.agent or labelled == "shell_c"
            session.events.append(ReplayEvent(seq=seq, kind=labelled if kind == "label" else kind, text=row["command"]))
        if session.events:
            sessions.append(session)
    return sessions


def _jsonl_events(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open(encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    record = json.loads(line)
                except ValueError:
                    raise InputError(f"line {number}: not valid JSON") from None
                if not isinstance(record, dict):
                    raise InputError(f"line {number}: not a JSON object")
                yield number, record


def read_jsonl(path: Path, *, limit: int | None = None) -> list[ReplaySession]:
    sessions: dict[str, ReplaySession] = {}
    for number, record in _jsonl_events(path):
        name, kind, text = record.get("session"), record.get("kind"), record.get("text")
        if not isinstance(name, str) or not name:
            raise InputError(f"line {number}: 'session' must be a non-empty string")
        if kind not in KINDS:
            raise InputError(f"line {number}: 'kind' must be one of {', '.join(KINDS)}")
        if not isinstance(text, str):
            raise InputError(f"line {number}: 'text' must be a string")
        cause, is_shell = record.get("cause_seq"), record.get("is_shell")
        if cause is not None and (not isinstance(cause, int) or isinstance(cause, bool) or cause < 0):
            raise InputError(f"line {number}: 'cause_seq' must be a non-negative integer")
        if cause is not None and kind == "typed_line":
            raise InputError(f"line {number}: 'cause_seq' is not allowed on a typed_line")
        if is_shell is not None and (not isinstance(is_shell, bool) or kind != "exec"):
            raise InputError(f"line {number}: 'is_shell' must be a boolean and only goes on an exec")
        ts = None
        if record.get("ts") is not None:
            try:
                ts = datetime.fromisoformat(record["ts"])
            except (TypeError, ValueError):
                raise InputError(f"line {number}: 'ts' must be an RFC 3339 timestamp") from None
            if ts.tzinfo is None:
                raise InputError(f"line {number}: 'ts' needs a timezone")
        if name not in sessions:
            if limit is not None and len(sessions) >= limit:
                continue
            session = sessions[name] = ReplaySession(key=f"jsonl/{name}")
            uid, user = record.get("uid"), record.get("user")
            if isinstance(uid, int) and not isinstance(uid, bool) and 0 <= uid < 2**32:
                session.uid = uid
            if isinstance(user, str) and user:
                session.user = user
        session = sessions[name]
        seq = len(session.events)
        if cause is not None and cause >= seq:
            raise InputError(f"line {number}: 'cause_seq' must name an earlier event of the session")
        session.events.append(ReplayEvent(seq=seq, kind=kind, text=text, ts=ts, cause_seq=cause, is_shell=is_shell))
        session.agent = session.agent or kind == "shell_c"
    return list(sessions.values())


def read_sessions(
    path: Path,
    *,
    source: str | None = None,
    trajectory_id: str | None = None,
    limit: int | None = None,
    include_unentered: bool = False,
    kind: str = "typed_line",
) -> list[ReplaySession]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return read_parquet(
            path,
            source=source,
            trajectory_id=trajectory_id,
            limit=limit,
            include_unentered=include_unentered,
            kind=kind,
        )
    if suffix in (".jsonl", ".ndjson"):
        if source is not None or trajectory_id is not None:
            raise InputError("--source and --trajectory-id apply to parquet input only")
        return read_jsonl(path, limit=limit)
    raise InputError("the input must be a .parquet or .jsonl file")
