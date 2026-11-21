"""The capture-path heuristic, computed at read time in the api from the context tables and `exec` events.

The worker's database role cannot read those tables, and nothing here feeds a score. It is reported as its own
baseline (architecture.md sections 5 and 6, ADR 0006).
"""

from collections import defaultdict
from collections.abc import Collection, Iterable
from typing import Any

from sqlalchemy import Connection, text

from rogue_server.api.shared import Heuristic

HARNESS_NAMES = ("aider", "amp", "claude", "codex", "crush", "cursor-agent", "gemini", "goose", "opencode")
# Parents that say nothing: logins, shells, multiplexers and init.
COMMON_PARENTS = frozenset(
    {"sshd", "bash", "sh", "dash", "zsh", "fish", "login", "su", "sudo", "tmux", "tmux: server", "screen", "systemd"}
    | {"init", "containerd-shim", "cron", "crond", "systemd-logind"}
)
MAX_PARENTS = 3
MAX_COMM = 64
HARNESS_PATTERN = "(?:^|/)(" + "|".join(HARNESS_NAMES) + ")(?: |$)"


def heuristic(
    has_tty: bool | None,
    anchor_comm: str | None,
    parent_comms: Collection[str],
    comms: Collection[str],
    exec_names: Collection[str],
) -> Heuristic:
    harness = sorted({n for n in (*comms, *parent_comms, *exec_names, anchor_comm or "") if n in HARNESS_NAMES})
    parents = sorted(p[:MAX_COMM] for p in parent_comms if p and p not in COMMON_PARENTS and p not in HARNESS_NAMES)
    parents = parents[:MAX_PARENTS]
    no_tty = None if has_tty is None else not has_tty
    parts = []
    if no_tty:
        parts.append("no TTY")
    if harness:
        parts.append("harness " + ", ".join(harness))
    if parents and (no_tty or harness):
        parts.append("parent " + ", ".join(parents))
    return Heuristic(
        flagged=bool(no_tty) or bool(harness),
        summary=" · ".join(parts) or None,
        no_tty=no_tty,
        anchor_comm=anchor_comm[:MAX_COMM] if anchor_comm else None,
        parent_comms=parents,
        harness_names=harness,
    )


def for_sessions(conn: Connection, pks: Iterable[int]) -> dict[int, Heuristic]:
    ids = sorted(set(pks))
    if not ids:
        return {}
    contexts: dict[int, dict[str, Any]] = {
        r.session_pk: r.context
        for r in conn.execute(
            text("SELECT session_pk, context FROM session_context WHERE session_pk = ANY(:pks)"), {"pks": ids}
        )
    }
    comms: dict[int, set[str]] = defaultdict(set)
    parents: dict[int, set[str]] = defaultdict(set)
    for r in conn.execute(
        text(
            "SELECT DISTINCT e.session_pk, ec.context ->> 'comm' AS comm, ec.context ->> 'parent_comm' AS parent"
            " FROM events e JOIN event_context ec ON ec.event_id = e.id WHERE e.session_pk = ANY(:pks)"
        ),
        {"pks": ids},
    ):
        if r.comm:
            comms[r.session_pk].add(r.comm)
        if r.parent:
            parents[r.session_pk].add(r.parent)
    names: dict[int, set[str]] = defaultdict(set)
    for r in conn.execute(
        text(
            "SELECT DISTINCT session_pk, substring(text FROM CAST(:pattern AS text)) AS name FROM events"
            " WHERE session_pk = ANY(:pks) AND kind = 'exec' AND text ~ CAST(:pattern AS text)"
        ),
        {"pks": ids, "pattern": HARNESS_PATTERN},
    ):
        names[r.session_pk].add(r.name)
    out = {}
    for pk in ids:
        context = contexts.get(pk, {})
        tty, anchor = context.get("has_tty"), context.get("anchor_comm")
        out[pk] = heuristic(
            tty if isinstance(tty, bool) else None,
            anchor if isinstance(anchor, str) else None,
            parents[pk],
            comms[pk],
            names[pk],
        )
    return out
