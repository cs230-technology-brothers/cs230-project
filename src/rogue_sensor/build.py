"""From recorded sessions to ingest batches: redact on the client, synthesize timestamps and the replay context, pack
under the server's limits (architecture.md section 4). Bodies are gzip, byte-identical on every retry.
"""

from __future__ import annotations

import gzip
import hashlib
import hmac
import json
import re
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # inputs needs pyarrow, which the agent does not install
    from rogue_sensor.inputs import ReplayEvent, ReplaySession

MAX_REDACTION_COUNT = 4096
ENVELOPE_SLACK = 2048  # bytes kept free for the batch envelope
SCRUB_SLACK = 4096  # characters past the text limit that still go through the scrubber
SURROGATES = re.compile("[\ud800-\udfff]")
# The server refuses a whole batch whose `started_at` or event `ts` is more than a day ahead of its clock
# (architecture.md section 4); times are capped an hour short of that, for clock drift between the check and the send.
MAX_FUTURE = timedelta(days=1)
FUTURE_MARGIN = timedelta(hours=1)


@dataclass(frozen=True)
class Limits:
    max_body_bytes: int = 1024 * 1024
    max_inflated_bytes: int = 4 * 1024 * 1024
    max_events: int = 1000
    max_sessions: int = 100
    max_text_bytes: int = 16 * 1024
    max_context_bytes: int = 256

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Limits:
        raw = config.get("limits", {})
        known = cls.__dataclass_fields__
        return cls(**{name: value for name, value in raw.items() if name in known and isinstance(value, int)})


def name_hmac(key: str, name: str) -> str:
    """First 16 hex chars of HMAC-SHA256(deployment key, user name) (section 4)."""
    return hmac.new(key.encode(), name.encode(), hashlib.sha256).hexdigest()[:16]


def session_id(host_id: str, key: str) -> str:
    """uuid5 over the host id, as section 3, with a replay name in place of `boot_id:anchor:start:segment`."""
    return str(uuid.uuid5(uuid.UUID(host_id), f"replay:{key}:0"))


def iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _cut(text: str, limit: int) -> str:
    """At most `limit` UTF-8 bytes, cut at the last whitespace when there is one."""
    head = text.encode("utf-8")[:limit].decode("utf-8", errors="ignore")
    cut = max(head.rfind(" "), head.rfind("\n"), head.rfind("\t"))
    return head[:cut] if cut > 0 else head


def _drop_last_token(text: str) -> str:
    return text[: max(text.rfind(" "), text.rfind("\n"), text.rfind("\t"), 0)]


def prepare_text(
    raw: str, scrub: Callable[[str], tuple[str, Counter[str]]], max_bytes: int, *, cut_upstream: bool = False
) -> tuple[str, dict[str, int], bool]:
    """(redacted text, redactions, truncated). Bound, scrub, then cut (ADR 0003): the scrubber sees the first
    `max_bytes + SCRUB_SLACK` characters, so a secret that straddles the limit is still matched whole and the cut
    falls on redacted text. When that window cut the text, its last token (perhaps a secret fragment that no longer
    matches) is dropped. `cut_upstream` says `raw` was already cut before it got here (the kernel's argv or line
    bound, the agent's exec argv budget): its last token goes before scrubbing, for the same reason. NULs are dropped
    and lone surrogates become U+FFFD."""
    text = SURROGATES.sub("\ufffd", raw.replace("\x00", ""))
    if cut_upstream:
        text = _drop_last_token(text)
    window = text[: max_bytes + SCRUB_SLACK]
    windowed = len(window) < len(text)
    text, found = scrub(window)
    if windowed:
        text = _drop_last_token(text)
    truncated = cut_upstream or windowed or len(text.encode("utf-8")) > max_bytes
    if len(text.encode("utf-8")) > max_bytes:
        text = _cut(text, max_bytes)
    return text, {kind: min(count, MAX_REDACTION_COUNT) for kind, count in found.items() if count > 0}, truncated


class Builder:
    def __init__(
        self,
        *,
        host_id: str,
        sensor_version: str,
        scrubber_version: str,
        scrub: Callable[[str], tuple[str, Counter[str]]],
        hmac_key: str,
        limits: Limits,
        now: datetime,
        spacing: float,
        tty: str = "true",
    ) -> None:
        self.host_id = host_id
        self.sensor_version = sensor_version
        self.scrubber_version = scrubber_version
        self.scrub = scrub
        self.hmac_key = hmac_key
        self.limits = limits
        self.now = now
        self.spacing = spacing
        self.tty = tty
        self.redacted = 0  # events that had at least one redaction, for the summary

    def has_tty(self, session: ReplaySession) -> bool:
        """`true`/`false` are fixed; `label` follows the session's label (circular: dev demos only)."""
        return {"true": True, "false": False}.get(self.tty, not session.agent)

    def _event(self, session: ReplaySession, event: ReplayEvent, ts: datetime, index: int) -> dict[str, Any]:
        text, redactions, truncated = prepare_text(event.text, self.scrub, self.limits.max_text_bytes)
        if redactions:
            self.redacted += 1
        out: dict[str, Any] = {
            "seq": event.seq,
            "ts": iso(ts),
            "kind": event.kind,
            "text": text,
            "redactions": redactions,
            "truncated": truncated,
            # Replay context: never scored, never in the model input.
            "context": {
                "pid": 20000 + index,
                "ppid": 1,
                "comm": "sh" if event.kind == "shell_c" else "bash",
                "parent_comm": "replay",
                "has_tty": self.has_tty(session),
            },
        }
        if event.cause_seq is not None:
            out["cause"] = {"seq": event.cause_seq}
        if event.is_shell is not None:
            out["is_shell"] = event.is_shell
        return out

    def batches(self, sessions: Sequence[ReplaySession]) -> Iterator[dict[str, Any]]:
        """Batch dicts, each under the event, session and size limits. A session may span several batches; its
        later chunks repeat the session header, which the server upserts."""
        budget = min(self.limits.max_body_bytes, self.limits.max_inflated_bytes) - ENVELOPE_SLACK
        sessions_in: list[dict[str, Any]] = []
        events_in = size = 0

        def flush() -> dict[str, Any]:
            nonlocal sessions_in, events_in, size
            body = self._batch(sessions_in)
            sessions_in, events_in, size = [], 0, 0
            return body

        for index, session in enumerate(sessions):
            count = len(session.events)
            start = self.now - timedelta(seconds=self.spacing * (count + 1))
            header: dict[str, Any] = {
                "session_id": session_id(self.host_id, session.key),
                "user": {"uid": session.uid, "name_hmac": name_hmac(self.hmac_key, session.user)},
                "context": {"has_tty": self.has_tty(session), "anchor_comm": "replay"},
            }
            started = session.events[0].ts or start + timedelta(seconds=self.spacing)
            chunk: dict[str, Any] | None = None
            for position, event in enumerate(session.events):
                ts = event.ts or start + timedelta(seconds=self.spacing * (position + 1))
                built = self._event(session, event, ts, index)
                cost = len(json.dumps(built))
                header_cost = len(json.dumps(header)) + 120
                new_session = chunk is None
                over = (
                    events_in + 1 > self.limits.max_events
                    or (new_session and len(sessions_in) + 1 > self.limits.max_sessions)
                    or size + cost + (header_cost if new_session else 0) > budget
                )
                if over and sessions_in:
                    yield flush()
                    chunk, new_session = None, True
                if new_session:
                    chunk = {**header, "started_at": iso(started), "events": []}
                    sessions_in.append(chunk)
                    size += header_cost
                assert chunk is not None
                chunk["events"].append(built)
                events_in += 1
                size += cost
                if position == count - 1:
                    chunk["ended_at"], chunk["end_reason"] = built["ts"], "exit"
        if sessions_in:
            yield flush()

    def _batch(self, sessions: list[dict[str, Any]]) -> dict[str, Any]:
        return envelope(
            host_id=self.host_id,
            sensor_version=self.sensor_version,
            scrubber_version=self.scrubber_version,
            capture_stats={},
            sessions=sessions,
        )


def envelope(
    *,
    host_id: str,
    sensor_version: str,
    scrubber_version: str,
    capture_stats: dict[str, int],
    sessions: list[dict[str, Any]],
) -> dict[str, Any]:
    """A batch with a fresh id and `sent_at`."""
    return {
        "host_id": host_id,
        "batch_id": str(uuid.uuid4()),
        "sent_at": iso(datetime.now(UTC)),
        "sensor_version": sensor_version,
        "scrubber_version": scrubber_version,
        "capture_stats": capture_stats,
        "sessions": sessions,
    }


def future_ceiling(server_now: datetime) -> datetime:
    """The latest time a batch may carry: below the server's one-day bound, with `FUTURE_MARGIN` to spare."""
    return server_now + MAX_FUTURE - FUTURE_MARGIN


def clamp_future(sessions: list[dict[str, Any]], ceiling: datetime) -> int:
    """Cap every session and event time later than `ceiling` (a host clock far ahead of the server's), in place, so
    the server stores the batch instead of refusing it; the batch's own `sent_at` keeps the host clock, so the skew
    still shows on the host. Returns the number of times changed."""
    capped = iso(ceiling)
    changed = 0

    def cap(holder: dict[str, Any], name: str) -> None:
        nonlocal changed
        value = holder.get(name)
        if isinstance(value, str) and datetime.fromisoformat(value) > ceiling:
            holder[name] = capped
            changed += 1

    for session in sessions:
        cap(session, "started_at")
        cap(session, "ended_at")
        for event in session.get("events", []):
            cap(event, "ts")
    return changed


def encode(batch: dict[str, Any]) -> bytes:
    """The gzip body: deterministic (no mtime), so a stored copy is what every retry sends."""
    return gzip.compress(json.dumps(batch, separators=(",", ":")).encode("utf-8"), mtime=0)
