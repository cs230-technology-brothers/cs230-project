"""The replay client's input mapping, batching and redaction (no network, no server)."""

import gzip
import hashlib
import hmac
import json
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rogue_data.scrub import scrub as real_scrub
from rogue_sensor.build import SCRUB_SLACK, Builder, Limits, encode, name_hmac, prepare_text, session_id
from rogue_sensor.inputs import InputError, ReplayEvent, ReplaySession, kind_of_row, read_sessions

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "replay_sessions.jsonl"
HOST = str(uuid.UUID(int=7))
NOW = datetime(2026, 10, 25, 12, 0, tzinfo=UTC)
FAKE_KEY = "AKIAIOSFODNN7EXAMPLE"


def rows_parquet(path: Path, rows: list[dict[str, Any]]) -> Path:
    columns = ["source", "trajectory_id", "step", "command", "author", "harness", "extra"]
    table = pa.table({name: [row.get(name) for row in rows] for name in columns})
    pq.write_table(table, path)
    return path


def row(source: str, tid: str, step: int, command: str, author: str, **extra: Any) -> dict[str, Any]:
    return {"source": source, "trajectory_id": tid, "step": step, "command": command, "author": author, **extra}


def builder(limits: Limits | None = None, spacing: float = 1.0, tty: str = "true") -> Builder:
    return Builder(
        host_id=HOST,
        sensor_version="0.1.0",
        scrubber_version="v",
        scrub=real_scrub,
        hmac_key="k" * 40,
        limits=limits or Limits(),
        now=NOW,
        spacing=spacing,
        tty=tty,
    )


def test_jsonl_events_get_their_position_as_seq_and_keep_kind_cause_and_user() -> None:
    sessions = {s.key: s for s in read_sessions(FIXTURE)}
    assert set(sessions) == {"jsonl/human-a", "jsonl/agent-a", "jsonl/nested-a"}
    nested = sessions["jsonl/nested-a"].events
    assert [(e.seq, e.kind, e.cause_seq, e.is_shell) for e in nested] == [
        (0, "typed_line", None, None),
        (1, "exec", 0, True),
        (2, "shell_c", 1, None),
        (3, "exec", 2, False),
    ]
    human = sessions["jsonl/human-a"]
    assert (human.uid, human.user, human.agent) == (1001, "alice", False)
    assert sessions["jsonl/agent-a"].agent is True
    assert sessions["jsonl/agent-a"].uid == 1000


def test_jsonl_limit_keeps_the_first_sessions() -> None:
    assert [s.key for s in read_sessions(FIXTURE, limit=2)] == ["jsonl/human-a", "jsonl/agent-a"]


@pytest.mark.parametrize(
    ("line", "needle"),
    [
        ('{"session": "a", "kind": "nope", "text": "SECRETTEXT"}', "line 1: 'kind'"),
        ('{"session": "", "kind": "exec", "text": "SECRETTEXT"}', "line 1: 'session'"),
        ('{"session": "a", "kind": "exec", "text": 5}', "line 1: 'text'"),
        ('{"session": "a", "kind": "typed_line", "text": "SECRETTEXT", "cause_seq": 0}', "cause_seq"),
        ('{"session": "a", "kind": "shell_c", "text": "SECRETTEXT", "cause_seq": 0}', "earlier event"),
        ('{"session": "a", "kind": "shell_c", "text": "SECRETTEXT", "is_shell": true}', "is_shell"),
        ('{"session": "a", "kind": "exec", "text": "SECRETTEXT", "ts": "2026-10-25T12:00:00"}', "timezone"),
        ("SECRETTEXT not json", "line 1: not valid JSON"),
    ],
)
def test_jsonl_errors_name_the_line_and_never_quote_the_text(tmp_path: Path, line: str, needle: str) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(line + "\n")
    with pytest.raises(InputError) as error:
        read_sessions(path)
    assert needle in str(error.value)
    assert "SECRETTEXT" not in str(error.value)


def test_the_kind_rule_is_shell_c_for_ai_authors_and_harness_rows() -> None:
    assert kind_of_row("ai", None) == "shell_c"
    assert kind_of_row("human", "terminus-2") == "shell_c"
    assert kind_of_row("unknown", "openhands") == "shell_c"
    assert kind_of_row("human", None) == "typed_line"
    assert kind_of_row("unknown", None) == "typed_line"
    assert kind_of_row("human", "") == "typed_line"


def test_parquet_rows_map_to_ordered_events_with_seq_from_step(tmp_path: Path) -> None:
    path = rows_parquet(
        tmp_path / "raw.parquet",
        [
            row("src1", "t1", 2, "pwd", "human"),
            row("src1", "t1", 0, "ls", "human"),
            row("src1", "t1", 5, "whoami", "human"),
            row("src2", "t9", 0, "echo hi", "ai", harness="h"),
            row("src2", "t9", 1, "never typed", "human", extra=json.dumps({"entered": False})),
            row("src2", "t9", 2, "   ", "human"),
        ],
    )
    sessions = {s.key: s for s in read_sessions(path)}
    assert [(e.seq, e.text, e.kind) for e in sessions["src1/t1"].events] == [
        (0, "ls", "typed_line"),
        (2, "pwd", "typed_line"),
        (5, "whoami", "typed_line"),
    ]
    assert [(e.seq, e.kind) for e in sessions["src2/t9"].events] == [(0, "typed_line")]
    kept = read_sessions(path, include_unentered=True)
    assert len([s for s in kept if s.key == "src2/t9"][0].events) == 2


def test_duplicate_steps_fall_back_to_the_row_order(tmp_path: Path) -> None:
    path = rows_parquet(tmp_path / "raw.parquet", [row("s", "t", 1, "a", "human"), row("s", "t", 1, "b", "human")])
    [session] = read_sessions(path)
    assert [(e.seq, e.text) for e in session.events] == [(0, "a"), (1, "b")]


def test_parquet_filters_and_limit(tmp_path: Path) -> None:
    path = rows_parquet(
        tmp_path / "raw.parquet",
        [
            row(s, t, i, f"cmd{i}", "human")
            for s, t in [("a", "1"), ("a", "2"), ("b", "1"), ("b", "3")]
            for i in range(2)
        ],
    )
    assert {s.key for s in read_sessions(path, source="b")} == {"b/1", "b/3"}
    assert [s.key for s in read_sessions(path, source="a", trajectory_id="2")] == ["a/2"]
    assert [s.key for s in read_sessions(path, limit=3)] == ["a/1", "a/2", "b/1"]
    assert read_sessions(path, source="nope") == []


def test_a_parquet_without_the_raw_columns_is_refused(tmp_path: Path) -> None:
    pq.write_table(pa.table({"x": [1]}), tmp_path / "x.parquet")
    with pytest.raises(InputError, match="missing columns"):
        read_sessions(tmp_path / "x.parquet")
    with pytest.raises(InputError, match="parquet or .jsonl"):
        read_sessions(tmp_path / "x.csv")
    with pytest.raises(InputError, match="parquet input only"):
        read_sessions(FIXTURE, source="a")


def test_session_ids_are_deterministic_uuid5_over_the_host() -> None:
    one = session_id(HOST, "src/t1")
    assert one == session_id(HOST, "src/t1")
    assert one == str(uuid.uuid5(uuid.UUID(HOST), "replay:src/t1:0"))
    assert one != session_id(HOST, "src/t2")
    assert one != session_id(str(uuid.UUID(int=8)), "src/t1")


def test_name_hmac_is_the_first_16_hex_of_hmac_sha256() -> None:
    expected = hmac.new(b"key-key", b"alice", hashlib.sha256).hexdigest()[:16]
    assert name_hmac("key-key", "alice") == expected
    assert len(expected) == 16


def test_text_is_scrubbed_and_the_redaction_counts_filled() -> None:
    text, redactions, truncated = prepare_text(f"export K={FAKE_KEY} && echo {FAKE_KEY}", real_scrub, 1000)
    assert FAKE_KEY not in text
    assert text.count("<REDACTED:aws_access_key>") == 2
    assert (redactions, truncated) == ({"aws_access_key": 2}, False)


def test_long_text_is_cut_at_whitespace_and_marked_truncated() -> None:
    raw = "word " * 100
    text, _, truncated = prepare_text(raw, real_scrub, 22)
    assert truncated is True
    assert text == "word word word word"
    assert len(text.encode()) <= 22


def test_text_is_scrubbed_before_it_is_cut_so_a_cut_cannot_leave_a_secret_fragment() -> None:
    raw = f"KEY={FAKE_KEY}"
    text, redactions, truncated = prepare_text(raw, real_scrub, 14)
    assert truncated is True
    assert "AKIA" not in text  # cutting first would have left `AKIAIOSFOD`, which no pattern matches
    assert redactions == {"aws_access_key": 1}
    assert len(text.encode()) <= 14


def test_text_that_grows_when_scrubbed_is_cut_again() -> None:
    raw = "x=" + "AKIAIOSFODNN7EXAMPLE " * 5
    text, redactions, truncated = prepare_text(raw, real_scrub, 60)
    assert len(text.encode()) <= 60
    assert truncated is True
    assert FAKE_KEY not in text
    assert redactions


def test_the_scrubber_sees_a_bounded_window_past_the_limit() -> None:
    seen: list[int] = []

    def scrub(text: str) -> tuple[str, Counter[str]]:
        seen.append(len(text))
        return real_scrub(text)

    text, redactions, truncated = prepare_text(f"KEY={FAKE_KEY} " + "w " * 100_000, scrub, 14)
    assert seen == [14 + SCRUB_SLACK]
    assert truncated is True and "AKIA" not in text and redactions == {"aws_access_key": 1}


def test_a_secret_fragment_at_the_window_end_is_never_shipped() -> None:
    # a scrubber that shrinks the text by more than the slack pulls the window's end under the limit
    pad = "Z" * (SCRUB_SLACK + 76)
    raw = pad + " echo " + FAKE_KEY + " tail"  # the window ends two characters before the key does

    def shrinking(text: str) -> tuple[str, Counter[str]]:
        return real_scrub(text.replace(pad, ""))

    text, _, truncated = prepare_text(raw, shrinking, 100)
    assert truncated is True
    assert "AKIA" not in text
    assert text == " echo"


def test_nul_is_dropped_and_lone_surrogates_become_the_replacement_character() -> None:
    text, _, _ = prepare_text("a\x00b\ud800c", real_scrub, 100)
    assert text == "ab\ufffdc"
    text.encode("utf-8")  # encodes cleanly


def test_a_batch_holds_the_event_and_session_limits_and_every_event_once() -> None:
    sessions = [
        ReplaySession(
            key=f"s/{i}", events=[ReplayEvent(seq=n, kind="typed_line", text=f"cmd {i} {n}") for n in range(7)]
        )
        for i in range(5)
    ]
    batches = list(builder(Limits(max_events=10, max_sessions=2)).batches(sessions))
    assert len(batches) >= 4
    seen: Counter[tuple[str, int]] = Counter()
    for batch in batches:
        assert sum(len(s["events"]) for s in batch["sessions"]) <= 10
        assert len(batch["sessions"]) <= 2
        assert len({s["session_id"] for s in batch["sessions"]}) == len(batch["sessions"])
        for chunk in batch["sessions"]:
            seqs = [e["seq"] for e in chunk["events"]]
            assert seqs == sorted(seqs)
            seen.update((chunk["session_id"], seq) for seq in seqs)
    assert len(seen) == 35 and set(seen.values()) == {1}
    assert len({b["batch_id"] for b in batches}) == len(batches)


def test_only_the_last_chunk_of_a_split_session_is_closed() -> None:
    session = ReplaySession(key="s/1", events=[ReplayEvent(seq=n, kind="typed_line", text=f"c{n}") for n in range(5)])
    batches = list(builder(Limits(max_events=2)).batches([session]))
    chunks = [chunk for batch in batches for chunk in batch["sessions"]]
    assert [len(c["events"]) for c in chunks] == [2, 2, 1]
    assert ["ended_at" in c for c in chunks] == [False, False, True]
    assert chunks[-1]["end_reason"] == "exit"
    assert len({c["session_id"] for c in chunks}) == 1


def test_bodies_stay_under_the_byte_limit() -> None:
    session = ReplaySession(
        key="s/1", events=[ReplayEvent(seq=n, kind="typed_line", text="y" * 400) for n in range(60)]
    )
    limits = Limits(max_body_bytes=8192, max_inflated_bytes=8192)
    batches = list(builder(limits).batches([session]))
    assert len(batches) > 3
    for batch in batches:
        assert len(json.dumps(batch)) <= 8192
        assert len(encode(batch)) <= 8192


def test_timestamps_are_spaced_in_the_past_and_increase_with_pace_zero() -> None:
    session = ReplaySession(key="s/1", events=[ReplayEvent(seq=n, kind="typed_line", text="ls") for n in range(4)])
    [batch] = builder(spacing=1.0).batches([session])
    stamps = [datetime.fromisoformat(e["ts"]) for e in batch["sessions"][0]["events"]]
    assert all(a < b for a, b in zip(stamps, stamps[1:], strict=False))
    assert stamps[-1] < NOW
    assert (stamps[1] - stamps[0]).total_seconds() == 1.0
    assert batch["sessions"][0]["started_at"] == batch["sessions"][0]["events"][0]["ts"]


def test_replay_context_follows_the_label_only_when_asked_and_user_comes_from_the_session() -> None:
    sessions = read_sessions(FIXTURE)
    [batch] = builder(tty="label").batches(sessions)
    human, agent, nested = batch["sessions"]
    assert human["user"] == {"uid": 1001, "name_hmac": name_hmac("k" * 40, "alice")}
    assert agent["user"]["uid"] == 1000
    assert human["context"] == {"has_tty": True, "anchor_comm": "replay"}
    assert agent["context"] == nested["context"] == {"has_tty": False, "anchor_comm": "replay"}
    assert all(e["context"]["has_tty"] for e in human["events"])
    assert not any(e["context"]["has_tty"] for e in agent["events"])


def test_redactions_and_cause_reach_the_payload_and_the_secret_does_not() -> None:
    sessions = read_sessions(FIXTURE)
    b = builder()
    [batch] = b.batches(sessions)
    body = gzip.decompress(encode(batch)).decode()
    assert FAKE_KEY not in body
    assert "correcthorsebattery" not in body
    events = [e for s in batch["sessions"] for e in s["events"]]
    assert any(e["redactions"].get("aws_access_key") == 1 for e in events)
    assert any(e["redactions"].get("password_flag") for e in events)
    assert any(e["redactions"].get("bearer_token") for e in events)
    assert b.redacted == 3
    exec_events = [e for e in events if e["kind"] == "exec"]
    assert [e["cause"] for e in exec_events] == [{"seq": 0}, {"seq": 2}]
    assert [e["is_shell"] for e in exec_events] == [True, False]


def test_encode_is_deterministic() -> None:
    [batch] = builder().batches(read_sessions(FIXTURE))
    assert encode(batch) == encode(batch)
    assert json.loads(gzip.decompress(encode(batch)))["batch_id"] == batch["batch_id"]


def label_rows(tmp_path: Path) -> Path:
    return rows_parquet(
        tmp_path / "raw.parquet",
        [
            row("s", "h", 0, "ls", "human"),
            row("s", "a", 0, "echo hi", "ai"),
            row("s", "a", 1, "pwd", "ai"),
            row("s", "x", 0, "id", "unknown", harness="openhands"),
        ],
    )


def kinds_and_tty(sessions: list[ReplaySession], tty: str) -> dict[str, tuple[set[str], set[bool]]]:
    [batch] = builder(tty=tty).batches(sessions)
    return {
        s["session_id"]: ({e["kind"] for e in s["events"]}, {e["context"]["has_tty"] for e in s["events"]})
        for s in batch["sessions"]
    }


def test_replay_defaults_do_not_depend_on_the_labels(tmp_path: Path) -> None:
    path = label_rows(tmp_path)
    for result in kinds_and_tty(read_sessions(path), "true").values():
        assert result == ({"typed_line"}, {True})


def test_a_parquet_replay_can_force_one_kind_and_tty_for_every_row(tmp_path: Path) -> None:
    path = label_rows(tmp_path)
    for result in kinds_and_tty(read_sessions(path, kind="shell_c"), "false").values():
        assert result == ({"shell_c"}, {False})


def test_label_mode_is_the_explicit_opt_in_that_derives_from_the_labels(tmp_path: Path) -> None:
    path = label_rows(tmp_path)
    sessions = {s.key: s for s in read_sessions(path, kind="label")}
    assert [e.kind for e in sessions["s/h"].events] == ["typed_line"]
    assert [e.kind for e in sessions["s/a"].events] == ["shell_c", "shell_c"]
    assert [e.kind for e in sessions["s/x"].events] == ["shell_c"]
    got = kinds_and_tty(list(sessions.values()), "label")
    assert sorted(min(tty) for _, tty in got.values() if len(tty) == 1) == [False, False, True]


def test_the_label_does_not_reach_has_tty_unless_tty_is_label(tmp_path: Path) -> None:
    sessions = read_sessions(label_rows(tmp_path), kind="label")
    assert all(tty == {True} for _, tty in kinds_and_tty(sessions, "true").values())


def test_an_unknown_kind_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InputError):
        read_sessions(label_rows(tmp_path), kind="bogus")
