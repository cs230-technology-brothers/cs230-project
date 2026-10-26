"""capture_proto v1 decoder against the Go golden fixtures (sensor/testdata/proto)."""

import json
import struct
from pathlib import Path

import pytest

from rogue_sensor import capture_proto as cp

FIXTURES = Path(__file__).resolve().parents[2] / "sensor" / "testdata" / "proto"
SINGLE = ["hello", "ack", "exec", "exec_truncated", "exit", "line", "boundary", "stats", "heartbeat"]


@pytest.mark.parametrize("name", SINGLE)
def test_fixture_decodes_and_reencodes(name: str) -> None:
    raw = (FIXTURES / f"{name}.bin").read_bytes()
    expected = json.loads((FIXTURES / f"{name}.json").read_text())
    [rec] = cp.decode_stream(raw)
    rendered = cp.render(rec)
    assert rendered == expected
    assert list(rendered) == list(expected)  # same key order
    assert cp.encode_frame(rec) == raw


def test_mixed_stream_in_chunks() -> None:
    raw = (FIXTURES / "mixed.bin").read_bytes()
    expected = [json.loads(line) for line in (FIXTURES / "mixed.jsonl").read_text().splitlines()]
    reader = cp.FrameReader()
    records = []
    for at in range(0, len(raw), 977):
        records += reader.feed(raw[at : at + 977])
    assert reader.pending == 0
    assert [cp.render(r) for r in records] == expected


def test_ack_frame_matches_fixture() -> None:
    assert (FIXTURES / "ack.bin").read_bytes() == cp.ACK_FRAME


def test_truncated_argv_keeps_partial_last_argument() -> None:
    assert cp.split_argv(b"bash\0-c\0ec") == ["bash", "-c", "ec"]
    assert cp.split_argv(b"a\0\0b\0") == ["a", "", "b"]
    assert cp.split_argv(b"") == []


def test_invalid_utf8_is_lossless_and_renders_replacement() -> None:
    body = struct.pack("<3Q3I", 1, 2, 3, 4, 4, 1) + struct.pack("<I", 3) + b"a\xffb"
    [decoded] = cp.decode_stream(cp.HEADER.pack(len(body), 5, 0) + body)
    assert cp.encode_body(decoded) == body
    assert cp.render(decoded)["text"] == "a\ufffdb"


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (cp.HEADER.pack(cp.MAX_BODY + 1, 3, 0), "exceeds"),
        (cp.HEADER.pack(0, 3, 1), "reserved"),
        (cp.HEADER.pack(4, 8, 0) + b"\0" * 4, "shorter"),
        (cp.HEADER.pack(17, 8, 0) + b"\0" * 17, "trailing"),
        (cp.HEADER.pack(8, 2, 0) + b"XXXX\x01\0\0\0", "magic"),
    ],
)
def test_malformed_frames_are_rejected(frame: bytes, message: str) -> None:
    with pytest.raises(cp.ProtocolError, match=message):
        cp.decode_stream(frame)


def test_oversize_blob_is_rejected() -> None:
    body = struct.pack("<3Q3I", 1, 2, 3, 4, 4, 0) + struct.pack("<I", cp.MAX_LINE + 1) + b"a" * (cp.MAX_LINE + 1)
    with pytest.raises(cp.ProtocolError, match="exceeds"):
        cp.decode_stream(cp.HEADER.pack(len(body), 5, 0) + body)


def test_unknown_type_is_skipped() -> None:
    hb = (FIXTURES / "heartbeat.bin").read_bytes()
    records = cp.decode_stream(cp.HEADER.pack(3, 99, 0) + b"xyz" + hb)
    assert records[0] == {"type": "type99", "len": 3}
    assert records[1]["type"] == "heartbeat"
