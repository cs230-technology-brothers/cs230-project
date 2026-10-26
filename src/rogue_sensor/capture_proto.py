"""capture_proto v1 (docs/design/capture-proto.md): the frames `rogue-capture` sends and the one `ack` the agent sends.

Records decode to plain dicts in the field order of the spec. Text (`str` fields, `argv`, `text`) is decoded with
`surrogateescape`, so it is lossless and re-encodes to the same bytes; `render` gives the JSON rendering of the golden
fixtures (invalid bytes become U+FFFD). Stdlib only.
"""

import re
import struct
from typing import Any

PROTO = 1
MAGIC = b"RGCP"
HEADER = struct.Struct("<IHH")
HEADER_SIZE = HEADER.size
MAX_BODY = 64 << 10
MAX_STRING = 4096
MAX_ARGV = 16384
MAX_LINE = 16384

TYPES = {1: "hello", 2: "ack", 3: "exec", 4: "exit", 5: "line", 6: "boundary", 7: "stats", 8: "heartbeat"}
TYPE_IDS = {name: number for number, name in TYPES.items()}

COUNTER_NAMES = {
    1: "exec_seen",
    2: "exec_in_scope",
    3: "exit_seen",
    4: "exit_in_scope",
    5: "line_seen",
    6: "line_in_scope",
    7: "boundary_seen",
    8: "boundary_in_scope",
    9: "open_exec_seen",
    10: "open_exec_in_scope",
    11: "exec_ring_drops",
    12: "line_ring_drops",
    13: "path_miss",
    14: "argv_truncated",
    15: "line_truncated",
    16: "self_excluded",
    17: "line_read_errors",
    32: "exec_ring_records",
    33: "line_ring_records",
    34: "queue_drops",
    35: "queue_bytes",
    36: "peer_rejected",
    37: "busy_rejected",
    38: "send_errors",
    39: "decode_errors",
    40: "connections",
    41: "handshake_errors",
    42: "bash_hooked",
}
COUNTER_IDS = {name: number for number, name in COUNTER_NAMES.items()}

EXEC_FLAGS = (
    "has_tty",
    "argv_truncated",
    "path_missing",
    "path_truncated",
    "filename_truncated",
    "interp_truncated",
    "dentry_truncated",
)
LINE_FLAGS = ("has_tty", "truncated")
SURROGATES = re.compile("[\udc80-\udcff]")


class ProtocolError(ValueError):
    """A frame that violates the spec. The message never contains record text."""


def _text(raw: bytes) -> str:
    return raw.decode("utf-8", "surrogateescape")


def _raw(text: str) -> bytes:
    return text.encode("utf-8", "surrogateescape")


class _Reader:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.at = 0

    def take(self, n: int) -> bytes:
        if self.at + n > len(self.body):
            raise ProtocolError("body shorter than its fields")
        chunk = self.body[self.at : self.at + n]
        self.at += n
        return chunk

    def unpack(self, fmt: str) -> tuple[Any, ...]:
        size = struct.calcsize("<" + fmt)
        return struct.unpack("<" + fmt, self.take(size))

    def u8(self) -> int:
        return self.unpack("B")[0]

    def u16(self) -> int:
        return self.unpack("H")[0]

    def u32(self) -> int:
        return self.unpack("I")[0]

    def u64(self) -> int:
        return self.unpack("Q")[0]

    def str(self) -> str:
        n = self.u16()
        if n > MAX_STRING:
            raise ProtocolError(f"string of {n} bytes exceeds {MAX_STRING}")
        return _text(self.take(n))

    def blob(self, bound: int) -> bytes:
        n = self.u32()
        if n > bound:
            raise ProtocolError(f"blob of {n} bytes exceeds {bound}")
        return self.take(n)

    def magic(self) -> None:
        if self.take(4) != MAGIC:
            raise ProtocolError("bad magic")


def split_argv(blob: bytes) -> list[str]:
    """As `SplitArgv`: drop one trailing NUL, split on NUL, keep empty arguments."""
    if not blob:
        return []
    return [_text(part) for part in blob.removesuffix(b"\0").split(b"\0")]


def _flags(value: int, names: tuple[str, ...]) -> dict[str, bool]:
    return {name: bool(value >> bit & 1) for bit, name in enumerate(names)}


def _decode_hello(r: _Reader) -> dict[str, Any]:
    r.magic()
    proto, flags = r.u16(), r.u16()
    boot, real, scope_id = r.u64(), r.u64(), r.u64()
    rec: dict[str, Any] = {
        "type": "hello",
        "proto": proto,
        "lab_host": bool(flags & 1),
        "clock": {"boot_ns": boot, "realtime_ns": real},
        "scope_cgroup_id": scope_id,
        "capture_version": r.str(),
        "kernel": r.str(),
        "machine": r.str(),
        "boot_id": r.str(),
        "scope": r.str(),
    }
    bash = []
    for _ in range(r.u16()):
        status, symbols, major, minor, ino = r.unpack("BBIIQ")
        path, resolved, error = r.str(), r.str(), r.str()
        bash.append(
            {
                "path": path,
                "resolved": resolved,
                "status": status,
                "symbols": symbols,
                "dev_major": major,
                "dev_minor": minor,
                "ino": ino,
                "error": error,
            }
        )
    rec["bash"] = bash
    return rec


def _decode_ack(r: _Reader) -> dict[str, Any]:
    r.magic()
    proto = r.u16()
    r.u16()
    return {"type": "ack", "proto": proto}


EXEC_FIXED = ("ts", "start_ns", "parent_start_ns", "cgroup_id", "ino")
EXEC_U32 = ("pid", "tgid", "ppid", "ns_tgid", "ns_sid", "uid", "loginuid", "mnt_ns", "dev_major", "dev_minor", "argc")


def _decode_exec(r: _Reader) -> dict[str, Any]:
    rec: dict[str, Any] = {"type": "exec"}
    rec.update(zip(EXEC_FIXED, r.unpack("5Q"), strict=True))
    rec.update(zip(EXEC_U32, r.unpack("11I"), strict=True))
    rec.update(_flags(r.u32(), EXEC_FLAGS))
    for name in ("path", "filename", "interp", "dentry"):
        rec[name] = r.str()
    rec["argv"] = split_argv(r.blob(MAX_ARGV))
    return rec


def _decode_exit(r: _Reader) -> dict[str, Any]:
    ts, start, cgroup = r.unpack("3Q")
    pid, tgid, code, signal, flags = r.unpack("5I")
    return {
        "type": "exit",
        "ts": ts,
        "start_ns": start,
        "cgroup_id": cgroup,
        "pid": pid,
        "tgid": tgid,
        "code": code,
        "signal": signal,
        "core_dumped": bool(flags & 1),
    }


def _decode_line(r: _Reader) -> dict[str, Any]:
    ts, start, cgroup = r.unpack("3Q")
    pid, tgid, flags = r.unpack("3I")
    rec: dict[str, Any] = {"type": "line", "ts": ts, "start_ns": start, "cgroup_id": cgroup, "pid": pid, "tgid": tgid}
    rec.update(_flags(flags, LINE_FLAGS))
    rec["text"] = _text(r.blob(MAX_LINE))
    return rec


def _decode_boundary(r: _Reader) -> dict[str, Any]:
    ts, start, cgroup, pid, tgid, ret, _reserved = r.unpack("3QIIiI")
    return {"type": "boundary", "ts": ts, "start_ns": start, "cgroup_id": cgroup, "pid": pid, "tgid": tgid, "ret": ret}


def _decode_stats(r: _Reader) -> dict[str, Any]:
    ts, ncpu, n = r.unpack("QHH")
    pairs = [r.unpack("HQ") for _ in range(n)]
    return {"type": "stats", "ts": ts, "ncpu": ncpu, "counters": [(int(i), int(v)) for i, v in pairs]}


def _decode_heartbeat(r: _Reader) -> dict[str, Any]:
    boot, real = r.unpack("2Q")
    return {"type": "heartbeat", "clock": {"boot_ns": boot, "realtime_ns": real}}


DECODERS = {
    "hello": _decode_hello,
    "ack": _decode_ack,
    "exec": _decode_exec,
    "exit": _decode_exit,
    "line": _decode_line,
    "boundary": _decode_boundary,
    "stats": _decode_stats,
    "heartbeat": _decode_heartbeat,
}


def parse_header(header: bytes) -> tuple[int, int]:
    """(body_len, type) of an 8-byte header; raises on an oversize body or reserved bits."""
    body_len, kind, reserved = HEADER.unpack(header)
    if body_len > MAX_BODY:
        raise ProtocolError(f"frame body of {body_len} bytes exceeds {MAX_BODY}")
    if reserved:
        raise ProtocolError("reserved header bits set")
    return body_len, kind


def decode_body(kind: int, body: bytes) -> dict[str, Any]:
    name = TYPES.get(kind)
    if name is None:
        return {"type": f"type{kind}", "len": len(body)}
    r = _Reader(body)
    rec = DECODERS[name](r)
    if r.at != len(body):
        raise ProtocolError(f"{len(body) - r.at} trailing bytes")
    return rec


def decode_stream(data: bytes) -> list[dict[str, Any]]:
    """Every frame of a complete byte stream (tests and tools)."""
    reader = FrameReader()
    records = reader.feed(data)
    if reader.pending:
        raise ProtocolError("stream ends inside a frame")
    return records


class FrameReader:
    """Incremental framing over a byte stream that may arrive in arbitrary chunks."""

    def __init__(self) -> None:
        self.buffer = bytearray()

    @property
    def pending(self) -> int:
        return len(self.buffer)

    def feed(self, data: bytes) -> list[dict[str, Any]]:
        self.buffer += data
        out = []
        while len(self.buffer) >= HEADER_SIZE:
            body_len, kind = parse_header(bytes(self.buffer[:HEADER_SIZE]))
            end = HEADER_SIZE + body_len
            if len(self.buffer) < end:
                break
            body = bytes(self.buffer[HEADER_SIZE:end])
            del self.buffer[:end]
            out.append(decode_body(kind, body))
        return out


# -- encoding (the ack, and tests that build streams) -------------------------------------------------------------


def _str(text: str) -> bytes:
    raw = _raw(text)
    if len(raw) > MAX_STRING:
        raise ProtocolError("string too long")
    return struct.pack("<H", len(raw)) + raw


def _blob(raw: bytes, bound: int) -> bytes:
    if len(raw) > bound:
        raise ProtocolError("blob too long")
    return struct.pack("<I", len(raw)) + raw


def _pack_flags(rec: dict[str, Any], names: tuple[str, ...]) -> int:
    return sum(1 << bit for bit, name in enumerate(names) if rec.get(name))


def join_argv(argv: list[str], *, truncated: bool = False) -> bytes:
    raw = b"\0".join(_raw(arg) for arg in argv)
    return raw if truncated or not argv else raw + b"\0"


def encode_body(rec: dict[str, Any]) -> bytes:
    kind = rec["type"]
    if kind == "hello":
        out = MAGIC + struct.pack(
            "<HHQQQ",
            rec["proto"],
            int(rec["lab_host"]),
            rec["clock"]["boot_ns"],
            rec["clock"]["realtime_ns"],
            rec["scope_cgroup_id"],
        )
        for name in ("capture_version", "kernel", "machine", "boot_id", "scope"):
            out += _str(rec[name])
        out += struct.pack("<H", len(rec["bash"]))
        for b in rec["bash"]:
            out += struct.pack("<BBIIQ", b["status"], b["symbols"], b["dev_major"], b["dev_minor"], b["ino"])
            out += _str(b["path"]) + _str(b["resolved"]) + _str(b["error"])
        return out
    if kind == "ack":
        return MAGIC + struct.pack("<HH", rec["proto"], 0)
    if kind == "exec":
        out = struct.pack("<5Q", *(rec[n] for n in EXEC_FIXED))
        out += struct.pack("<11I", *(rec[n] for n in EXEC_U32))
        out += struct.pack("<I", _pack_flags(rec, EXEC_FLAGS))
        for name in ("path", "filename", "interp", "dentry"):
            out += _str(rec[name])
        return out + _blob(join_argv(rec["argv"], truncated=rec["argv_truncated"]), MAX_ARGV)
    if kind == "exit":
        return struct.pack(
            "<3Q5I",
            rec["ts"],
            rec["start_ns"],
            rec["cgroup_id"],
            rec["pid"],
            rec["tgid"],
            rec["code"],
            rec["signal"],
            int(rec["core_dumped"]),
        )
    if kind == "line":
        out = struct.pack(
            "<3Q3I",
            rec["ts"],
            rec["start_ns"],
            rec["cgroup_id"],
            rec["pid"],
            rec["tgid"],
            _pack_flags(rec, LINE_FLAGS),
        )
        return out + _blob(_raw(rec["text"]), MAX_LINE)
    if kind == "boundary":
        return struct.pack(
            "<3QIIiI", rec["ts"], rec["start_ns"], rec["cgroup_id"], rec["pid"], rec["tgid"], rec["ret"], 0
        )
    if kind == "stats":
        out = struct.pack("<QHH", rec["ts"], rec["ncpu"], len(rec["counters"]))
        return out + b"".join(struct.pack("<HQ", i, v) for i, v in rec["counters"])
    if kind == "heartbeat":
        return struct.pack("<2Q", rec["clock"]["boot_ns"], rec["clock"]["realtime_ns"])
    raise ProtocolError(f"cannot encode {kind}")


def encode_frame(rec: dict[str, Any]) -> bytes:
    body = encode_body(rec)
    return HEADER.pack(len(body), TYPE_IDS[rec["type"]], 0) + body


ACK_FRAME = encode_frame({"type": "ack", "proto": PROTO})


def named_counters(rec: dict[str, Any]) -> dict[str, int]:
    """A stats record's counters by name (unknown ids are `counter<id>`), keys sorted."""
    named = {COUNTER_NAMES.get(i, f"counter{i}"): v for i, v in rec["counters"]}
    return dict(sorted(named.items()))


def _json_text(value: Any) -> Any:
    if isinstance(value, str):
        return SURROGATES.sub("\ufffd", value)
    if isinstance(value, list):
        return [_json_text(v) for v in value]
    if isinstance(value, dict):
        return {k: _json_text(v) for k, v in value.items()}
    return value


def render(rec: dict[str, Any]) -> dict[str, Any]:
    """The JSON rendering of `--dump-json` and the `.json` fixtures."""
    if rec["type"] == "stats":
        rec = {**rec, "counters": named_counters(rec)}
    return _json_text(rec)
