"""Body handling of architecture.md section 4, before any model sees the data.

Order: streaming read capped at the compressed limit (413), gzip or no encoding (415), bounded inflate (413), JSON parse
(400), then an iterative walk for depth, key count and NUL (422). Every failure is a code, never a piece of the input.
"""

import json
import zlib
from typing import Any

from fastapi import Request
from fastapi.concurrency import run_in_threadpool

from rogue_server.api.ingest.errors import IngestError

MAX_DEPTH = 8
MAX_KEYS = 40_000
JSON_TYPE = "application/json"


def check_media_type(request: Request) -> None:
    media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media_type != JSON_TYPE:
        raise IngestError(415, "unsupported_media_type")


def check_encoding(request: Request) -> bool:
    """True for gzip, False for none. Anything else is 415."""
    encoding = request.headers.get("content-encoding")
    if encoding is None:
        return False
    if encoding.strip().lower() == "gzip":
        return True
    raise IngestError(415, "unsupported_encoding")


async def read_limited(request: Request, limit: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared is not None:
        if not declared.isdigit():
            raise IngestError(400, "bad_content_length")
        if int(declared) > limit:
            raise IngestError(413, "body_too_large")
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise IngestError(413, "body_too_large")
        chunks.append(chunk)
    return b"".join(chunks)


def inflate(data: bytes, limit: int) -> bytes:
    """Gzip with an output cap: a bomb stops at `limit` bytes instead of filling memory."""
    decoder = zlib.decompressobj(wbits=31)
    try:
        out = decoder.decompress(data, limit + 1)
    except zlib.error:
        raise IngestError(400, "bad_gzip") from None
    if len(out) > limit:
        raise IngestError(413, "body_too_large")
    if not decoder.eof or decoder.unused_data:
        raise IngestError(400, "bad_gzip")
    return out


def _reject_constant(_: str) -> Any:
    raise ValueError("non-finite number")


def parse_json(data: bytes) -> Any:
    try:
        value = json.loads(data.decode("utf-8"), parse_constant=_reject_constant)
    except RecursionError:
        raise IngestError(422, "json_too_deep") from None
    except ValueError:  # includes UnicodeDecodeError and JSONDecodeError
        raise IngestError(400, "malformed_json") from None
    walk(value)
    return value


def walk(value: Any) -> None:
    """Depth, total keys and NUL, without recursion."""
    keys = 0
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, str):
            if "\x00" in node:
                raise IngestError(422, "nul_in_string")
        elif isinstance(node, dict):
            if depth > MAX_DEPTH:
                raise IngestError(422, "json_too_deep")
            keys += len(node)
            if keys > MAX_KEYS:
                raise IngestError(422, "too_many_keys")
            for key, child in node.items():
                if "\x00" in key:
                    raise IngestError(422, "nul_in_string")
                stack.append((child, depth + 1))
        elif isinstance(node, list):
            if depth > MAX_DEPTH:
                raise IngestError(422, "json_too_deep")
            stack.extend((child, depth + 1) for child in node)


async def read_body(request: Request, max_body: int, max_inflated: int) -> bytes:
    """The decoded body bytes, after the media type, encoding and both size caps. `parse_json` is the next step."""
    check_media_type(request)
    gzipped = check_encoding(request)
    raw = await read_limited(request, max_body)
    data = await run_in_threadpool(inflate, raw, max_inflated) if gzipped else raw
    if len(data) > max_inflated:
        raise IngestError(413, "body_too_large")
    return data
