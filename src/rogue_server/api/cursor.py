"""Opaque keyset cursors. A cursor only moves the caller's own position, so it needs no signature, but anything that
does not decode to the expected shape is a 422 and never a 500."""

import base64
import binascii
import json
from collections.abc import Callable
from datetime import datetime
from typing import Any
from uuid import UUID

from rogue_server.api.deps import ApiError


def encode(*values: str | int | None) -> str:
    return base64.urlsafe_b64encode(json.dumps(values, separators=(",", ":")).encode()).rstrip(b"=").decode()


def timestamp(value: Any) -> datetime:
    if not isinstance(value, str):
        raise ValueError
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError
    return parsed


def integer(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError
    return value


def uuid(value: Any) -> UUID:
    if not isinstance(value, str):
        raise ValueError
    return UUID(value)


def decode(raw: str, *parsers: Callable[[Any], Any]) -> tuple[Any, ...]:
    try:
        data = json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
        if not isinstance(data, list) or len(data) != len(parsers):
            raise ValueError
        return tuple(parse(value) for parse, value in zip(parsers, data, strict=True))
    except (ValueError, TypeError, binascii.Error):
        raise ApiError(422, "invalid_cursor") from None
