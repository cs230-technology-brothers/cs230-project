"""JSON logs to stdout. They carry ids, counts and error classes, never command text, tokens or request data."""

import json
import logging
import re
import sys
from datetime import UTC, datetime

TOKEN_RE = re.compile(r"rg[eh]_[\w.-]+")
FIELDS = ("request_id", "route", "status", "duration_ms", "host_id", "user_id", "job_id")


def mask_tokens(text: str) -> str:
    return TOKEN_RE.sub("rg*_***", text)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="microseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": mask_tokens(record.getMessage()),
        }
        for name in FIELDS:
            value = getattr(record, name, None)
            if value is not None:
                out[name] = mask_tokens(value) if isinstance(value, str) else value
        if record.exc_info and record.exc_info[0] is not None:
            out["exc"] = record.exc_info[0].__name__  # the class only: messages may echo statements or input
        return json.dumps(out, separators=(",", ":"))


def configure_logging(level: str = "info") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
