"""What the two KYPO adapters share: the record format of the cyber range's command-history logger."""

import json
import re
import zipfile
from datetime import datetime
from typing import Any

# A line of a PEM private key file, with the literal \n some loggers append.
KEY_LINE = re.compile(
    r"(?:[A-Za-z0-9+/]{64}|(?:Proc-Type|DEK-Info):.*|-----(?:BEGIN|END) [A-Z ]*PRIVATE KEY-----)(?:\\n)*"
)


def epoch_ms(timestamp: str) -> float:
    return datetime.fromisoformat(timestamp).timestamp() * 1000


def shell_command(record: dict[str, Any]) -> str | None:
    """The line the shell received; Metasploit console lines and records the logger could not parse have none."""
    command = record.get("cmd")
    if record.get("cmd_type") != "bash-command" or not isinstance(command, str) or not command.strip():
        return None
    return command.strip()


def is_log_repeat(record: dict[str, Any], previous: dict[str, Any] | None, repeat_ms: int) -> bool:
    """Whether the logger wrote the previous shell line again: same text, host and user within repeat_ms."""
    if previous is None:
        return False
    same = all(record.get(key) == previous.get(key) for key in ("cmd", "hostname", "username"))
    return same and 0 <= epoch_ms(record["timestamp_str"]) - epoch_ms(previous["timestamp_str"]) < repeat_ms


def read_jsonl_member(archive: zipfile.ZipFile, member: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in archive.read(member).decode("utf-8").split("\n") if line.strip()]
