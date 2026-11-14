"""What the two KYPO adapters share: reading the cyber range's command-history logger.

Each history member of a release archive is JSON Lines, one record per logged line: cmd_type ('bash-command' for the
shell), cmd, hostname, timestamp_str, the sandbox's ids and, where the logger had them, username and wd.
"""

import json
import zipfile
from datetime import datetime
from typing import Any

# Some loggers wrote a shell line again within milliseconds. Such a record is kept and marked extra.logger_repeat;
# a trainee re-entering a line from history can be about as fast, so the mark is a hint, not proof.
REPEAT_MS = 300


def epoch_ms(timestamp: str) -> float:
    return datetime.fromisoformat(timestamp).timestamp() * 1000


def shell_command(record: dict[str, Any]) -> str | None:
    """The line the shell received, as logged; Metasploit lines and records the logger could not parse have none."""
    command = record.get("cmd")
    if record.get("cmd_type") != "bash-command" or not isinstance(command, str) or not command.strip():
        return None
    return command


def is_log_repeat(record: dict[str, Any], previous: dict[str, Any] | None) -> bool:
    """Whether a record repeats the previous shell line: same text, host, user and directory within REPEAT_MS."""
    if previous is None:
        return False
    same = all(record.get(key) == previous.get(key) for key in ("cmd", "hostname", "username", "wd"))
    return same and 0 <= epoch_ms(record["timestamp_str"]) - epoch_ms(previous["timestamp_str"]) < REPEAT_MS


def read_jsonl_member(archive: zipfile.ZipFile, member: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in archive.read(member).decode("utf-8").split("\n") if line.strip()]
