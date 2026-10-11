"""Readers for the file formats sources come in, and the helpers several sources share."""

import hashlib
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

# tmux key names a Terminus-2 agent sends that are not shell text
TMUX_KEY = re.compile(r"(?:C-[a-z\\\[\]]|M-[a-z]|Enter|Escape|Tab|Up|Down|Left|Right|BSpace|Space|PageUp|PageDown)")
_KEYS_ONLY = re.compile(rf"^(?:\s*{TMUX_KEY.pattern})+\s*$")

# Fixed strings of the Terminus-2 harness prompts, as the sources that log it reproduce them
TERMINUS2_PROMPT = "You are an AI assistant tasked with solving command-line tasks in a Linux environment."
TASK_START = "\n\nTask Description:\n"
TASK_END = "\n\nCurrent terminal state:\n"
PARSE_ERROR = "Previous response had parsing errors:"
CONFIRM = "\n\nAre you sure you want to mark the task as complete?"
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def rank(key: str) -> str:
    """A stable pseudo-random order for sampling: the sha1 of the key, the same on every machine."""
    return hashlib.sha1(key.encode()).hexdigest()  # noqa: S324


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def read_parquet(path: Path, columns: list[str] | None = None) -> Iterator[dict[str, Any]]:
    """Yield rows as dicts one batch at a time, so a multi-gigabyte file never sits in memory."""
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=columns):
        yield from batch.to_pylist()


def first_json_object(text: str) -> Any:
    """The first JSON object embedded in a model reply, or None; replies often wrap it in prose or <think> text."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            return decoder.raw_decode(text, start)[0]
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
    return None


def is_keys(keystrokes: str) -> bool:
    """True when the keystrokes are only tmux key names (C-c, Enter, a run of them), not shell text."""
    return bool(_KEYS_ONLY.match(keystrokes))


def terminus2_keystrokes(text: str) -> list[str]:
    """Every commands[].keystrokes string of the first JSON object in a Terminus-2 turn, unstripped and in order."""
    turn = first_json_object(text)
    batch = turn.get("commands") if isinstance(turn, dict) else None
    return [
        item["keystrokes"]
        for item in (batch if isinstance(batch, list) else [])
        if isinstance(item, dict) and isinstance(item.get("keystrokes"), str)
    ]


def terminus2_commands(text: str) -> list[str]:
    """Commands from a Terminus-2 assistant turn: a JSON object whose commands[].keystrokes are typed into tmux."""
    return [k.strip() for k in terminus2_keystrokes(text) if k.strip() and not is_keys(k.strip())]


def terminus2_task(prompt: str) -> str | None:
    """The task text of a Terminus-2 user prompt; the terminal-state marker that ends it is optional."""
    _, found, rest = prompt.partition(TASK_START)
    if not found:
        return None
    task = rest.rpartition(TASK_END)[0] if TASK_END in rest else rest
    return task.strip() or None
