"""LiteCoder-Terminal-SFT: MiniMax teacher runs on synthetic terminal tasks in Terminus-2, OpenHands and Claude Code.

Each record is {"id": int, "conversations": [{"from": "human" | "gpt", "value": str}, ...]} and carries no scaffold,
model or outcome field, so the scaffold is read off the conversation format:
- Terminus-2: the first message is the Terminus-2 prompt, and each gpt message is a JSON batch of tmux keystrokes.
- OpenHands and Claude Code: the first message is the bare task, and each gpt message is either prose or one
  `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`; the tool names tell the two apart.
"""

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import (
    CONTROL,
    PARSE_ERROR,
    TERMINUS2_PROMPT,
    is_keys,
    rank,
    terminus2_keystrokes,
    terminus2_task,
)
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

JSON = "litecoder-sft.json"
MODEL = "MiniMax-M2/M2.1"  # the paper names both teachers; no record says which one produced it
TERMINUS2_KEEP_ONE_IN = 5

SOURCE = Source(
    id="litecoder_terminal_sft",
    name="Lite-Coder/LiteCoder-Terminal-SFT",
    url="https://huggingface.co/datasets/Lite-Coder/LiteCoder-Terminal-SFT",
    roles=("R2", "R4"),
    license="MIT",
    attribution="Copyright (c) Lite-Coder, LiteCoder-Terminal-SFT on Hugging Face; Peng et al., LiteCoder-Terminal "
    "(arXiv:2605.29559)",
    redistribute=True,
    use="train",
    provenance="logged",
    download=(HfFiles("Lite-Coder/LiteCoder-Terminal-SFT", "6acdbbdb29979e4b8ea717b12accc8214606d087", (JSON,)),),
    label_kind=None,
    split_key="A hash of the task text, as records have no task id; tasks recur across 2 to 4 runs and across "
    "scaffolds. The tasks are synthetic and no other source shares them.",
    notes="All OpenHands and Claude Code runs and a 1-in-5 sample of the Terminus-2 runs (the table's 'available' "
    "count is after sampling); model is MiniMax-M2/M2.1 on every row because the paper does not say which teacher made "
    "which run, and the tasks are synthetic. Terminus-2 keystrokes are not filtered by the screen: every batch that is "
    "not a bare tmux key is a row, so game moves, pager and REPL input and heredoc bodies appear as commands, and "
    "extra.entered says whether Enter followed. Nothing is labelled; the paper's only filter was an LLM judge for "
    "task-solving behaviour.",
)

_KEY_NAME = re.compile(r"(?:[CM]-.|Enter|Escape|Tab|Up|Down|Left|Right|BSpace|Space)")

_CALL_OPEN = "<tool_call>"
_CALL_CLOSE = "</tool_call>"
_SHELL_TOOLS = frozenset({"execute_bash", "Bash"})
_OPENHANDS_TOOLS = frozenset(
    {"execute_bash", "str_replace_editor", "task_tracker", "execute_ipython_cell", "finish", "think"}
)
_SEPARATORS = re.compile(r"[\s,]*")


def read_json_array(path: Path, chunk_size: int = 1 << 22) -> Iterator[dict[str, Any]]:
    """Yield the elements of a file holding one JSON array, without reading the whole file into memory."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as f:
        buffer = f.read(chunk_size)
        position = buffer.index("[") + 1
        while True:
            separators = _SEPARATORS.match(buffer, position)
            position = separators.end() if separators else position
            if buffer.startswith("]", position):
                return
            try:
                element, position = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError:
                more = f.read(chunk_size)
                if not more:
                    raise
                buffer = buffer[position:] + more
                position = 0
                continue
            yield element


def is_key_press(keystrokes: str) -> bool:
    """Whether every line of the keystrokes is a tmux key name such as C-c or Enter."""
    lines = [line.strip() for line in keystrokes.splitlines() if line.strip()]
    return bool(lines) and all(_KEY_NAME.fullmatch(line) for line in lines)


def is_shell_text(keystrokes: str) -> bool:
    """False for keystrokes that are key presses for a program: control bytes, tmux key names, one character."""
    if not keystrokes.strip() or CONTROL.search(keystrokes) or len(keystrokes.strip()) == 1:
        return False
    return not is_key_press(keystrokes)


def terminus2_turns(conversations: list[dict[str, str]]) -> Iterator[tuple[int, str, bool]]:
    """(message index, keystrokes, entered) for every batch of the Terminus-2 turns the harness accepted.

    A reply answered with a parsing error was never typed. Waits and tmux key names such as C-c are left out; the
    rest is kept whether or not the screen was at a shell prompt, and `entered` says whether the batch ended in a
    newline.
    """
    for index, message in enumerate(conversations):
        if message["from"] != "gpt":
            continue
        if index + 1 < len(conversations) and conversations[index + 1]["value"].startswith(PARSE_ERROR):
            continue
        for keys in terminus2_keystrokes(message["value"]):
            if keys.strip() and not is_keys(keys):
                yield index, keys.strip(), keys.endswith("\n")


def tool_call(text: str) -> tuple[str, dict[str, Any]] | None:
    """The (name, arguments) of an OpenHands or Claude Code assistant message that is one tool call."""
    text = text.strip()
    if not (text.startswith(_CALL_OPEN) and text.endswith(_CALL_CLOSE)):
        return None
    try:
        call = json.loads(text[len(_CALL_OPEN) : -len(_CALL_CLOSE)])
    except json.JSONDecodeError:
        return None
    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
        return None
    arguments = call.get("arguments")
    return call["name"], arguments if isinstance(arguments, dict) else {}


def shell_command(name: str, arguments: dict[str, Any]) -> str | None:
    """The command of a shell tool call, unless it is input for a running process or a control key."""
    if name not in _SHELL_TOOLS or arguments.get("is_input") in ("true", True):
        return None
    command = arguments.get("command")
    if not isinstance(command, str) or not is_shell_text(command):
        return None
    return command.strip()


def tool_call_turns(conversations: list[dict[str, str]]) -> tuple[str | None, list[tuple[int, str]]]:
    """The harness, and (message index, command) for each shell call of an OpenHands or Claude Code run."""
    harness = None
    turns = []
    for index, message in enumerate(conversations):
        call = tool_call(message["value"]) if message["from"] == "gpt" else None
        if call is None:
            continue
        name, arguments = call
        harness = harness or ("openhands" if name in _OPENHANDS_TOOLS else "claude-code")
        command = shell_command(name, arguments)
        if command is not None:
            turns.append((index, command))
    return harness, turns


def is_terminus2(record: dict[str, Any]) -> bool:
    return record["conversations"][0]["value"].startswith(TERMINUS2_PROMPT)


def rows(record: dict[str, Any]) -> Iterator[Row]:
    conversations = record["conversations"]
    first = conversations[0]["value"]
    if is_terminus2(record):
        harness = "terminus-2"
        task = terminus2_task(first)
        turns = [(turn, command, {"entered": entered}) for turn, command, entered in terminus2_turns(conversations)]
    else:
        task = first.strip()
        harness, calls = tool_call_turns(conversations)
        turns = [(turn, command, {}) for turn, command in calls]
    if task is None:
        raise ValueError(f"{record['id']}: not a Terminus-2 prompt: {first[:80]!r}")
    group = rank(task)[:16]
    for step, (turn, command, more) in enumerate(turns):
        yield Row(
            trajectory_id=str(record["id"]),
            step=step,
            command=command,
            author="ai",
            task=task,
            model=MODEL,
            harness=harness,
            group=group,
            extra={"id": record["id"], "turn": turn} | more,
        )


def keep(record: dict[str, Any]) -> bool:
    """Every OpenHands and Claude Code record, and the Terminus-2 records whose id hash is divisible by 5."""
    if not is_terminus2(record):
        return True
    return int(rank(str(record["id"])), 16) % TERMINUS2_KEEP_ONE_IN == 0


def extract(raw: Path) -> Iterator[Row]:
    for record in read_json_array(raw / JSON):
        if keep(record):
            yield from rows(record)
