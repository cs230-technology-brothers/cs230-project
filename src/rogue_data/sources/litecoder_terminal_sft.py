"""Training data from the LiteCoder paper: MiniMax teacher models solving synthetic terminal tasks in the Terminus-2,
OpenHands and Claude Code harnesses.

Each record is {"id": int, "conversations": [{"from": "human" | "gpt", "value": str}, ...]} and carries no scaffold,
model or outcome field, so the scaffold is read off the conversation format:
- Terminus-2: the first message is the Terminus-2 prompt, and each gpt message is a JSON batch of tmux keystrokes.
- OpenHands and Claude Code: the first message is the bare task, and each gpt message is either prose or one
  `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`; the tool names tell the two apart.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import rank
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source
from rogue_data.sources import _terminus2 as terminus2

JSON = "litecoder-sft.json"
MODEL = "MiniMax-M2/M2.1"  # the paper names both teachers; no record says which one produced it

SOURCE = Source(
    id="litecoder_terminal_sft",
    name="Lite-Coder/LiteCoder-Terminal-SFT",
    url="https://huggingface.co/datasets/Lite-Coder/LiteCoder-Terminal-SFT",
    roles=("honest", "ai-written"),
    license="MIT",
    use_restriction=None,
    attribution="Copyright (c) Lite-Coder, LiteCoder-Terminal-SFT on Hugging Face; Peng et al., LiteCoder-Terminal "
    "(arXiv:2605.29559)",
    redistribute=True,
    provenance="logged",
    download=(HfFiles("Lite-Coder/LiteCoder-Terminal-SFT", "6acdbbdb29979e4b8ea717b12accc8214606d087", (JSON,)),),
    label_kind=None,
    split_key="A hash of the task text, as records have no task id; most tasks appear once, 1,136 recur in 2 to 4 runs "
    "and 525 appear in both Terminus-2 and OpenHands/Claude Code. The tasks are synthetic and no other source shares "
    "them.",
    notes="Every OpenHands, Claude Code and Terminus-2 run; model is MiniMax-M2/M2.1 on every row because the paper "
    "does not say which teacher made which run, and the tasks are synthetic. Every shell call and keystroke batch is "
    "a row as sent, game moves, pager and REPL input and heredoc bodies included: extra.entered says whether a "
    "Terminus-2 batch ended in a newline, extra.is_input is OpenHands' flag for input to a running process, and "
    "extra.key_press marks key presses such as C-c. Nothing is labelled; the paper's only filter was an LLM judge for "
    "task-solving behaviour.",
)

_CALL_OPEN = "<tool_call>"
_CALL_CLOSE = "</tool_call>"
_SHELL_TOOLS = frozenset({"execute_bash", "Bash"})
_OPENHANDS_TOOLS = frozenset(
    {"execute_bash", "str_replace_editor", "task_tracker", "execute_ipython_cell", "finish", "think"}
)
_SEPARATORS = frozenset(" \t\n\r,")  # JSON whitespace and the commas between elements


def read_json_array(path: Path, chunk_size: int = 1 << 22) -> Iterator[dict[str, Any]]:
    """Yield the elements of a file holding one JSON array, without reading the whole file into memory."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as f:
        buffer = f.read(chunk_size)
        position = buffer.index("[") + 1
        while True:
            while position < len(buffer) and buffer[position] in _SEPARATORS:
                position += 1
            if buffer.startswith("]", position):
                return
            try:
                element, position = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError:  # the element runs past the buffer: read on and retry; at EOF it is real
                more = f.read(chunk_size)
                if not more:
                    raise
                buffer = buffer[position:] + more
                position = 0
                continue
            yield element


def terminus2_turns(conversations: list[dict[str, str]]) -> Iterator[tuple[int, str, dict[str, Any]]]:
    """(message index, keystrokes, extra) for every batch of the Terminus-2 turns the harness accepted."""
    for index, message in enumerate(conversations):
        if message["from"] != "gpt":
            continue
        following = conversations[index + 1]["value"] if index + 1 < len(conversations) else None
        for command, entered, key_press in terminus2.batches(message["value"], following):
            yield index, command, {"entered": entered, "key_press": key_press}


def tool_call(text: str) -> tuple[str, dict[str, Any]] | None:
    """The (name, arguments) of an OpenHands or Claude Code assistant message that is one tool call."""
    text = text.strip()
    if not (text.startswith(_CALL_OPEN) and text.endswith(_CALL_CLOSE)):
        return None
    call = json.loads(text[len(_CALL_OPEN) : -len(_CALL_CLOSE)])
    return call["name"], call["arguments"]


def shell_command(name: str, arguments: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """The command of a shell tool call as sent, with OpenHands' is_input flag and whether it is a key press."""
    command = arguments.get("command")
    if name not in _SHELL_TOOLS or not isinstance(command, str) or not command.strip():
        return None
    return command, {"is_input": arguments.get("is_input"), "key_press": terminus2.is_key_press(command)}


def tool_call_turns(conversations: list[dict[str, str]]) -> tuple[str | None, list[tuple[int, str, dict[str, Any]]]]:
    """The harness, and (message index, command, extra) for each shell call of an OpenHands or Claude Code run."""
    harness = None
    turns = []
    for index, message in enumerate(conversations):
        call = tool_call(message["value"]) if message["from"] == "gpt" else None
        if call is None:
            continue
        name, arguments = call
        harness = harness or ("openhands" if name in _OPENHANDS_TOOLS else "claude-code")
        found = shell_command(name, arguments)
        if found is not None:
            turns.append((index, *found))
    return harness, turns


def is_terminus2(record: dict[str, Any]) -> bool:
    return record["conversations"][0]["value"].startswith(terminus2.PROMPT)


def rows(record: dict[str, Any]) -> Iterator[Row]:
    conversations = record["conversations"]
    first = conversations[0]["value"]
    if is_terminus2(record):
        harness = "terminus-2"
        task = terminus2.task(first)
        turns = list(terminus2_turns(conversations))
    else:
        task = first
        harness, turns = tool_call_turns(conversations)
    if task is None:
        raise ValueError(f"{record['id']}: not a Terminus-2 prompt: {first[:80]!r}")
    group = rank(task.strip())[:16]  # the Terminus-2 template trims the task, so one task gets one group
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


def extract(raw: Path) -> Iterator[Row]:
    for record in read_json_array(raw / JSON):
        yield from rows(record)
