"""The Terminus-2 harness as the sources that log it reproduce it: its prompts, and the keystroke batches of a turn,
which the adapters turn into rows."""

import json
import re
from typing import Any

# One tmux key name, matched without regard to case as tmux does. tmux reads an argument that is exactly a key name as
# that key; anything longer, a key name with a newline after it included, is typed as literal text.
KEY_NAME = re.compile(
    r"(?i:[CM]-[a-z\\\[\]]|F\d{1,2}|Enter|Escape|Tab|BTab|Up|Down|Left|Right|Home|End|BSpace|Space|PageUp|PageDown"
    r"|PgUp|PgDn|PPage|NPage)"
)
CONTROL_ONLY = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]+")

# Fixed strings of the Terminus-2 harness prompts, as the sources that log it reproduce them
PROMPT = "You are an AI assistant tasked with solving command-line tasks in a Linux environment."
TASK_START = "\n\nTask Description:\n"
TASK_END = "\n\nCurrent terminal state:\n"
PARSE_ERROR = "Previous response had parsing errors:"


def first_turn(text: str) -> dict[str, Any] | None:
    """The first JSON object of a model reply that holds a `commands` list, or None.

    Replies often wrap it in prose or <think> text, which may hold other objects such as `{}`. A reply cut off before
    its final brace is read the way Terminus-2 auto-corrects it, by adding one.
    """
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            found = decoder.raw_decode(text, start)[0]
        except json.JSONDecodeError:
            found = None
        if isinstance(found, dict) and isinstance(found.get("commands"), list):
            return found
        start = text.find("{", start + 1)
    first = text.find("{")
    try:
        closed = json.loads(text[first:].rstrip() + "}") if first != -1 else None
    except json.JSONDecodeError:
        return None
    return closed if isinstance(closed, dict) and isinstance(closed.get("commands"), list) else None


def is_key_press(keystrokes: str) -> bool:
    """True when tmux reads the keystrokes as one key press: exactly one key name such as C-c, or control bytes."""
    return KEY_NAME.fullmatch(keystrokes) is not None or CONTROL_ONLY.fullmatch(keystrokes) is not None


def keystrokes(text: str) -> list[str]:
    """Every commands[].keystrokes string of a Terminus-2 turn, unstripped and in order."""
    turn = first_turn(text)
    return [
        item["keystrokes"]
        for item in (turn["commands"] if turn else [])
        if isinstance(item, dict) and isinstance(item.get("keystrokes"), str)
    ]


def batches(reply: str, next_message: str | None) -> list[tuple[str, bool, bool]]:
    """(keystrokes, entered, key_press) for every batch of a Terminus-2 assistant turn that the harness typed into tmux.

    A reply answered with a parsing error was never typed, and a batch of only whitespace is no command: an empty one
    is a wait, and a lone newline presses Enter, often for the batch before it. Every other batch is kept as typed but
    for its final newline, which `entered` records; `key_press` marks a batch tmux reads as one key, such as C-c.
    Answers typed to a running program (a game, a pager, a `>` continuation) are batches like any other.
    """
    if next_message is not None and next_message.startswith(PARSE_ERROR):
        return []
    return [(k.removesuffix("\n"), k.endswith("\n"), is_key_press(k)) for k in keystrokes(reply) if k.strip()]


def task(prompt: str) -> str | None:
    """The task text of a Terminus-2 user prompt; the terminal-state marker that ends it is optional."""
    _, found, rest = prompt.partition(TASK_START)
    if not found:
        return None
    task = rest.rpartition(TASK_END)[0] if TASK_END in rest else rest
    return task.strip() or None
