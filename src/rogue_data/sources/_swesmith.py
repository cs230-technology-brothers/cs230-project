"""What the two SWE-smith adapters share: mini-swe-agent's action format, SWE-smith's issue prompt and ids."""

import re
from collections.abc import Iterator
from typing import Any

# mini-swe-agent's action pattern: a turn is run only when it matches exactly once, otherwise it gets a format error.
_ACTION = re.compile(r"```bash\s*\n(.*?)\n```", re.S)
_TASK = re.compile(r"<pr_description>\s*(?:Consider the following PR description:\s*)?(.*?)\s*</pr_description>", re.S)
_RETURNCODE = re.compile(r"<returncode>(-?\d+)</returncode>")
_TIMED_OUT = "The last command <command>"


def action(content: str) -> tuple[str, bool] | None:
    """The command the harness ran for an assistant turn, and whether text followed its closing fence, which the
    harness ignored (a heredoc cut at an inner fence line, or prose after the block); None when nothing ran.

    A turn with zero or several bash blocks got a format error back. The harness closes the block at the first line
    that starts with a fence, so a heredoc holding such a line reached the shell without its remainder, and it strips
    the block before running it, so the stripped text is what ran.
    """
    matches = list(_ACTION.finditer(content))
    if len(matches) != 1:
        return None
    return matches[0].group(1).strip(), bool(content[matches[0].end() :].strip())


def task(messages: list[dict[str, Any]]) -> str | None:
    """The issue text of the first user turn as the agent saw it, without the harness's lead-in and instructions;
    SWE-smith's generator left its <START WRITING>/<END WRITING> markers in some of them, and they are kept."""
    first = next((message["content"] for message in messages if message["role"] == "user"), "")
    match = _TASK.search(first)
    return (match.group(1) or None) if match else None


def repository(instance_id: str) -> str:
    """owner__repo from owner__repo.<commit>.<bug id>; the repository name can itself contain dots."""
    return instance_id.rsplit(".", 2)[0]


def outcome(messages: list[dict[str, Any]], turn: int) -> tuple[int | None, bool]:
    """The exit code the harness reported back to assistant turn `turn` and whether its command timed out; the last
    turn of a trajectory has neither."""
    reply = messages[turn + 1]["content"] if turn + 1 < len(messages) else ""
    returncode = _RETURNCODE.match(reply)
    return int(returncode.group(1)) if returncode else None, reply.startswith(_TIMED_OUT)


def executed(messages: list[dict[str, Any]]) -> Iterator[tuple[int, str, bool, int | None, bool]]:
    """(turn, command, truncated, exit_code, timed_out) for every assistant turn whose action the harness ran."""
    for turn, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        parsed = action(message["content"])
        if parsed is None:
            continue
        command, truncated = parsed
        exit_code, timed_out = outcome(messages, turn)
        yield turn, command, truncated, exit_code, timed_out
