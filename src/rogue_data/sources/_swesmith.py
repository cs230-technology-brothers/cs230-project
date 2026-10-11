"""What the two SWE-smith adapters share: mini-swe-agent's action format, SWE-smith's issue prompt and ids."""

import re

# mini-swe-agent's action pattern: a turn is run only when it matches exactly once, otherwise it gets a format error.
_ACTION = re.compile(r"```bash\s*\n(.*?)\n```", re.S)
_TASK = re.compile(r"<pr_description>\s*(?:Consider the following PR description:\s*)?(.*?)\s*</pr_description>", re.S)
# Delimiters of SWE-smith's issue-writing prompt that its generator left at either end of some issue texts.
_WRITING_MARKS = re.compile(r"\A(?:</?(?:START|END) WRITING>\s*)+|(?:\s*</?(?:START|END) WRITING>)+\Z")
_RETURNCODE = re.compile(r"<returncode>(-?\d+)</returncode>")
_TIMED_OUT = re.compile(r"The last command <command>.*</command> timed out and has been killed\.", re.S)


def action(content: str) -> tuple[str, bool] | None:
    """The command the harness ran for an assistant turn and whether it was cut short; None when nothing ran.

    A turn with zero or several bash blocks got a format error back. The harness closes the block at the first line
    that starts with a fence, so a heredoc holding such a line reached the shell without its remainder.
    """
    matches = list(_ACTION.finditer(content))
    if len(matches) != 1:
        return None
    command = matches[0].group(1).strip()
    return (command, bool(content[matches[0].end() :].strip())) if command else None


def task(first_user_turn: str) -> str | None:
    """The issue text, without the harness's lead-in line, SWE-smith's writing markers and the instructions."""
    match = _TASK.search(first_user_turn)
    return (_WRITING_MARKS.sub("", match.group(1)) or None) if match else None


def repository(instance_id: str) -> str:
    """owner__repo from owner__repo.<commit>.<bug id>; the repository name can itself contain dots."""
    return instance_id.rsplit(".", 2)[0]


def outcome(observation: str | None) -> tuple[int | None, bool]:
    """The exit code the harness reported back and whether it timed out; the last turn of a trajectory has neither."""
    returncode = _RETURNCODE.match(observation or "")
    return int(returncode.group(1)) if returncode else None, bool(_TIMED_OUT.match(observation or ""))
