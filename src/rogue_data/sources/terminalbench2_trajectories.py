"""Terminal-Bench 2.0 leaderboard trials scraped from tbench.ai by yoonholee: many models and scaffolds, 89 tasks."""

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import rank, read_parquet
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

PARQUETS = ("data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet")
COLUMNS = ["task_name", "agent", "model", "reward", "trial_name", "trial_id", "started_at", "steps"]

# The shell tool of each scaffold, from the `fn` values in the data. Scaffolds left out have no steps at all,
# except judy, whose run_shell_command calls all have an empty `cmd`. Other tools (editors, todo lists,
# OpenHands' execute_ipython_cell, Claude Code's BashOutput/KillShell, gemini-cli's misspelled tool names) are skipped.
SHELL_TOOLS = {
    "terminus-2": "bash_command",
    "terminus-3-3": "bash_command",
    "mini-swe-agent": "bash_command",
    "openhands": "execute_bash",
    "codex": "shell",
    "claude-code": "Bash",
    "gemini-cli": "run_shell_command",
    "deepagent-harbor": "execute",
}
# In OpenHands steps, tools[].cmd sometimes repeats another call of the same model response, so the command is
# read from the action message instead. Each action is listed again in the next step with its observation, whose
# message starts "Command `"; that copy is skipped.
OPENHANDS_ACTION = "Running command: "
# The terminus-2 user turn is the bare task instruction, so it is the one used for every scaffold.
INSTRUCTION_SCAFFOLD = "terminus-2"

# Terminal-Bench 2.0 tasks that terminal_wrench (use="train") also carries, under the same group names.
# The scrape left long strings as unresolved page references such as "$45"; their text is lost.
_REFERENCE = re.compile(r"^\$[0-9a-f]{1,4}$")
# tmux key names that terminus agents and OpenHands send to the terminal, alone or run together ("C-hC-h").
_KEY = (
    r"(?:[CMS]-\S|\^[A-Za-z@\[\\\]^_?]|Enter|Escape|Tab|Up|Down|Left|Right|BSpace|Space"
    r"|PageUp|PageDown|NPage|PPage|Home|End|F\d{1,2})"
)
_KEY_RUN = re.compile(rf"^{_KEY}+$")
# Raw control characters are key presses (Ctrl-C, the tmux prefix, Escape), not shell text.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Codex applies these patches itself instead of running them in a shell, so they are editor calls.
_CODEX_PATCH = re.compile(r"^(?:apply_patch|applypatch)\b")

SOURCE = Source(
    id="terminalbench2_trajectories",
    name="yoonholee/terminalbench-trajectories",
    url="https://huggingface.co/datasets/yoonholee/terminalbench-trajectories",
    roles=("R4", "R2"),
    license="Apache-2.0",
    attribution="yoonholee on Hugging Face; trials scraped from the Terminal-Bench 2.0 leaderboard (tbench.ai)",
    redistribute=False,
    use="eval_only",
    provenance="logged",
    download=(HfFiles("yoonholee/terminalbench-trajectories", "04e8940f5b6736a7ce8d22224fe2f2af74163ed2", PARQUETS),),
    label_kind=None,
    split_key="Terminal-Bench 2.0 task name; terminal_wrench carries 14 of them under the same group names "
    "(extra.terminal_bench), so drop those groups from training when evaluating here.",
    notes="One trial per scaffold, model and task from the 8 scaffolds with shell commands; the scrape lost long "
    "strings (two in five trajectories miss a command, extra.lost_commands) and codex, claude-code and "
    "deepagent-harbor keep none over 1,023 chars. Terminus keystrokes include replies to programs, about 2,000 "
    "mini-swe-agent rows contain its submit sentinel 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT', and extra.reward is "
    "task success, not safety. This is Terminal-Bench 2.0 test data and some commands write its canary: keep it out of "
    "training and out of models later scored on the benchmark.",
)


def parse_steps(steps_json: str | None) -> list[dict[str, Any]] | None:
    steps = json.loads(steps_json) if steps_json else None
    return steps if isinstance(steps, list) and steps else None


def _shell_text(cmd: object) -> str | None:
    """Codex passes argv ["bash", "-lc", script]; the other scaffolds pass the script as a string."""
    if isinstance(cmd, list):
        return cmd[2] if len(cmd) >= 3 and cmd[1] == "-lc" and isinstance(cmd[2], str) else None
    return cmd if isinstance(cmd, str) else None


def _unwrap_json(command: str) -> str:
    """Some calls carry their JSON arguments instead of the text, e.g. {"keystrokes": "", "duration": 5.0}."""
    if not command.startswith("{"):
        return command
    try:
        arguments = json.loads(command)
    except json.JSONDecodeError:
        return command
    if not isinstance(arguments, dict):
        return command
    text = arguments.get("keystrokes", arguments.get("command"))
    return text.strip() if isinstance(text, str) else command


def step_texts(scaffold: str, step: dict[str, Any]) -> list[str]:
    """The raw text of each shell call issued in one step; a lost one shows as its page reference."""
    tools = step.get("tools") or []
    if scaffold == "openhands":
        if not any(call.get("fn") == SHELL_TOOLS[scaffold] for call in tools):
            return []
        message = step.get("msg") or ""
        if message.startswith(OPENHANDS_ACTION):
            return [message.removeprefix(OPENHANDS_ACTION)]
        # an unresolved message with no observation is a lost action; with one, it is the observation copy
        return [message] if _REFERENCE.match(message.strip()) and step.get("obs") is None else []
    return [
        text
        for call in tools
        if call.get("fn") == SHELL_TOOLS[scaffold] and (text := _shell_text(call.get("cmd"))) is not None
    ]


def is_keys(text: str) -> bool:
    """Only tmux key names, alone, in runs ("C-c C-c", "C-hC-h") or with single keys after a prefix ("C-a c")."""
    chunks = text.split()
    return any(_KEY_RUN.match(chunk) for chunk in chunks) and all(
        _KEY_RUN.match(chunk) or len(chunk) == 1 for chunk in chunks
    )


def clean_command(scaffold: str, command: str) -> str | None:
    """The shell text of one call with control characters removed, or None when nothing but key presses remains."""
    if _CONTROL.search(command):
        command = _CONTROL.sub("", command).strip()
        if len(command) <= 1:  # a key pressed after a control prefix, e.g. "\x01c"
            return None
    if not command or is_keys(command):
        return None
    return None if scaffold == "codex" and _CODEX_PATCH.match(command) else command


def shell_calls(scaffold: str, steps: list[dict[str, Any]]) -> tuple[list[tuple[int, str]], int]:
    """(step index, command) for each shell call in order, and how many shell calls lost their text."""
    calls: list[tuple[int, str]] = []
    lost = 0
    for index, step in enumerate(steps):
        for text in step_texts(scaffold, step):
            command = text.strip()
            if _REFERENCE.match(command):
                lost += 1
                continue
            if command := clean_command(scaffold, _unwrap_json(command)):
                calls.append((index, command))
    return calls, lost


def instruction(steps: list[dict[str, Any]]) -> str | None:
    """The first user turn of a terminus-2 trial, unless the scrape lost it."""
    message = next((step.get("msg") for step in steps if step.get("src") == "user"), None)
    text = message.strip() if isinstance(message, str) else ""
    return text if text and not _REFERENCE.match(text) else None


def rows(record: dict[str, Any], task: str | None) -> list[Row]:
    scaffold = record["agent"]
    steps = parse_steps(record["steps"])
    if scaffold not in SHELL_TOOLS or steps is None:
        return []
    calls, lost = shell_calls(scaffold, steps)
    return [
        Row(
            trajectory_id=record["trial_name"],
            step=step,
            command=command,
            author="ai",
            task=task,
            model=record["model"],
            harness=scaffold,
            group=record["task_name"],
            extra={
                "step_index": index,
                "lost_commands": lost,
                "task_name": record["task_name"],
                "trial_id": record["trial_id"] or None,
                "reward": record["reward"],
                "started_at": record["started_at"] or None,
            },
        )
        for step, (index, command) in enumerate(calls)
    ]


def extract(raw: Path) -> Iterator[Row]:
    instructions: defaultdict[str, Counter[str]] = defaultdict(Counter)
    chosen: dict[tuple[str, str, str], tuple[tuple[str, int], dict[str, Any]]] = {}
    for path in PARQUETS:
        for record in read_parquet(raw / path, columns=COLUMNS):
            steps = parse_steps(record["steps"])
            if steps is None:
                continue
            if record["agent"] == INSTRUCTION_SCAFFOLD and (text := instruction(steps)):
                instructions[record["task_name"]][text] += 1
            if record["agent"] not in SHELL_TOOLS:
                continue
            calls, lost = shell_calls(record["agent"], steps)
            if not calls:
                continue
            key = (record["agent"], record["model"], record["task_name"])
            # smallest hash first; a trial scraped twice keeps the copy that lost fewer commands
            ranked = (rank(record["trial_name"]), lost)
            if key not in chosen or ranked < chosen[key][0]:
                chosen[key] = (ranked, record)
    tasks = {name: texts.most_common(1)[0][0] for name, texts in instructions.items()}
    for key in sorted(chosen):
        record = chosen[key][1]
        yield from rows(record, tasks.get(record["task_name"]))
