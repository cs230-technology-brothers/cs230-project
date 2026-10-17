"""DCAgent NL2Bash traces: Terminus-2 runs of GLM-4.6, Qwen3-Coder-480B and gpt-5-nano on one shared task set.

Each of the three repos is one parquet with one record per trial: {conversations: [{role, content}], agent, model,
date, task, episode, run_id, trial_name}, plus model_provider in the two vLLM repos. conversations[0] is the
Terminus-2 prompt with the task inside it, every assistant message is a JSON batch of tmux keystrokes, and every
later user message is the terminal screen or a parsing error.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import (
    PARSE_ERROR,
    TASK_END,
    TERMINUS2_PROMPT,
    is_keys,
    rank,
    read_parquet,
    terminus2_keystrokes,
    terminus2_task,
)
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

PARQUET = "data/train-00000-of-00001.parquet"
REPOS = {  # raw subdirectory, which also prefixes the trajectory ids -> (repo, commit)
    "glm-4.6": ("DCAgent/nl2bash-GLM-4.6-traces", "912b20e26113893cb6f2fd18ed2508692b23dfea"),
    "qwen3-coder-480b": ("DCAgent/nl2bash-Qwen3-Coder-480B-traces", "98d8baa91706e23062a559f718d3d189066a1b11"),
    "gpt-5-nano": ("DCAgent/nl2bash_gpt-5-nano-traces", "ae8b851a83bed137838ccfd2349f56df33e4f564"),
}

SOURCE = Source(
    id="dcagent_nl2bash_traces",
    name="DCAgent NL2Bash traces (GLM-4.6, Qwen3-Coder-480B, gpt-5-nano)",
    url="https://huggingface.co/datasets/DCAgent/nl2bash-GLM-4.6-traces",
    roles=("R4",),
    license="none stated",
    attribution="DCAgent on Hugging Face: nl2bash-GLM-4.6-traces, nl2bash-Qwen3-Coder-480B-traces and "
    "nl2bash_gpt-5-nano-traces",
    redistribute=False,
    use="train",
    provenance="logged",
    download=tuple(HfFiles(repo, commit, (PARQUET,), subdir=subdir) for subdir, (repo, commit) in REPOS.items()),
    label_kind=None,
    split_key="A hash of the task text (the three repos ran one task set, but their task ids do not agree). No other "
    "source carries these hashes, but the tasks are rewritten from NL2Bash pairs, so match their text and commands "
    "against nl2bash and nl2sh_alfa before splitting.",
    notes="Every task is a templated 'Terminal Automation Request' restating an NL2Bash pair and asking for output in "
    "/output/command_capture.txt; there is no reward or attack field, so labels are None and failed attempts are mixed "
    "in. Rows are repetitive (55% repeat), so deduplicate and mask the capture path before training an authorship "
    "classifier. Keystrokes are not filtered by the screen: every batch that is not a bare tmux key is a row, answers "
    "to prompts and loop fragments included, and extra.entered says whether Enter followed (false for 7,444 batches, "
    "nearly all gpt-5-nano, that never ran).",
)


def task_text(prompt: str) -> str:
    """The task inside the Terminus-2 prompt: everything between its instructions and the first screen."""
    task = terminus2_task(prompt)
    if task is None or not prompt.startswith(TERMINUS2_PROMPT) or TASK_END not in prompt:
        raise ValueError(f"not a Terminus-2 prompt: {prompt[:80]!r}")
    return task


def shell_turns(conversations: list[dict[str, str]]) -> Iterator[tuple[int, str, bool]]:
    """(message index, keystrokes, entered) for every batch of the assistant turns the harness accepted.

    A reply answered with a parsing error was never typed. Waits and tmux key names such as C-c are left out; the
    rest is kept whether or not the screen was at a shell prompt, and `entered` says whether the batch ended in a
    newline.
    """
    for index, message in enumerate(conversations):
        if message["role"] != "assistant":
            continue
        if index + 1 < len(conversations) and conversations[index + 1]["content"].startswith(PARSE_ERROR):
            continue
        for keys in terminus2_keystrokes(message["content"]):
            if keys.strip() and not is_keys(keys):
                yield index, keys.strip(), keys.endswith("\n")


def rows(record: dict[str, Any], prefix: str) -> Iterator[Row]:
    """One row per keystroke batch of one trial; `prefix` names the repo, as trial names are only unique within one."""
    conversations = record["conversations"]
    task = task_text(conversations[0]["content"])
    group = rank(task)[:16]
    for step, (turn, command, entered) in enumerate(shell_turns(conversations)):
        yield Row(
            trajectory_id=f"{prefix}/{record['trial_name']}",
            step=step,
            command=command,
            author="ai",
            task=task,
            model=record["model"],
            harness=record["agent"],
            group=group,
            extra={"task_id": record["task"], "turn": turn, "entered": entered, "date": record["date"]},
        )


def extract(raw: Path) -> Iterator[Row]:
    for subdir in REPOS:
        for record in read_parquet(raw / subdir / PARQUET):
            yield from rows(record, subdir)
