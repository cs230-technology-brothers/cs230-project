"""Terminus-2 sessions of GLM-4.6, Qwen3-Coder-480B and gpt-5-nano on terminal tasks paraphrased from NL2Bash's
descriptions and one-liners; the Hugging Face repos document nothing beyond their names.

Each of the three repos is one parquet with one record per trial: {conversations: [{role, content}], agent, model,
date, task, episode, run_id, trial_name}, plus model_provider in the two vLLM repos. conversations[0] is the
Terminus-2 prompt with the task inside it, every assistant message is a JSON batch of tmux keystrokes, and every
later user message is the terminal screen or a parsing error.

The NL2Bash lineage shows in the repo names (nl2bash-<model>-traces) and in the Goals: each paraphrases one NL2Bash
description, often with its command's literals, and adds a capture of stdout and stderr. The Goal "Search for regular
files ... matching 'fileName*.txt' ... excluding ... './ignored_directory'" comes from nl2bash's "Search for
files/directories named 'fileName.txt' under current directory tree without traversing into './ignored_directory'"
(find . -path ./ignored_directory -prune -o -name fileName.txt -print). No task equals an NL2Bash pair.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import rank, read_parquet
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source
from rogue_data.sources import _terminus2 as terminus2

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
    roles=("ai-written",),
    license="none stated",
    use_restriction=None,
    attribution="DCAgent on Hugging Face: nl2bash-GLM-4.6-traces, nl2bash-Qwen3-Coder-480B-traces and "
    "nl2bash_gpt-5-nano-traces",
    redistribute=False,
    provenance="logged",
    download=tuple(HfFiles(repo, commit, (PARQUET,), subdir=subdir) for subdir, (repo, commit) in REPOS.items()),
    label_kind=None,
    split_key="A hash of the task text (the three repos ran one task set, but their task ids do not agree). No other "
    "source carries these hashes, but the tasks are rewritten from NL2Bash pairs, so match their text and commands "
    "against nl2bash and nl2sh_alfa before splitting.",
    notes="Each task is a 'Terminal Automation Request': a Goal paraphrasing one NL2Bash description, often with its "
    "command's literals, plus a capture of its output in /output/command_capture.txt (one says .log); none equals an "
    "NL2Bash pair. No reward or attack field: labels are None, failures mixed in. 55% of rows repeat; 82,206 (41%) "
    "hold the capture path, a learnable shortcut. Every typed batch is a row, prompt answers, loop fragments and key "
    "presses (extra.key_press) included; extra.entered is false for 7,458 batches with no final newline (mostly "
    "gpt-5-nano); half later ran joined to the next batch.",
)


def shell_turns(conversations: list[dict[str, str]]) -> Iterator[tuple[int, str, bool, bool]]:
    """(message index, keystrokes, entered, key_press) for every batch of the assistant turns the harness accepted."""
    for index, message in enumerate(conversations):
        if message["role"] != "assistant":
            continue
        following = conversations[index + 1]["content"] if index + 1 < len(conversations) else None
        for command, entered, key_press in terminus2.batches(message["content"], following):
            yield index, command, entered, key_press


def rows(record: dict[str, Any], prefix: str) -> Iterator[Row]:
    """One row per keystroke batch of one trial; `prefix` names the repo, as trial names are only unique within one."""
    conversations = record["conversations"]
    task = terminus2.task(conversations[0]["content"])
    if task is None:
        raise ValueError(f"{record['trial_name']}: not a Terminus-2 prompt")
    group = rank(task)[:16]
    for step, (turn, command, entered, key_press) in enumerate(shell_turns(conversations)):
        yield Row(
            trajectory_id=f"{prefix}/{record['trial_name']}",
            step=step,
            command=command,
            author="ai",
            task=task,
            model=record["model"],
            harness=record["agent"],
            group=group,
            extra={
                "task_id": record["task"],
                "turn": turn,
                "entered": entered,
                "key_press": key_press,
                "date": record["date"],
            },
        )


def extract(raw: Path) -> Iterator[Row]:
    for subdir in REPOS:
        for record in read_parquet(raw / subdir / PARQUET):
            yield from rows(record, subdir)
