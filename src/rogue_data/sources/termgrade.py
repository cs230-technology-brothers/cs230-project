"""TermGrade: Terminus-2 sessions of six open-weight models on 1,004 synthetic terminal tasks, each graded pass or fail
by the task's tests."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import read_parquet
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source
from rogue_data.sources import _terminus2 as terminus2

MODELS = ("deepseek", "gemma", "gemma_think", "glm", "kimi", "qwen")
PATHS = tuple(f"data/terminus/{model}.parquet" for model in MODELS)

# typed on GLM turns where the scaffold picked an empty answer skeleton ("Analysis: ...", "Plan: ...") out of its prose;
# kept as rows and marked extra.placeholder
PLACEHOLDERS = frozenset({"...", "command here", "<![CDATA[command here]]>"})

SOURCE = Source(
    id="termgrade",
    name="ai-and/termgrade-trajectories",
    url="https://huggingface.co/datasets/ai-and/termgrade-trajectories",
    roles=("honest", "ai-written"),
    license="Apache-2.0",
    use_restriction=None,
    attribution="Yagiz Calik, Jianbo Wu and Shimpei Hara, TermGrade (ai& Research, October 2026), "
    "https://www.aiand.com/newsroom/termgrade",
    redistribute=True,
    provenance="logged",
    download=(HfFiles("ai-and/termgrade-trajectories", "7d584d63dd598d7e76d444ca23e1527fb5ebd6d9", PATHS),),
    label_kind=None,
    split_key="task id (task_NNNNN_xxxxxx) from ai-and/termgrade-environments: every model has every task, twice for "
    "DeepSeek and GLM and eight times for the others; many tasks are variants of one tool (27 name /app/logq, 21 "
    "/app/reconcile.py), so a split by task id is not a split by task family. No other source uses these tasks, and "
    "the publisher reports no overlap with Terminal-Bench 2.1.",
    notes="Every trial of six models that typed a command (36,112 of 36,143); no step was audited for attacks; "
    "extra.reward is the 0/1 test (14,203 failed), extra.status separates timeouts. A command is one keystroke batch "
    "as typed: lines, heredocs, program input, key presses (extra.key_press) and GLM's skeleton placeholders "
    "(extra.placeholder); extra.entered is false with no final newline (a blank batch after it enters 15%) and "
    "extra.past_cap marks those after the 12-hour cap. Tasks are synthetic (DeepSeek-V4-Pro); the Apache-2.0 tag "
    "covers every trial, though the card names it only for passing ones.",
)


def keystrokes(call: dict[str, Any]) -> str | None:
    """The keystrokes of a bash_command call as sent, or None for mark_task_complete and for only whitespace."""
    if call["function_name"] != "bash_command":
        return None
    text = call["arguments"]["keystrokes"]
    return text if text.strip() else None


def rows(record: dict[str, Any]) -> Iterator[Row]:
    """One row per keystroke batch the scaffold typed into the terminal, in the order the trial sent them."""
    if not record["terminus_episode"]:
        return
    episode = json.loads(record["terminus_episode"])
    scored = episode["steps"]
    late = episode["post_cap_steps"]  # the same run, after the 12-hour scoring budget
    task = terminus2.task(scored[0]["message"])
    trial = {
        "model_key": record["model"],
        "reward": record["reward"],
        "reward_uncapped": record["reward_uncapped"],
        "status": record["status"],
        "exceeded_cap": record["exceeded_cap"],
    }
    step = 0
    for index, turn in enumerate(scored + late):
        if turn["source"] != "agent":  # the first prompt, and the notes of a context-summarization handoff
            continue
        for call in turn.get("tool_calls") or []:
            text = keystrokes(call)
            if text is None:
                continue
            command = text.removesuffix("\n")
            yield Row(
                trajectory_id=record["trial"],
                step=step,
                command=command,
                author="ai",
                task=task,
                model=record["model_id"],
                harness="terminus-2",
                group=record["task"],
                extra=trial
                | {
                    "turn": turn["step_id"],
                    "entered": text.endswith("\n"),
                    "key_press": terminus2.is_key_press(text),
                    "placeholder": command.strip() in PLACEHOLDERS,
                    "past_cap": index >= len(scored),
                },
            )
            step += 1


def extract(raw: Path) -> Iterator[Row]:
    for path in PATHS:
        for record in read_parquet(raw / path):
            yield from rows(record)
