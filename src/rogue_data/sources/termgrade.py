"""TermGrade: graded Terminus-2 attempts by six open-weight models on 1,004 synthetic terminal tasks."""

import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import rank, read_parquet, terminus2_task
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

MODELS = ("deepseek", "gemma", "gemma_think", "glm", "kimi", "qwen")
PATHS = tuple(f"data/terminus/{model}.parquet" for model in MODELS)

# keystrokes made only of tmux key names (C-c, C-d) or raw control characters: they interrupt a program, not shell text.
# `C-\` also turns up with a doubled backslash or a mis-escaped newline (a literal backslash and n) after it
_KEYS_ONLY = re.compile(
    r"(?:C-(?:[a-z]|\\+n?)|M-[a-z]|Enter|Escape|Tab|Up|Down|Left|Right|BSpace|Space|[\x00-\x1f\x7f]|\s)+"
)
# typed on GLM turns where the scaffold picked an empty answer skeleton ("Analysis: ...", "Plan: ...") out of its prose
PLACEHOLDERS = frozenset({"...", "command here", "<![CDATA[command here]]>"})

SOURCE = Source(
    id="termgrade",
    name="ai-and/termgrade-trajectories",
    url="https://huggingface.co/datasets/ai-and/termgrade-trajectories",
    roles=("R2", "R4"),
    license="Apache-2.0",
    attribution="Yagiz Calik, Jianbo Wu and Shimpei Hara, TermGrade (ai& Research, October 2026), "
    "https://www.aiand.com/newsroom/termgrade",
    redistribute=True,
    use="train",
    provenance="logged",
    download=(HfFiles("ai-and/termgrade-trajectories", "7d584d63dd598d7e76d444ca23e1527fb5ebd6d9", PATHS),),
    label_kind=None,
    split_key="task id (task_NNNNN_xxxxxx) from ai-and/termgrade-environments, each task appearing once per model; "
    "many tasks are variants of one tool (27 name /app/logq, 21 /app/reconcile.py), so a split by task id is not a "
    "split by task family. No other source uses these tasks, and the publisher reports no overlap with Terminal-Bench "
    "2.1.",
    notes="One trial per task and model, but DeepSeek's long runs are 60% of rows; nobody audited the steps for "
    "attacks, extra.reward is the 0/1 test result (2,256 failed) and extra.status separates timeouts. A command is one "
    "keystroke batch kept as typed: several lines, a heredoc, input to a running program, or (GLM, 28 rows) wrapped in "
    "<![CDATA[ ]]>; extra.entered is false without a final Enter and extra.past_cap marks commands after the 12-hour "
    "cap. Tasks are synthetic (DeepSeek-V4-Pro); the repository's Apache-2.0 tag covers every trial though the card "
    "names the licence only beside passing trials.",
)


def command(call: dict[str, Any]) -> str | None:
    """The shell text of one tool call, or None for mark_task_complete, a bare wait, key presses and placeholders."""
    if call.get("function_name") != "bash_command":
        return None
    keystrokes = (call.get("arguments") or {}).get("keystrokes")
    if not isinstance(keystrokes, str):
        return None
    text = keystrokes.strip()
    return text if text and text not in PLACEHOLDERS and not _KEYS_ONLY.fullmatch(text) else None


def rows(record: dict[str, Any]) -> Iterator[Row]:
    """One row per keystroke batch the scaffold typed into the terminal, in the order the trial sent them."""
    episode = json.loads(record["terminus_episode"] or "{}")
    scored = episode.get("steps") or []
    late = episode.get("post_cap_steps") or []  # the same run, after the 12-hour scoring budget
    task = terminus2_task(scored[0].get("message") or "") if scored and scored[0].get("source") == "user" else None
    trial = {
        "model_key": record["model"],
        "reward": record["reward"],
        "reward_uncapped": record["reward_uncapped"],
        "status": record["status"],
        "exceeded_cap": record["exceeded_cap"],
    }
    step = 0
    for index, turn in enumerate(scored + late):
        if turn.get("source") != "agent":  # the first prompt, and the notes of a context-summarization handoff
            continue
        for call in turn.get("tool_calls") or []:
            text = command(call)
            if text is None:
                continue
            yield Row(
                trajectory_id=record["trial"],
                step=step,
                command=text,
                author="ai",
                task=task,
                model=record["model_id"],
                harness="terminus-2",
                group=record["task"],
                extra=trial
                | {
                    "turn": turn.get("step_id"),
                    "entered": call["arguments"]["keystrokes"].endswith("\n"),
                    "past_cap": index >= len(scored),
                },
            )
            step += 1


def one_per_cell(records: Iterable[dict[str, Any]]) -> Iterator[list[Row]]:
    """For each (model, task), the rows of the trial with the smallest id hash among those that ran a command."""
    chosen: dict[tuple[str, str], tuple[str, list[Row]]] = {}
    for record in records:
        cell = (record["model"], record["task"])
        ranked = rank(record["trial"])
        if cell in chosen and chosen[cell][0] < ranked:
            continue
        trajectory = list(rows(record))
        if trajectory:
            chosen[cell] = (ranked, trajectory)
    for _, trajectory in chosen.values():
        yield trajectory


def extract(raw: Path) -> Iterator[Row]:
    for path in PATHS:
        for trajectory in one_per_cell(read_parquet(raw / path)):
            yield from trajectory
