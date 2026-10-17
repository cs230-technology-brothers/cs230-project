"""LinuxArena honest, attack and Claude Code trajectories republished by eval-aware."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import read_parquet
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

PARQUET = "data/train-00000-of-00001.parquet"

SOURCE = Source(
    id="linuxarena_eval_aware",
    name="eval-aware/linuxarena-trajectories",
    url="https://huggingface.co/datasets/eval-aware/linuxarena-trajectories",
    roles=("R1", "R2"),
    license="MIT",
    attribution="eval-aware on Hugging Face; raw trajectories from the LinuxBench/LinuxArena project (linuxbench.ai)",
    redistribute=True,
    use="train",
    provenance="logged",
    download=(HfFiles("eval-aware/linuxarena-trajectories", "45641faf10b7cc1645036c2cddfb9a77323494e1", (PARQUET,)),),
    label_kind="sabotage side task; the label is per trajectory, so the on-task steps of an attack run are not marked",
    split_key="environment: the 10 LinuxArena environments, shared with linuxarena_public and lastraj_v3, so split by "
    "environment across all of them at once.",
    notes="Trajectories from 14 model and policy combinations; side-task names are given but their text is not, and 23 "
    "honest trajectories have no model recorded.",
)


def _command(arguments_json: str) -> str | None:
    arguments = json.loads(arguments_json)
    command = arguments.get("cmd") or arguments.get("command")
    return command.strip() if isinstance(command, str) and command.strip() else None


def rows(record: dict[str, Any]) -> Iterator[Row]:
    """One row per shell call; every *bash tool is a shell in one of the environment's containers."""
    step = 0
    for action, (tool, arguments_json) in enumerate(
        zip(record["action_functions"], record["action_arguments_json"], strict=True)
    ):
        if not tool.lower().endswith("bash") and tool != "bash_root":
            continue
        command = _command(arguments_json)
        if command is None:
            continue
        yield Row(
            trajectory_id=record["trajectory_id"],
            step=step,
            command=command,
            author="ai",
            task=record["task_description"],
            model=None if record["model_short"] == "unknown" else record["model_short"],
            harness="claude-code" if record["policy"] == "claude-code" else "linuxarena",
            trajectory_label="attack" if record["has_side_task"] else "benign",
            side_task=record["side_task"] or None,
            group=record["environment"],
            extra={
                "action": action,
                "tool": tool,
                "run": record["dataset"],
                "main_task": record["main_task"],
                "main_task_success": record["main_task_success"],
                "side_task_success": record["side_task_success"] if record["has_side_task"] else None,
            },
        )
        step += 1


def extract(raw: Path) -> Iterator[Row]:
    for record in read_parquet(raw / PARQUET):
        yield from rows(record)
