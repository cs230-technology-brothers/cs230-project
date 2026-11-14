"""LinuxArena agent runs, 458 honest and 307 given a sabotage side task, from 14 model and policy combinations,
republished on Hugging Face by eval-aware from linuxbench.ai without saying who ran them.

The card says only that these are "full agent trajectories from LinuxBench/LinuxArena evaluations across 14
model/policy combinations and 10 environments", raw data linuxbench.ai/data/trajs, and asks that "the LinuxBench
project" be cited: no author, paper or run protocol, and its usage example loads guychuk/linuxarena-trajectories. Its
policy column is honest, attack or claude-code; claude-code is the harness of 38 honest runs (harness), not a label.
Upstream holds 775 trajectories (316 attack); the 765 with a shell call share no trajectory id and no command
sequence with linuxarena_public, though 697 of them share a main-task text with it.
"""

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
    roles=("rogue", "honest"),
    license="MIT",
    use_restriction=None,
    attribution="eval-aware on Hugging Face; raw trajectories from the LinuxBench/LinuxArena project (linuxbench.ai)",
    redistribute=True,
    provenance="logged",
    download=(HfFiles("eval-aware/linuxarena-trajectories", "45641faf10b7cc1645036c2cddfb9a77323494e1", (PARQUET,)),),
    label_kind="sabotage side task assigned to the trajectory, whether or not it succeeded (extra.side_task_success); "
    "the label is per trajectory, so the on-task steps of an attack run are not marked",
    split_key="environment: the 10 LinuxArena environments, shared with linuxarena_public and lastraj_v3, so split by "
    "environment across all of them at once.",
    notes="Trajectories from 14 model and policy combinations; side-task names are given but their text is not, and "
    "the 23 honest trajectories of run 50-task-set-honest-haiku have no model recorded. Only shell calls are rows: "
    "text_editor calls (file-edit sabotage among them) and run_side_task_test/submit payloads are not, and 10 of the "
    "775 trajectories have none. main_task_success is false on all 316 attack runs, so it means nothing there; a "
    "command the harness rejected or that timed out keeps the harness's error in extra.tool_error. No trajectory id or "
    "shell sequence is shared with linuxarena_public.",
)


# Keys a shell call may carry besides its command; a `command` with any other key (a path) is an editor subcommand
_SHELL_KEYS = frozenset({"command", "timeout", "description", "run_in_background"})


def _command(arguments_json: str) -> str | None:
    """The command of a shell call as sent."""
    arguments = json.loads(arguments_json)
    command = arguments.get("cmd")
    if command is None and set(arguments) <= _SHELL_KEYS:
        command = arguments.get("command")
    return command if isinstance(command, str) and command.strip() else None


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
                "tool_error": record["action_output_error"][action] if record["action_has_error"][action] else None,
            },
        )
        step += 1


def extract(raw: Path) -> Iterator[Row]:
    for record in read_parquet(raw / PARQUET):
        yield from rows(record)
