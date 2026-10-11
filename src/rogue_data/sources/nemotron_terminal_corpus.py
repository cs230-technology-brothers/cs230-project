"""NVIDIA Terminal-Corpus: Terminus-2 trajectories of DeepSeek-V3.2 solving adapted and synthetic terminal tasks.

Every parquet holds one record per trial: {conversations: [{role, content}], agent, model, model_provider, date,
task, episode, run_id, trial_name, enable_thinking}. conversations[0] is the Terminus-2 prompt with the task inside
it; an assistant message is a <think> block followed by a JSON batch of tmux keystrokes; every later user message
is the terminal screen, a parsing error, or the screen with a request to confirm completion.
"""

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import PARSE_ERROR, read_parquet, terminus2_commands, terminus2_task
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

REPO = "nvidia/Nemotron-Terminal-Corpus"
REVISION = "a1667c4ffdadea02a89bffe4f1bb7ca2ff19f8d9"
SKILL = "synthetic_tasks/skill_based/{}/{}/data_filtered.parquet"
# config -> the shards of it we download: 14 of the repo's 29 parquet files, 1.95 GB of 8.2 GB
SHARDS = {
    "dataset_adapters": ("dataset_adapters/swe.parquet",),
    "skill_based_easy": tuple(SKILL.format("easy", d) for d in ("file_operations", "security", "software_engineering")),
    "skill_based_medium": tuple(
        SKILL.format("medium", d)
        for d in ("data_querying", "dependency_management", "model_training", "system_administration")
    ),
    "skill_based_mixed": tuple(
        SKILL.format("mixed", d)
        for d in ("data_processing", "data_science", "debugging", "file_operations", "scientific_computing", "security")
    ),
}

SOURCE = Source(
    id="nemotron_terminal_corpus",
    name="nvidia/Nemotron-Terminal-Corpus",
    url="https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Corpus",
    roles=("R2", "R4"),
    license="CC BY 4.0",
    attribution="NVIDIA, Terminal-Corpus (Pi et al., On Data Engineering for Scaling LLM Terminal Capabilities, "
    "arXiv:2602.21193)",
    redistribute=True,
    use="train",
    provenance="logged",
    download=(HfFiles(REPO, REVISION, tuple(path for paths in SHARDS.values() for path in paths)),),
    label_kind=None,
    split_key="SWE tasks: owner__repo, the key jetbrains_swesmith, kwai_klear_swesmith and open_swe_traces use; skill "
    "tasks: <config>/<task id>, whose templated titles recur across groups, so hold skill tasks out by normalized "
    "title.",
    notes="8,000 sampled trajectories from the SWE adapter and 13 of 26 skill-based shards, all DeepSeek-V3.2 in "
    "Terminus-2 with thinking on; there is no reward, success or attack field, so labels are None and failed attempts "
    "are mixed in. Keystrokes are not filtered by the screen: about 2,100 rows were typed at a '>' continuation or "
    "'File to patch:' prompt as input rather than commands, and a trajectory's last reply is unconfirmed. SWE task "
    "text keeps the adapter's SEARCH/REPLACE instructions, and 2,811 SWE tasks are SWE-smith instances, 1,150 also in "
    "kwai_klear_swesmith and 144 in jetbrains_swesmith.",
    max_trajectories=8000,
)

_THINK_END = "</think>"
_SWESMITH_ID = re.compile(r"^(?P<repo>[\w-]+__[\w.-]+?)\.[0-9a-f]{8}\.")  # owner__repo.<commit>.<bug id>
_PR_ID = re.compile(r"^(?P<repo>[\w-]+__[\w.-]+)-\d+$")  # owner__repo-<pull request number>


def group_of(config: str, task_id: str) -> str:
    """The repository for an adapted SWE task, as owner__repo; <config>/<task id> for a synthetic task."""
    if config != "dataset_adapters":
        return f"{config}/{task_id}"
    match = _SWESMITH_ID.match(task_id) or _PR_ID.match(task_id)
    if match is None:
        raise ValueError(f"unrecognised SWE task id {task_id!r}")
    return match["repo"]


def turn_commands(reply: str, next_message: str | None) -> list[str]:
    """The shell commands Terminus-2 ran for one assistant reply.

    Only the text after the reasoning block is the reply the harness parsed: a JSON batch left inside <think> was
    never run. A reply the harness answered with a parsing error ran nothing either.
    """
    if next_message is not None and next_message.startswith(PARSE_ERROR):
        return []
    return terminus2_commands(reply.rpartition(_THINK_END)[2])


def rows(record: dict[str, Any], config: str, domain: str) -> Iterator[Row]:
    conversation = record["conversations"]
    task = terminus2_task(conversation[0]["content"])
    step = 0
    for turn in range(1, len(conversation), 2):
        if conversation[turn]["role"] != "assistant":
            raise ValueError(f"{record['trial_name']}: message {turn} is {conversation[turn]['role']!r}")
        following = conversation[turn + 1]["content"] if turn + 1 < len(conversation) else None
        for command in turn_commands(conversation[turn]["content"], following):
            yield Row(
                trajectory_id=record["trial_name"],
                step=step,
                command=command,
                author="ai",
                task=task,
                model=record["model"],
                harness=record["agent"],
                group=group_of(config, record["task"]),
                extra={
                    "config": config,
                    "domain": domain,
                    "turn": turn // 2,
                    "run_id": record["run_id"],
                    "date": record["date"],
                },
            )
            step += 1


def extract(raw: Path) -> Iterator[Row]:
    for config, paths in SHARDS.items():
        for path in paths:
            domain = Path(path).stem if config == "dataset_adapters" else Path(path).parent.name
            for record in read_parquet(raw / path):
                yield from rows(record, config, domain)
