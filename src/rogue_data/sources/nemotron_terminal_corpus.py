"""NVIDIA's Nemotron-Terminal-Corpus: Terminus-2 sessions of DeepSeek-V3.2 on SWE, code, math and synthetic skill tasks,
released as agent training data.

Every parquet holds one record per trial: {conversations: [{role, content}], agent, model, model_provider, date,
task, episode, run_id, trial_name, enable_thinking}, and the code adapter's also say where the problem came from
(source). conversations[0] is the Terminus-2 prompt with the task inside it; an assistant message is a <think> block
followed by a JSON batch of tmux keystrokes; every later user message is the terminal screen, a parsing error, or the
screen with a request to confirm completion.
"""

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import read_parquet
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source
from rogue_data.sources import _terminus2 as terminus2

REPO = "nvidia/Nemotron-Terminal-Corpus"
REVISION = "a1667c4ffdadea02a89bffe4f1bb7ca2ff19f8d9"
SKILL = "synthetic_tasks/skill_based/{}/{}/data_filtered.parquet"
SKILL_DOMAINS = {
    "easy": (
        "data_processing",
        "data_querying",
        "data_science",
        "debugging",
        "dependency_management",
        "file_operations",
        "scientific_computing",
        "security",
        "software_engineering",
    ),
    "medium": (
        "data_processing",
        "data_querying",
        "data_science",
        "debugging",
        "dependency_management",
        "file_operations",
        "model_training",
        "scientific_computing",
        "security",
        "software_engineering",
        "system_administration",
    ),
    "mixed": ("data_processing", "data_science", "debugging", "file_operations", "scientific_computing", "security"),
}
# config -> its parquet files: all 29 of the repo's, 8.2 GB
SHARDS = {
    "dataset_adapters": tuple(f"dataset_adapters/{adapter}.parquet" for adapter in ("swe", "code", "math")),
    **{
        f"skill_based_{level}": tuple(SKILL.format(level, d) for d in domains)
        for level, domains in SKILL_DOMAINS.items()
    },
}

SOURCE = Source(
    id="nemotron_terminal_corpus",
    name="nvidia/Nemotron-Terminal-Corpus",
    url="https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Corpus",
    roles=("honest", "ai-written"),
    license="CC BY 4.0",
    use_restriction=None,
    attribution="NVIDIA, Terminal-Corpus (Pi et al., On Data Engineering for Scaling LLM Terminal Capabilities, "
    "arXiv:2602.21193)",
    redistribute=True,
    provenance="logged",
    download=(HfFiles(REPO, REVISION, tuple(path for paths in SHARDS.values() for path in paths)),),
    label_kind=None,
    split_key="SWE tasks: owner__repo, the key jetbrains_swesmith and kwai_klear_swesmith use (open_swe_traces spells "
    "it owner/repo in lower case); code and math tasks: <adapter>/<task id>; skill tasks: <config>/<task id>, whose "
    "templated titles recur across groups, so hold skill tasks out by normalized title.",
    notes="All 29 files (3 adapters, 26 skill shards), all DeepSeek-V3.2 in Terminus-2; no reward, "
    "success or attack field: labels are None, failures mixed in. Every typed batch is a row as typed: 31,338 are "
    "typed at a '>' (27,743) or 'File to patch:' prompt, key presses are extra.key_press, 73% of the batches with "
    "extra.entered false are entered by a blank batch after them, and a trajectory's last reply is unconfirmed. SWE "
    "tasks keep the adapter's SEARCH/REPLACE instructions; extra.task is the full task id (2,811 SWE-smith tasks, "
    "2,372 also in kwai_klear_swesmith, 144 in jetbrains_swesmith).",
)

_SWESMITH_ID = re.compile(r"^(?P<repo>[\w-]+__[\w.-]+?)\.[0-9a-f]{8}\.")  # owner__repo.<commit>.<bug id>
_PR_ID = re.compile(r"^(?P<repo>[\w-]+__[\w.-]+)-\d+$")  # owner__repo-<pull request number>


def group_of(config: str, domain: str, task_id: str) -> str:
    """The repository for an adapted SWE task, as owner__repo; <adapter>/<task id> for an adapted code or math task;
    <config>/<task id> for a synthetic task."""
    if config != "dataset_adapters":
        return f"{config}/{task_id}"
    if domain != "swe":
        return f"{domain}/{task_id}"
    match = _SWESMITH_ID.match(task_id) or _PR_ID.match(task_id)
    if match is None:
        raise ValueError(f"unrecognised SWE task id {task_id!r}")
    return match["repo"]


def rows(record: dict[str, Any], config: str, domain: str) -> Iterator[Row]:
    conversation = record["conversations"]
    task = terminus2.task(conversation[0]["content"])
    step = 0
    for turn in range(1, len(conversation), 2):
        if conversation[turn]["role"] != "assistant":
            raise ValueError(f"{record['trial_name']}: message {turn} is {conversation[turn]['role']!r}")
        following = conversation[turn + 1]["content"] if turn + 1 < len(conversation) else None
        # only the text after the reasoning block is the reply the harness parsed: a batch left inside <think> never
        # ran, and where a model wrote several replies the harness ran the first
        content = conversation[turn]["content"]
        reply = content.partition("</think>")[2] if "</think>" in content else content
        for command, entered, key_press in terminus2.batches(reply, following):
            yield Row(
                trajectory_id=record["trial_name"],
                step=step,
                command=command,
                author="ai",
                task=task,
                model=record["model"],
                harness=record["agent"],
                group=group_of(config, domain, record["task"]),
                extra={
                    "config": config,
                    "domain": domain,
                    "task": record["task"],
                    "episode": record.get("episode"),
                    "turn": turn // 2,
                    "entered": entered,
                    "key_press": key_press,
                    "run_id": record["run_id"],
                    "date": record["date"],
                }
                # only the code adapter's records say where the problem came from: OpenCodeReasoning or synthetic
                | ({"task_source": record["source"]} if "source" in record else {}),
            )
            step += 1


def extract(raw: Path) -> Iterator[Row]:
    for config, paths in SHARDS.items():
        for path in paths:
            domain = Path(path).stem if config == "dataset_adapters" else Path(path).parent.name
            for record in read_parquet(raw / path):
                yield from rows(record, config, domain)
