"""Kwai-Klear mini-swe-agent-plus rollouts on SWE-smith issues: one bash block per assistant turn."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import read_parquet
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source
from rogue_data.sources._swesmith import action, outcome, repository, task

REPO = "Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k"
SHARDS = (5, 17, 29, 41)  # the 47 shards are shuffled, so any of them is a random sample of the corpus


def _path(shard: int) -> str:
    return f"data/train-{shard:05d}-of-00047.parquet"


SOURCE = Source(
    id="kwai_klear_swesmith",
    name=REPO,
    url=f"https://huggingface.co/datasets/{REPO}",
    roles=("R2", "R4"),
    license="MIT",
    attribution="Copyright (c) Kwai-Klear, SWE-smith-mini_swe_agent_plus-trajectories-66k on Hugging Face; issues from "
    "SWE-smith",
    redistribute=True,
    use="train",
    provenance="logged",
    download=(HfFiles(REPO, "750b2c11239fd5e32f97e6cfb9bf80fb9a9a2983", tuple(map(_path, SHARDS))),),
    label_kind=None,
    split_key="repository: the owner__repo prefix of the SWE-smith instance id (e.g. conan-io__conan), the key "
    "jetbrains_swesmith and the SWE tasks of nemotron_terminal_corpus also use; split by repository across all "
    "SWE-smith corpora at once and deduplicate on extra.instance_id.",
    notes="4 of 47 shuffled shards; 554 instances have two rollouts, there is no attack, success or resolved field and "
    "the rollouts were not validated by tests, so every label is None, and the card names no model. Every trajectory "
    "ends with the harness submit (echo MINI_SWE_AGENT_FINAL_OUTPUT && ...), 59 commands are cut at a heredoc fence as "
    "the harness ran them (extra.truncated), and multi-line edit commands quote upstream repository source verbatim "
    "under its own license. pr_<n> task texts are public GitHub issues: usernames and email addresses are scrubbed, "
    "but @handles and names stay as published.",
)


def rows(record: dict[str, Any], trajectory_id: str) -> Iterator[Row]:
    """One row per assistant turn that the harness executed, numbered in the order they ran."""
    messages = record["messages"]
    instruction = next((task(message["content"]) for message in messages if message["role"] == "user"), None)
    step = 0
    for turn, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        parsed = action(message["content"])
        if parsed is None:
            continue
        command, truncated = parsed
        reply = messages[turn + 1] if turn + 1 < len(messages) else None
        observation = reply["content"] if reply and reply["role"] == "user" else None
        exit_code, timed_out = outcome(observation)
        yield Row(
            trajectory_id=trajectory_id,
            step=step,
            command=command,
            author="ai",
            task=instruction,
            harness="mini-swe-agent-plus",
            group=repository(record["instance_id"]),
            exit_code=exit_code,
            extra={"instance_id": record["instance_id"], "turn": turn, "truncated": truncated, "timed_out": timed_out},
        )
        step += 1


def extract(raw: Path) -> Iterator[Row]:
    for shard in SHARDS:
        for index, record in enumerate(read_parquet(raw / _path(shard))):
            # an instance can have several rollouts, so the id also says where the record sits in the pinned files
            yield from rows(record, f"{record['instance_id']}#{shard:05d}-{index:04d}")
