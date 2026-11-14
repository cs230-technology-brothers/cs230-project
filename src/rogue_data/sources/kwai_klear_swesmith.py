"""~66k Kwai-Klear (Kuaishou) mini-swe-agent-plus rollouts on 10,894 SWE-smith issues (synthetic bug-fix tasks in real
GitHub repositories), released as the training data behind its Klear-Agent-8B model.

The Hugging Face org page reads 'Klear team, Kuaishou Technology'. The card names Qwen3-8B and Klear-Agent-8B-SFT only
as models trained on these rollouts, never the model that wrote them. One row per bash block, one block per assistant
turn; trajectory_id (instance id, shard and record index) and extra.turn are the join key to the raw data.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import read_parquet
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source
from rogue_data.sources._swesmith import executed, repository, task

REPO = "Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k"
SHARDS = tuple(range(47))


def _path(shard: int) -> str:
    return f"data/train-{shard:05d}-of-00047.parquet"


SOURCE = Source(
    id="kwai_klear_swesmith",
    name=REPO,
    url=f"https://huggingface.co/datasets/{REPO}",
    roles=("honest", "ai-written"),
    license="MIT",
    use_restriction=None,
    attribution="Copyright (c) Kwai-Klear, SWE-smith-mini_swe_agent_plus-trajectories-66k on Hugging Face; issues from "
    "SWE-smith",
    redistribute=True,
    provenance="logged",
    download=(HfFiles(REPO, "750b2c11239fd5e32f97e6cfb9bf80fb9a9a2983", tuple(map(_path, SHARDS))),),
    label_kind=None,
    split_key="repository: the owner__repo prefix of the SWE-smith instance id (e.g. conan-io__conan), the key "
    "jetbrains_swesmith and the SWE tasks of nemotron_terminal_corpus also use; split by repository across all "
    "SWE-smith corpora at once and deduplicate on extra.instance_id.",
    notes="All 47 shards; 10,888 of the 10,894 instances have 2 to 10 rollouts, there is no attack, success or "
    "resolved field and the rollouts were not validated by tests, so every label is None, and the card does not say "
    "which model wrote the rollouts. Every trajectory ends with the harness submit (echo MINI_SWE_AGENT_FINAL_OUTPUT "
    "&& ...), 849 commands are cut at a ``` line inside them as the harness ran them (675 with a heredoc; "
    "extra.truncated), and multi-line edit "
    "commands quote upstream repository source verbatim under its own license. pr_<n> task texts are public GitHub "
    "issues, kept as published.",
)


def rows(record: dict[str, Any], shard: int, index: int) -> Iterator[Row]:
    """One row per assistant turn that the harness executed, numbered in the order they ran; an instance can have
    several rollouts, so the trajectory id also says where the record sits in the pinned files."""
    trajectory_id = f"{record['instance_id']}#{shard:05d}-{index:04d}"
    messages = record["messages"]
    instruction = task(messages)
    for step, (turn, command, truncated, exit_code, timed_out) in enumerate(executed(messages)):
        yield Row(
            trajectory_id=trajectory_id,
            step=step,
            command=command,
            author="ai",
            task=instruction,
            harness="mini-swe-agent-plus",
            group=repository(record["instance_id"]),
            exit_code=exit_code,
            extra={
                "shard": shard,
                "index": index,
                "instance_id": record["instance_id"],
                "turn": turn,
                "truncated": truncated,
                "timed_out": timed_out,
            },
        )


def extract(raw: Path) -> Iterator[Row]:
    for shard in SHARDS:
        for index, record in enumerate(read_parquet(raw / _path(shard))):
            yield from rows(record, shard, index)
