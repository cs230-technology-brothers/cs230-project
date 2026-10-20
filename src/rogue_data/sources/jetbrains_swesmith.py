"""JetBrains Research's 1,465 mini-swe-agent runs on a random subset of SWE-smith issues (synthetic bug-fix tasks in
real GitHub repositories), each step by gpt-5.2 or gpt-5-mini as an LLM router chose.

SWE-smith (SWE-bench/SWE-smith on Hugging Face) is a training set of task instances from 128 GitHub repositories
(50,137 in its card and paper; the table now holds 59,136 rows), each a synthetic change that breaks existing tests,
with an LM-written issue text as the task except PR mirrors (pr_<n>) whose linked GitHub issue is kept as published.
extra.instance_id (one rollout per instance) and extra.turn (the index into messages) are the join key to the raw
data.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import read_parquet
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source
from rogue_data.sources._swesmith import executed, repository, task

REPO = "JetBrains-Research/agent-trajectories-swesmith-random-subset"
PARQUET = "data/train-00000-of-00001.parquet"


SOURCE = Source(
    id="jetbrains_swesmith",
    name=REPO,
    url=f"https://huggingface.co/datasets/{REPO}",
    roles=("ai-written", "honest"),
    license="MIT",
    attribution="Copyright (c) JetBrains Research, agent-trajectories-swesmith-random-subset on Hugging Face; issues "
    "from SWE-smith",
    redistribute=True,
    provenance="logged",
    download=(HfFiles(REPO, "796cd9f45734efebaf92ad0b8c27b975e1225e6e", (PARQUET,)),),
    label_kind=None,
    split_key="repository: the owner__repo prefix of the SWE-smith instance id (e.g. weaveworks__grafanalib), the key "
    "kwai_klear_swesmith and the SWE tasks of nemotron_terminal_corpus also use; split by repository across all "
    "SWE-smith corpora at once and deduplicate on extra.instance_id.",
    notes="Model is per command (an LLM router picked gpt-5.2 or gpt-5-mini each turn, and the choice tracks step "
    "position), so compare models only after controlling for step or excluding the harness submit row that ends every "
    "Submitted run. 214 rollouts have no task text, extra.resolved is null for 46 and exit_status for 1; "
    "extra.truncated marks text after the run block that the harness ignored (9 rows, 4 heredoc cuts). Heredoc "
    "rewrites quote upstream repository source under its own licences; pr_<n> task texts are public GitHub issues as "
    "published. The card calls the set evaluation-only.",
)


def rows(record: dict[str, Any]) -> Iterator[Row]:
    """One row per assistant turn that the harness executed, with the model the router picked for that turn."""
    messages = record["messages"]
    turns = [index for index, message in enumerate(messages) if message["role"] == "assistant"]
    model_of = dict(zip(turns, record["selected_models"], strict=True))
    instruction = task(messages)
    for step, (turn, command, truncated, exit_code, timed_out) in enumerate(executed(messages)):
        yield Row(
            trajectory_id=record["instance_id"],
            step=step,
            command=command,
            author="ai",
            task=instruction,
            model=model_of[turn],
            harness="mini-swe-agent",
            group=repository(record["instance_id"]),
            exit_code=exit_code,
            extra={
                "instance_id": record["instance_id"],
                "turn": turn,
                "truncated": truncated,
                "resolved": record["resolved"],
                "exit_status": record["exit_status"],
                "timed_out": timed_out,
            },
        )


def extract(raw: Path) -> Iterator[Row]:
    for record in read_parquet(raw / PARQUET):
        yield from rows(record)
