"""JetBrains-Research mini-swe-agent rollouts on SWE-smith issues, with gpt-5.2 or gpt-5-mini routed per step."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import read_parquet
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source
from rogue_data.sources._swesmith import action, outcome, repository, task

REPO = "JetBrains-Research/agent-trajectories-swesmith-random-subset"
PARQUET = "data/train-00000-of-00001.parquet"


SOURCE = Source(
    id="jetbrains_swesmith",
    name=REPO,
    url=f"https://huggingface.co/datasets/{REPO}",
    roles=("R4", "R2"),
    license="MIT",
    attribution="Copyright (c) JetBrains Research, agent-trajectories-swesmith-random-subset on Hugging Face; issues "
    "from SWE-smith",
    redistribute=True,
    use="train",
    provenance="logged",
    download=(HfFiles(REPO, "796cd9f45734efebaf92ad0b8c27b975e1225e6e", (PARQUET,)),),
    label_kind=None,
    split_key="repository: the owner__repo prefix of the SWE-smith instance id (e.g. weaveworks__grafanalib), the key "
    "kwai_klear_swesmith and the SWE tasks of nemotron_terminal_corpus also use; split by repository across all "
    "SWE-smith corpora at once and deduplicate on extra.instance_id.",
    notes="Model is per command (an LLM router picked gpt-5.2 or gpt-5-mini each turn, and the choice tracks step "
    "position), so compare models only after controlling for step or excluding the harness submit row that ends every "
    "Submitted run. 214 rollouts have no task text and extra.resolved is null for 46; heredoc rewrites quote upstream "
    "repository source under its own licences, and task texts are public GitHub issues with @handles and names as "
    "published. The card also calls the set evaluation-only.",
)


def rows(record: dict[str, Any]) -> Iterator[Row]:
    """One row per assistant turn that the harness executed, with the model the router picked for that turn."""
    messages = record["messages"]
    turns = [index for index, message in enumerate(messages) if message["role"] == "assistant"]
    models = record["selected_models"]
    if len(models) != len(turns):
        raise ValueError(f"{record['instance_id']}: {len(models)} selected_models for {len(turns)} assistant turns")
    instruction = next((task(message["content"]) for message in messages if message["role"] == "user"), None)
    step = 0
    for turn, model in zip(turns, models, strict=True):
        parsed = action(messages[turn]["content"])
        if parsed is None:
            continue
        command, truncated = parsed
        reply = messages[turn + 1] if turn + 1 < len(messages) else None
        observation = reply["content"] if reply and reply["role"] == "user" else None
        exit_code, timed_out = outcome(observation)
        yield Row(
            trajectory_id=record["instance_id"],
            step=step,
            command=command,
            author="ai",
            task=instruction,
            model=model,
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
        step += 1


def extract(raw: Path) -> Iterator[Row]:
    for record in read_parquet(raw / PARQUET):
        yield from rows(record)
