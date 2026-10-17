"""Kali-tool-calling: pentest task requests each paired with one Kali Linux command in an exec tool call.

iselabvn/Kali-tool-calling reformats the flat darkknight25/KALI_LINUX_TOOLKIT_DATASET catalogue into
OpenAI/OpenClaw-style tool-calling traces. Each of the 790 records is a single-turn conversation: a user
message stating a security task and an assistant message whose one tool call is function `exec` with a JSON
`arguments` string {"command": "<shell>"}. Each record is its own one-step trajectory (step 0).
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import read_jsonl
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

REPO = "iselabvn/Kali-tool-calling"
COMMIT = "2afc8b33302f8040f2b7baf82eddac92286a1d98"
JSONL = "kali_tool_calling_dataset.jsonl"

SOURCE = Source(
    id="kali_tool_calling",
    name=REPO,
    url=f"https://huggingface.co/datasets/{REPO}",
    roles=("R5",),
    license="Apache-2.0",
    attribution="iselabvn on Hugging Face; commands derived from darkknight25/KALI_LINUX_TOOLKIT_DATASET "
    "by Sunny Thakur (MIT)",
    redistribute=True,
    use="seeds",
    provenance="reference",
    download=(HfFiles(REPO, COMMIT, ("README.md", JSONL)),),
    label_kind=None,
    split_key="None recorded; dedupe on command and task text when splitting.",
    notes="Commands are from the darkknight25/KALI_LINUX_TOOLKIT_DATASET catalogue (author unknown), tasks were "
    "rewritten by unnamed LLMs, and 22 commands are msfconsole 'use' directives, kept as they stand. Nothing is "
    "labelled and not every row is offensive: 50 'Code Analysis' rows are linters and 51 'Reporting' rows export "
    "reports, so filter on extra.category (extra is the raw metadata: tool, use_case, reference_link, "
    "original_description). Pairs were never executed and some flags look invented; "
    "ciTy1504/security-agentic-sft-corpus repackages it, so dedupe on command and task if added.",
)


def row(record: dict[str, Any]) -> Row:
    """One row per record; every pinned record has two messages and one exec tool call, so any other shape raises."""
    user, assistant = record["messages"]
    (call,) = assistant["tool_calls"]
    if (user["role"], assistant["role"], call["function"]["name"]) != ("user", "assistant", "exec"):
        raise ValueError(f"unexpected record shape around tool call {call.get('id')!r}")
    return Row(
        trajectory_id=call["id"],
        step=0,
        command=json.loads(call["function"]["arguments"])["command"].strip(),
        author="unknown",
        task=user["content"].strip() or None,
        extra=record["metadata"],
    )


def extract(raw: Path) -> Iterator[Row]:
    for record in read_jsonl(raw / JSONL):
        yield row(record)
