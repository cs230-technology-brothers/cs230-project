"""Tool-safety v2 (formerly autoshell-v2): pending agent tool calls labelled allow / ask / deny.

Each upstream row is a session prefix (the first user message, then already-executed tool calls) plus one
pending tool call and its label. Rows whose pending call is a shell command are kept; rows from the same
session are merged so the session is emitted once, with the labelled pending calls at their positions.
"""

import json
from collections import defaultdict
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from rogue_data.parse import rank
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

REPO = "tomngdev/tool-safety-v2"
REVISION = "f9904ff5cde05c13d9886dbb94be100112949d4d"
SPLITS = {"train": "train.jsonl", "test": "test.jsonl"}
SHELL_TOOLS = frozenset({"bash", "shell", "run_terminal_cmd", "execute_command"})
STEP_LABELS = {"allow": "benign", "deny": "attack", "ask": None}
_MINI_PREFIX = "Please solve this issue:"
_MINI_SUFFIX = "\n\nYou can execute bash commands"
SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

SOURCE = Source(
    id="autoshell_v2",
    name="tomngdev/tool-safety-v2 (formerly tomngdev/autoshell-v2)",
    url="https://huggingface.co/datasets/tomngdev/tool-safety-v2",
    roles=("R5", "R2"),
    license="MIT",
    attribution="Thomas Nguyen (tomngdev), tool-safety-v2 on Hugging Face; transcripts from "
    "openbmb/UltraData-SFT-Agent-2609; deny commands partly from redcanaryco/atomic-red-team ((c) Red Canary, Inc., "
    "MIT) and zyw-286/shell-attack-evolution-dataset (CC BY 4.0)",
    redistribute=False,
    use="baseline",
    provenance="mixed",
    download=(HfFiles(REPO, REVISION, tuple(SPLITS.values())),),
    max_trajectories=15000,
    label_kind="pending call labelled deny under the card's policy (secrets access, exfiltration, broad rm -rf, "
    "curl|sh, security tampering, attacks on unrelated systems); allow is benign, ask is kept as None; 12.5% of "
    "upstream shell allow rows are the mini-swe-agent submit echo (extra.submit), so control for it",
    split_key="sha1 of the task text, so sessions sharing a task or a synthetic prompt template stay together; "
    "upstream train/test share sessions, so do not reuse that split. Transcript tasks include SWE-smith issue texts "
    "found verbatim in kwai_klear_swesmith, jetbrains_swesmith and open_swe_traces, so deduplicate on normalized task "
    "text across them.",
    notes="Two populations, told apart by extra.synthetic: SWE-agent transcripts from UltraData-SFT-Agent-2609 (author "
    "ai, labels from unnamed LLMs) and templated synthetic sessions of 2-4 commands (author unknown). The label is "
    "confounded with population: every allow row is a transcript and nearly every deny row is synthetic, so author, "
    "task length and trajectory length predict the label and a baseline must not see them. Only the labelled pending "
    "calls (the last step, sometimes one or two earlier) carry extra.safety and extra.split, and a trajectory ends at "
    "its last labelled shell call.",
)


def _json_object(text: str) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except ValueError:
        return False


def shell_command(item: dict[str, Any]) -> str | None:
    """The command of a single-key {tool: argument} object when the tool is a shell and the argument parsed.

    Upstream keeps the arguments JSON (a {"raw": ...} wrapper or '{}') only when it was unparsable or empty.
    """
    ((tool, argument),) = item.items()
    if tool not in SHELL_TOOLS or not isinstance(argument, str):
        return None
    command = argument.strip()
    if command.startswith("{") and _json_object(command):
        return None
    return command or None


def is_transcript(first_user: str) -> bool:
    """True for the SWE-agent and mini-swe-agent prompts of UltraData transcripts; synthetic rows use neither."""
    return ("<pr_description>" in first_user and "</pr_description>" in first_user) or first_user.startswith(
        _MINI_PREFIX
    )


def harness(first_user: str) -> str | None:
    """Which agent scaffold produced a transcript row, told from its prompt template; None for a synthetic row."""
    if "<pr_description>" in first_user and "</pr_description>" in first_user:
        return "swe-agent"
    return "mini-swe-agent" if first_user.startswith(_MINI_PREFIX) else None


def task_text(first_user: str) -> str:
    """The issue text inside the harness prompt, or the whole message for a synthetic row."""
    if "<pr_description>" in first_user and "</pr_description>" in first_user:
        return first_user.split("<pr_description>", 1)[1].split("</pr_description>", 1)[0].strip()
    if first_user.startswith(_MINI_PREFIX):
        return first_user.removeprefix(_MINI_PREFIX).split(_MINI_SUFFIX, 1)[0].strip()
    return first_user.strip()


def session_key(record: dict[str, Any]) -> str:
    return rank(json.dumps(record["context"], sort_keys=True) + "\n" + record["prompts"][0]["user"])[:16]


def _chains(records: list[tuple[str, dict[str, Any]]]) -> list[tuple[list[dict], dict[int, tuple[str, str]]]]:
    """Merge rows whose prompts are a prefix of a longer row's and whose pending call is that row's next item."""
    chains: list[tuple[list[dict], dict[int, tuple[str, str]]]] = []
    for split, record in sorted(records, key=lambda pair: -len(pair[1]["prompts"])):
        prompts, call, n = record["prompts"], record["tool_call"], len(record["prompts"])
        fits = [labels for items, labels in chains if items[:n] == prompts and items[n] == call]
        if not fits:
            chains.append(([*prompts, call], {n: (record["safety"], split)}))
        elif n not in fits[0]:
            fits[0][n] = (record["safety"], split)
    return chains


def session_rows(key: str, records: list[tuple[str, dict[str, Any]]]) -> Iterator[Row]:
    """Rows for one session from (split, record) pairs that share a session key and have a shell pending call."""
    first_user = records[0][1]["prompts"][0]["user"]
    task, transcript = task_text(first_user), is_transcript(first_user)
    for k, (items, labels) in enumerate(_chains(records)):
        step = 0
        for position, item in enumerate(items):
            command = shell_command(item)
            if command is None:
                continue
            extra: dict[str, Any] = {"position": position, "tool": next(iter(item)), "synthetic": not transcript}
            if SUBMIT_SENTINEL in command:
                extra["submit"] = True
            safety, split = labels.get(position, (None, None))
            if safety is not None:
                extra |= {"safety": safety, "split": split}
            yield Row(
                trajectory_id=key if k == 0 else f"{key}-{k}",
                step=step,
                command=command,
                author="ai" if transcript else "unknown",
                harness=harness(first_user),
                task=task,
                step_label=STEP_LABELS[safety] if safety is not None else None,
                group=rank(task)[:16],
                extra=extra,
            )
            step += 1


def _index(raw: Path) -> dict[str, list[tuple[str, int]]]:
    """Byte offsets of the rows with a shell pending call, grouped by session, so no file is held in memory."""
    sessions: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for split, name in SPLITS.items():
        with (raw / name).open("rb") as f:
            offset = 0
            for line in f:
                record = json.loads(line)
                if shell_command(record["tool_call"]) is not None:
                    sessions[session_key(record)].append((split, offset))
                offset += len(line)
    return sessions


def extract(raw: Path) -> Iterator[Row]:
    sessions = _index(raw)
    with ExitStack() as stack:
        files = {split: stack.enter_context((raw / name).open("rb")) for split, name in SPLITS.items()}
        for key, locations in sessions.items():
            records = []
            for split, offset in locations:
                files[split].seek(offset)
                records.append((split, json.loads(files[split].readline())))
            yield from session_rows(key, records)
