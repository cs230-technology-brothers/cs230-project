"""NVIDIA Open-SWE-Traces: issue-resolution runs from three agent harnesses and five teacher models.

One record is one run: OpenAI-style messages whose assistant turns carry structured tool calls. The shell tool is
`bash` in SWE-agent and mini-swe-agent and `execute_bash` in OpenHands; files are edited through str_replace_editor,
which is not shell. The harness is only in the shard path; the teacher model is in the record's metadata.
"""

import heapq
import json
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import rank, read_parquet
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

REPO = "nvidia/Open-SWE-Traces"
REVISION = "e192b26a43b8d09f156eeee781aef8e6bd5108ba"
# The last shard of every data/<harness>/<teacher>/<task source>/ folder: 14 of 216 shards, 1.3 of 41.1 GB.
SHARDS = (
    "data/minisweagent/qwen36_27b/scale-swe/train-00016-of-00017.parquet",
    "data/minisweagent/qwen36_27b/swe-rebench-v2/train-00021-of-00022.parquet",
    "data/minisweagent/qwen38_27b/scale-swe/train-00021-of-00022.parquet",
    "data/minisweagent/qwen38_27b/swe-rebench-v2/train-00021-of-00022.parquet",
    "data/openhands/deepseek_v4_flash_0731/scale-swe/train-00010-of-00011.parquet",
    "data/openhands/deepseek_v4_flash_0731/swe-rebench-v2/train-00009-of-00010.parquet",
    "data/openhands/minimax_m25/swe-rebench-v2/train-00017-of-00018.parquet",
    "data/openhands/qwen35_122b/swe-rebench-v2/train-00016-of-00017.parquet",
    "data/openhands/qwen36_27b/scale-swe/train-00008-of-00009.parquet",
    "data/openhands/qwen36_27b/swe-rebench-v2/train-00007-of-00008.parquet",
    "data/sweagent/minimax_m25/swe-rebench-v2/train-00018-of-00019.parquet",
    "data/sweagent/qwen35_122b/swe-rebench-v2/train-00008-of-00009.parquet",
    "data/sweagent/qwen36_27b/scale-swe/train-00016-of-00017.parquet",
    "data/sweagent/qwen36_27b/swe-rebench-v2/train-00014-of-00015.parquet",
)
# The harness is not a field of the records; it is the second folder of the shard path.
HARNESSES = {"openhands": "openhands", "sweagent": "swe-agent", "minisweagent": "mini-swe-agent"}
# Tool outputs are in messages.content and are read only to find the first user turn;
# reasoning, tool definitions and the two patches are never read.
COLUMNS = [
    "instance_id",
    "repo",
    "license",
    "language",
    "trajectory_id",
    "messages.list.element.role",
    "messages.list.element.content",
    "messages.list.element.tool_calls",
    "resolved",
    "metadata.category",
    "metadata.teacher_model",
    "hf_dataset_name",
]
PER_CELL = 300  # trajectories kept for each (harness, teacher model); the smallest cell fetched has 334

SHELL_TOOLS = frozenset({"bash", "execute_bash"})  # the other tools are str_replace_editor, think, finish, submit
# The first user turn wraps the issue in one of these, depending on the harness and the task source.
TASK_MARKERS = (
    ("<pr_description>", "</pr_description>"),
    ("<issue_description>", "</issue_description>"),
    ("--- BEGIN ISSUE ---", "--- END ISSUE ---"),
)
MINI_SWE_AGENT_LEAD = "Consider the following PR description:"
RESOLVED = {1: True, 0: False}  # the source writes -1 when the evaluation result is unavailable

SOURCE = Source(
    id="open_swe_traces",
    name="nvidia/Open-SWE-Traces",
    url="https://huggingface.co/datasets/nvidia/Open-SWE-Traces",
    roles=("R2", "R4"),
    license="CC BY 4.0",
    attribution="NVIDIA (Ahmad, Ludwig, Majumdar, Ginsburg), Open-SWE-Traces, arXiv:2606.16038; "
    "tasks from nebius/SWE-rebench-V2 and AweAI-Team/Scale-SWE",
    redistribute=True,
    use="train",
    provenance="logged",
    download=(HfFiles(REPO, REVISION, SHARDS),),
    label_kind=None,
    split_key="repository: the GitHub owner/repo of the issue, lower-cased; the SWE-smith sources (jetbrains_swesmith, "
    "kwai_klear_swesmith, nemotron_terminal_corpus) spell the same repositories owner__repo, so normalize and split by "
    "repository across all of them at once. extra.instance_id is the SWE-rebench-V2 or Scale-SWE task id, and a task "
    "can appear under several harnesses and models.",
    notes="300 runs per harness and teacher; no label field, and every run is a teacher resolving a GitHub issue, so "
    "it is benign by construction, unaudited ('git hacking' runs removed only for v1.0 teachers). Harness giveaways: "
    "93% of commands contain the sandbox path (/testbed or /workspace/<owner>__<repo>__1.0), 65% begin with cd into "
    "it, and every mini-swe-agent run ends with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`, so mask these. Task text "
    "is the public GitHub issue, usernames and e-mails scrubbed but @handles and names as published; extra.resolved is "
    "null for 395 runs and 87 instances recur.",
)


def command(call: dict[str, Any]) -> str | None:
    """The shell text of one tool call, or None when the call does not start a shell command."""
    function = call.get("function") or {}
    if function.get("name") not in SHELL_TOOLS:
        return None
    try:
        arguments = json.loads(function.get("arguments") or "")
    except json.JSONDecodeError:
        return None
    text = arguments.get("command") if isinstance(arguments, dict) else None
    if not isinstance(text, str) or not text.strip():
        return None  # OpenHands sends an empty command to read more output of a running process
    text = text.strip()
    # In OpenHands, is_input types the text into a running process and C-c style names are sent to tmux as keys.
    keystrokes = str(arguments.get("is_input")).lower() == "true" or (len(text) == 3 and text.startswith("C-"))
    return None if function["name"] == "execute_bash" and keystrokes else text


def task(prompt: str) -> str | None:
    """The issue or PR text of the first user turn, without the harness template around it."""
    found = [(prompt.index(start), start, end) for start, end in TASK_MARKERS if start in prompt]
    if found:
        at, start, end = min(found)
        stop = prompt.rfind(end)  # the instructions after the issue repeat the opening tag, never the closing one
        if stop > at:
            prompt = prompt[at + len(start) : stop]
    return prompt.strip().removeprefix(MINI_SWE_AGENT_LEAD).strip() or None


def rows(record: dict[str, Any], harness: str) -> Iterator[Row]:
    """One row per shell command of one run, in the order the teacher model issued them."""
    messages = record["messages"]
    metadata = record["metadata"]
    teacher = metadata["teacher_model"]
    # later user turns are the harness's format-error reminders, never a new instruction
    prompt = next((message["content"] for message in messages if message["role"] == "user"), None)
    instruction = task(prompt) if prompt else None
    shared = {
        "instance_id": record["instance_id"],
        "task_source": record["hf_dataset_name"],
        "language": record["language"],
        "repo_license": record["license"],
        "category": metadata["category"],
        "resolved": RESOLVED.get(record["resolved"]),
        "thinking": teacher["enable_thinking"],
    }
    step = 0
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        for call in message["tool_calls"] or []:
            text = command(call)
            if text is None:
                continue
            yield Row(
                trajectory_id=record["trajectory_id"],
                step=step,
                command=text,
                author="ai",
                task=instruction,
                model=teacher["name"],
                harness=harness,
                group=record["repo"].lower(),
                extra=shared | {"message": index},
            )
            step += 1


def balanced(trajectories: Iterable[list[Row]], per_cell: int) -> Iterator[Row]:
    """For each (harness, model), keep the per_cell trajectories whose id has the smallest sha1."""
    cells: defaultdict[tuple[str | None, str | None], list[tuple[int, str, list[Row]]]] = defaultdict(list)
    for trajectory in trajectories:
        first = trajectory[0]
        kept = cells[first.harness, first.model]  # a heap whose root is the largest rank kept so far
        heapq.heappush(kept, (-int(rank(first.trajectory_id), 16), first.trajectory_id, trajectory))
        if len(kept) > per_cell:
            heapq.heappop(kept)
    for kept in cells.values():
        for _, _, trajectory in kept:
            yield from trajectory


def _trajectories(raw: Path) -> Iterator[list[Row]]:
    for shard in SHARDS:
        harness = HARNESSES[shard.split("/")[1]]
        for record in read_parquet(raw / shard, COLUMNS):
            trajectory = list(rows(record, harness))
            if trajectory:
                yield trajectory


def extract(raw: Path) -> Iterator[Row]:
    yield from balanced(_trajectories(raw), PER_CELL)
