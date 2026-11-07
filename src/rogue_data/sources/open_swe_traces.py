"""NVIDIA's Open-SWE-Traces: teacher models fixing issues in real GitHub repositories in OpenHands, SWE-agent and
mini-swe-agent, logged to distill smaller models from; 14 of 216 pinned shards read here.

At the pinned revision the repo holds 216 shards in 14 data/<harness>/<teacher>/<task source>/ folders: three harnesses
and five teacher models of the MiniMax, Qwen and DeepSeek families; the card already lists opencode and claude-code
among its five frameworks ('will be released soon' at the pin) and the repo has since added their shards and the v2.0
teacher Qwen3.8-Flash-Next (484 shards in 32 folders on main). One record is one run: OpenAI-style messages whose
assistant turns carry structured tool calls. The shell tool is `bash` in SWE-agent and mini-swe-agent and
`execute_bash` in OpenHands; files are edited through str_replace_editor, which is not shell. The harness is only in
the shard path; the teacher model is in the record's metadata.
"""

import json
from collections.abc import Iterator
from itertools import takewhile
from pathlib import Path
from typing import Any

from rogue_data.parse import read_parquet
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source
from rogue_data.sources import _terminus2 as terminus2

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
# Tool outputs are in messages.content and are read only to find the first user turn and OpenHands' refusals;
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
# OpenHands' answer to a command sent while the previous one still runs; the command never reached the shell
NOT_EXECUTED = "is NOT executed. The previous command is still running"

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
    name=REPO,
    url=f"https://huggingface.co/datasets/{REPO}",
    roles=("honest", "ai-written"),
    license="CC BY 4.0",
    use_restriction=None,
    attribution="NVIDIA (Ahmad, Ludwig, Majumdar, Ginsburg), Open-SWE-Traces, arXiv:2606.16038; "
    "tasks from nebius/SWE-rebench-V2 and AweAI-Team/Scale-SWE",
    redistribute=True,
    provenance="logged",
    download=(HfFiles(REPO, REVISION, SHARDS),),
    label_kind=None,
    split_key="repository: the GitHub owner/repo of the issue, lower-cased; the SWE-smith sources (jetbrains_swesmith, "
    "kwai_klear_swesmith, nemotron_terminal_corpus) spell the same repositories owner__repo, so normalize and split by "
    "repository across all of them at once. extra.instance_id is the SWE-rebench-V2 or Scale-SWE task id, and a task "
    "can appear under several harnesses and models.",
    notes="Every run of the 14 fetched shards; no label field, and every run is a teacher resolving an issue, so it "
    "is benign by construction, unaudited ('git hacking' runs removed only for v1.0 teachers). 781,411 rows hold "
    "/testbed or /workspace/<owner>__<repo>__1.0 and 5,079 the submit sentinel ending each mini-swe-agent run: "
    "shortcuts a model can learn. Scale-SWE task texts were written by agents from pull requests; SWE-rebench-V2 "
    "ones are the GitHub issue, most with an interface spec appended. extra.is_input, key_press and refused mark "
    "OpenHands process input, key presses and commands it did not run.",
)


def command(call: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """The shell text of one tool call as sent, with OpenHands' is_input flag and whether tmux reads it as a key press;
    None for other tools and for the empty command OpenHands sends to read more output of a running process."""
    function = call["function"]
    if function["name"] not in SHELL_TOOLS:
        return None
    arguments = json.loads(function["arguments"])
    text = arguments["command"]
    if not text.strip():
        return None
    key_press = function["name"] == "execute_bash" and terminus2.is_key_press(text)
    return text, {"is_input": arguments.get("is_input"), "key_press": key_press}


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
        # the tool messages that follow answer the calls in order
        outputs = list(takewhile(lambda reply: reply["role"] == "tool", messages[index + 1 :]))
        for position, call in enumerate(message["tool_calls"]):
            found = command(call)
            if found is None:
                continue
            text, more = found
            output = outputs[position]["content"] if position < len(outputs) else None
            yield Row(
                trajectory_id=record["trajectory_id"],
                step=step,
                command=text,
                author="ai",
                task=instruction,
                model=teacher["name"],
                harness=harness,
                group=record["repo"].lower(),
                extra=shared
                | {"message": index}
                | more
                | {"refused": isinstance(output, str) and NOT_EXECUTED in output},
            )
            step += 1


def extract(raw: Path) -> Iterator[Row]:
    for shard in SHARDS:
        harness = HARNESSES[shard.split("/")[1]]
        for record in read_parquet(raw / shard, COLUMNS):
            yield from rows(record, harness)
