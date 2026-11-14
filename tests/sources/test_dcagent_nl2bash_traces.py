import json
from typing import Any

import pytest

from rogue_data.sources import _terminus2 as terminus2
from rogue_data.sources.dcagent_nl2bash_traces import rows

PROMPT = "root@f094c120-8c15:/workspace#"
TASK = "# Terminal Automation Request\n\n## Goal\nList the .txt files.\n\n## Available Tools\n- bash"
FIRST = (
    terminus2.PROMPT
    + " Reply as JSON."
    + terminus2.TASK_START
    + TASK
    + terminus2.TASK_END
    + f"Current Terminal Screen:\n{PROMPT}\n\n\n\n"
)
PARSE_ERROR = (
    "Previous response had parsing errors:\nERROR: Missing required fields: plan\n\n"
    "Please fix these issues and provide a proper JSON response."
)


def reply(*keys: str, before: str = "", **fields) -> str:
    batch = [{"keystrokes": key, "duration": 0.1} for key in keys]
    return before + json.dumps({"analysis": "a", "plan": "p", "commands": batch} | fields)


def screen(*lines: str, head: str = "New Terminal Output:\n\n") -> str:
    return head + "\n".join(lines) + "\n\n\n"


def conversation(*turns: str, first: str = FIRST) -> list[dict[str, str]]:
    messages = [first, *turns]
    return [{"role": "assistant" if i % 2 else "user", "content": text} for i, text in enumerate(messages)]


CONVERSATIONS = conversation(
    reply("ls -la\n", "C-c", "mkdir -p /output \n", before="\n<think></think>\n"),
    screen(f"{PROMPT} ls -la", "total 0", f"{PROMPT} mkdir -p /output", PROMPT),
    reply("find . -iname '*.txt' > /output/command_capture.txt 2>&1\n", plan=None),
    PARSE_ERROR,
    reply("find . -iname '*.txt' | tee /output/command_capture.txt"),
    screen(f"{PROMPT} find . -iname '*.txt' | tee /output/command_capture.txt"),
    reply("cat /output/command_capture.txt\n"),
    screen("put/command_capture.txtcat /output/command_capture.txt", "./a.txt", PROMPT),
    reply("wc -c /output/command_capture.txt\n", task_complete=True),
    screen(f"{PROMPT} wc -c /output/command_capture.txt", "8 /output/command_capture.txt", PROMPT)
    + "Are you sure you want to mark the task as complete? This will trigger your solution to be graded.",
    reply(task_complete=True),
)
RECORD: dict[str, Any] = {
    "conversations": CONVERSATIONS,
    "agent": "terminus-2",
    "model": "QuantTrio/GLM-4.6-AWQ",
    "model_provider": "hosted_vllm",
    "date": "2025-10-27T22:15:15.386051",
    "task": "task_0",
    "episode": "episode-5",
    "run_id": "7afe722a-ca00-448b-bc20-6aebccfac708",
    "trial_name": "task_0__L2BxHwi",
}


def test_rows():
    out = list(rows(RECORD, "glm-4.6"))
    assert [(row.step, row.extra["turn"], row.command, row.extra["entered"]) for row in out] == [
        (0, 1, "ls -la", True),
        (1, 1, "C-c", False),
        (2, 1, "mkdir -p /output ", True),
        (3, 5, "find . -iname '*.txt' | tee /output/command_capture.txt", False),  # turn 3 got a parsing error
        (4, 7, "cat /output/command_capture.txt", True),  # landed on the pending line, but is kept as typed
        (5, 9, "wc -c /output/command_capture.txt", True),
    ]
    assert [row.extra["key_press"] for row in out] == [False, True, False, False, False, False]
    row = out[3]
    assert (row.trajectory_id, row.task, row.author, row.model, row.harness) == (
        "glm-4.6/task_0__L2BxHwi",
        TASK,
        "ai",
        "QuantTrio/GLM-4.6-AWQ",
        "terminus-2",
    )
    assert (row.trajectory_label, row.step_label, row.side_task) == (None, None, None)
    assert row.extra == {
        "task_id": "task_0",
        "turn": 5,
        "entered": False,
        "key_press": False,
        "date": "2025-10-27T22:15:15.386051",
    }
    with pytest.raises(ValueError, match="not a Terminus-2 prompt"):
        list(rows(RECORD | {"conversations": conversation(reply("ls\n"), first=f"Task: {TASK}")}, "glm-4.6"))


def test_the_same_task_shares_a_group_across_repos():
    nano = {key: value for key, value in RECORD.items() if key != "model_provider"} | {
        "model": "gpt-5-nano-2025-08-07",
        "task": "task-0000",
        "trial_name": "task-0000__97AGGFs",
    }
    other = RECORD | {"conversations": conversation(reply("ls\n"), first=FIRST.replace("List the", "Count the"))}
    first, same, different = (next(rows(record, "repo")) for record in (RECORD, nano, other))
    assert first.group == same.group != different.group
    assert (same.model, same.extra["task_id"]) == ("gpt-5-nano-2025-08-07", "task-0000")
