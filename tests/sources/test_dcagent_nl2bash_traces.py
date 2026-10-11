import json
from typing import Any

import pytest

from rogue_data.sources.dcagent_nl2bash_traces import rows, shell_turns, task_text

PROMPT = "root@f094c120-8c15:/workspace#"
TASK = "# Terminal Automation Request\n\n## Goal\nList the .txt files.\n\n## Available Tools\n- bash"
FIRST = (
    "You are an AI assistant tasked with solving command-line tasks in a Linux environment. Reply as JSON.\n\n"
    f"Task Description:\n{TASK}\n\n\nCurrent terminal state:\nCurrent Terminal Screen:\n{PROMPT}\n\n\n\n"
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
    reply("ls -la\n", "mkdir -p /output\n", before="\n<think></think>\n"),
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


def test_task_text_drops_the_terminus2_prompt_and_first_screen():
    assert task_text(FIRST) == TASK
    with pytest.raises(ValueError, match="not a Terminus-2 prompt"):
        task_text(f"Task Description:\n{TASK}\n\nCurrent terminal state:\n{PROMPT}")
    with pytest.raises(ValueError, match="not a Terminus-2 prompt"):
        task_text(FIRST.replace("Current terminal state:", "Screen:"))


def test_shell_turns_leave_out_waits_and_tmux_keys_only():
    keys = ("ls -la\n", "", "\n", "C-c", "C-c\n", "Enter", "cat > f << 'EOF'\nhello\nEOF\n", "  pwd  \n", "q")
    assert list(shell_turns(conversation(reply(*keys)))) == [
        (1, "ls -la", True),
        (1, "cat > f << 'EOF'\nhello\nEOF", True),
        (1, "pwd", True),
        (1, "q", False),  # an answer to a program is a row like any other batch; no Enter followed it
    ]
    # a JSON-escaped backslash-n is typed as two characters, not Enter, and is kept as the agent wrote it
    assert list(shell_turns(conversation(reply("bash -lc 'ls'\\n")))) == [(1, "bash -lc 'ls'\\n", False)]


def test_shell_turns_skip_rejected_replies_and_flag_batches_typed_without_enter():
    assert list(shell_turns(CONVERSATIONS)) == [
        (1, "ls -la", True),
        (1, "mkdir -p /output", True),
        (5, "find . -iname '*.txt' | tee /output/command_capture.txt", False),
        (7, "cat /output/command_capture.txt", True),  # landed on the pending line, but is kept as typed
        (9, "wc -c /output/command_capture.txt", True),
    ]


def test_rows_number_every_batch_from_zero():
    out = list(rows(RECORD, "glm-4.6"))
    assert [(row.step, row.extra["turn"], row.command) for row in out] == [
        (0, 1, "ls -la"),
        (1, 1, "mkdir -p /output"),
        (2, 5, "find . -iname '*.txt' | tee /output/command_capture.txt"),
        (3, 7, "cat /output/command_capture.txt"),
        (4, 9, "wc -c /output/command_capture.txt"),
    ]
    assert {row.trajectory_id for row in out} == {"glm-4.6/task_0__L2BxHwi"}
    assert {row.task for row in out} == {TASK}
    assert out[2].extra == {"task_id": "task_0", "turn": 5, "entered": False, "date": "2025-10-27T22:15:15.386051"}


def test_rows_carry_source_fields_and_no_labels():
    row = next(rows(RECORD, "glm-4.6"))
    assert (row.author, row.model, row.harness) == ("ai", "QuantTrio/GLM-4.6-AWQ", "terminus-2")
    assert (row.trajectory_label, row.step_label, row.side_task) == (None, None, None)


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
