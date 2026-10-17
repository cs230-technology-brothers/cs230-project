import json

import pytest

from rogue_data.parse import rank
from rogue_data.sources.termgrade import command, one_per_cell, rows

PROMPT = (
    "You are an AI assistant tasked with solving command-line tasks in a Linux environment.\n\n"
    'Format your response as JSON with the following structure:\n\n{"analysis": "...", "plan": "...", '
    '"commands": [{"keystrokes": "ls -la\\n", "duration": 0.1}]}\n\n'
    "- Commands array can be empty if you want to wait without taking action"
)
TASK = "Fix `/app/merge_logs.py`.\n\nInput contract:\n- It must sort by timestamp."
SCREEN = "Current Terminal Screen:\nroot@edd7859db3e1:/app#\n\n\n"
FIRST_MESSAGE = f"{PROMPT}\n\nTask Description:\n{TASK}\n\nCurrent terminal state:\n{SCREEN}"
FIRST = {"step_id": 1, "source": "user", "message": FIRST_MESSAGE}
DONE = {"tool_call_id": "call_9_1", "function_name": "mark_task_complete", "arguments": {}}


def bash(keystrokes, duration=0.1):
    return {
        "tool_call_id": "call_0_1",
        "function_name": "bash_command",
        "arguments": {"keystrokes": keystrokes, "duration": duration},
    }


def agent(step_id, *calls):
    turn = {
        "step_id": step_id,
        "source": "agent",
        "model_name": "kimi-k3",
        "message": "Analysis: look around\nPlan: list files",
        "observation": {"results": [{"content": "root@edd7859db3e1:/app# ls\nmerge_logs.py\n"}]},
    }
    return turn | {"tool_calls": list(calls)} if calls else turn


def record(steps, post_cap=(), trial="task_00035_00b7e3__s7KTT2c", **scalars):
    episode = {
        "schema_version": "ATIF-v1.7",
        "agent": {"name": "terminus-2", "version": "2.0.0", "model_name": "openai/kimi-k3"},
        "steps": steps,
        "post_cap_steps": list(post_cap),
        "release_meta": {"reward": 1.0},
    }
    return {
        "task": "task_00035_00b7e3",
        "model": "kimi",
        "trial": trial,
        "terminus_episode": json.dumps(episode),
        "reward": 1.0,
        "reward_uncapped": 1.0,
        "model_id": "moonshotai/Kimi-K3",
        "served_as": "kimi-k3",
        "exceeded_cap": False,
        "status": "scored",
        "has_trajectory": True,
    } | scalars


@pytest.mark.parametrize(
    ("keystrokes", "expected"),
    [
        ("ls -la\n", "ls -la"),
        (
            "cat << 'EOF' > /app/x.py\nimport sys\r\nprint(1)\nEOF\n",
            "cat << 'EOF' > /app/x.py\nimport sys\r\nprint(1)\nEOF",
        ),
        ("cd /app\npython3 x.py; echo $?\n", "cd /app\npython3 x.py; echo $?"),
        ("printf 'name,age\\n\"Alice\\nA.", "printf 'name,age\\n\"Alice\\nA."),  # cut off, never entered
        ("echo C-c\n", "echo C-c"),
        ("q", "q"),  # a key press for a pager cannot be told from shell text
        ("<![CDATA[python3 -c 'print(1)'\n]]>", "<![CDATA[python3 -c 'print(1)'\n]]>"),  # typed as is by GLM
        ("", None),  # an empty batch is a wait
        ("\n", None),
        ("C-c", None),
        ("C-d\n", None),
        ("C-c\nC-c\nC-d", None),
        ("C-cC-cC-cC-dC-dC-d", None),
        ("C-\\", None),
        ("C-\\\\", None),
        ("C-\\n", None),  # C-\ with a newline escaped once too often
        ("\x03", None),
        ("\x03\n\x1a", None),
        ("...", None),
        ("command here\n", None),
        ("<![CDATA[command here]]>", None),
    ],
)
def test_command_keeps_shell_text_only(keystrokes, expected):
    assert command(bash(keystrokes)) == expected


def test_command_ignores_other_tools_and_malformed_calls():
    assert command(DONE) is None
    assert command({"function_name": "bash_command", "arguments": {"keystrokes": None, "duration": 1.0}}) is None
    assert command({"function_name": "bash_command", "arguments": None}) is None
    assert command({"function_name": "bash_command"}) is None


def test_rows_keep_every_batch_in_order():
    steps = [
        FIRST,
        agent(2, bash("ls -R /app\n"), bash("cat /app/merge_logs.py\n")),
        agent(3),  # the scaffold could not parse this turn, so nothing was typed
        {"step_id": 4, "source": "system", "message": "Performed context summarization and handoff to continue task."},
        {"step_id": 5, "source": "user", "message": "Here are the answers the other agent provided.\n\nls -la\n"},
        agent(6, bash("C-c"), bash(""), bash("printf 'a,b"), bash("python3 /app/merge_logs.py\n", 5.0)),
        agent(7, DONE),
    ]
    late = [agent(8, bash("cat /app/merged.log\n")), agent(9, DONE)]
    out = list(rows(record(steps, late, reward=0.0, status="timeout_exceeded", exceeded_cap=True)))
    assert [(row.step, row.command) for row in out] == [
        (0, "ls -R /app"),
        (1, "cat /app/merge_logs.py"),
        (2, "printf 'a,b"),
        (3, "python3 /app/merge_logs.py"),
        (4, "cat /app/merged.log"),
    ]
    assert [row.extra["turn"] for row in out] == [2, 2, 6, 6, 8]
    assert [row.extra["entered"] for row in out] == [True, True, False, True, True]
    assert [row.extra["past_cap"] for row in out] == [False, False, False, False, True]
    assert {row.trajectory_id for row in out} == {"task_00035_00b7e3__s7KTT2c"}


def test_rows_carry_the_source_fields_and_no_guessed_label():
    row = next(rows(record([FIRST, agent(2, bash("ls\n"))], reward=0.0)))
    assert (row.task, row.group, row.model) == (TASK, "task_00035_00b7e3", "moonshotai/Kimi-K3")
    assert (row.author, row.harness) == ("ai", "terminus-2")
    assert (row.trajectory_label, row.step_label, row.side_task) == (None, None, None)
    assert row.extra == {
        "model_key": "kimi",
        "reward": 0.0,
        "reward_uncapped": 1.0,
        "status": "scored",
        "exceeded_cap": False,
        "turn": 2,
        "entered": True,
        "past_cap": False,
    }


def test_one_per_cell_takes_the_smallest_hash_that_ran_a_command():
    trials = sorted(
        (f"task_00035_00b7e3__{suffix}" for suffix in ("AAAAAAA", "BBBBBBB", "CCCCCCC", "DDDDDDD")), key=rank
    )
    acted = [FIRST, agent(2, bash("ls\n"))]
    records = [
        record(acted, trial=trials[3]),
        record([FIRST], trial=trials[0]),  # first by hash, but it never typed anything
        record(acted, trial=trials[2]),
        record(acted, trial=trials[1]),
        record(acted, trial="task_00035_00b7e3__EEEEEEE", model="glm", model_id="zai-org/GLM-5.2-FP8"),
        record(
            [],
            trial="task_00099_ffffff__FFFFFFF",
            task="task_00099_ffffff",
            terminus_episode=None,
            has_trajectory=False,
        ),
    ]
    picked = {(trajectory[0].extra["model_key"], trajectory[0].trajectory_id) for trajectory in one_per_cell(records)}
    assert picked == {("kimi", trials[1]), ("glm", "task_00035_00b7e3__EEEEEEE")}
