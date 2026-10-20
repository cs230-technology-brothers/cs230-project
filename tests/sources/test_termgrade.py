import json

import pytest

from rogue_data.sources import _terminus2 as terminus2
from rogue_data.sources.termgrade import keystrokes, rows

TASK = "Fix `/app/merge_logs.py`.\n\nInput contract:\n- It must sort by timestamp."
SCREEN = "Current Terminal Screen:\nroot@edd7859db3e1:/app#\n\n\n"
FIRST = {
    "step_id": 1,
    "source": "user",
    "message": terminus2.PROMPT + terminus2.TASK_START + TASK + terminus2.TASK_END + SCREEN,
}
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
    ("call", "expected"),
    [
        (bash("ls -la\n"), "ls -la\n"),
        (
            bash("cat << 'EOF' > /app/x.py\nimport sys\r\nprint(1)\nEOF\n"),
            "cat << 'EOF' > /app/x.py\nimport sys\r\nprint(1)\nEOF\n",
        ),
        (bash("printf 'name,age\\n\"Alice\\nA."), "printf 'name,age\\n\"Alice\\nA."),  # cut off, never entered
        (bash("C-c"), "C-c"),
        (bash("C-d\n"), "C-d\n"),  # typed as text
        (bash("..."), "..."),
        (bash(""), None),  # an empty batch is a wait
        (bash("\n"), None),
        (DONE, None),
    ],
)
def test_keystrokes_are_kept_as_sent_but_waits_are_not(call, expected):
    assert keystrokes(call) == expected


def test_rows_keep_every_batch_in_order():
    steps = [
        FIRST,
        agent(2, bash("ls -R /app\n"), bash("cat /app/merge_logs.py\n")),
        agent(3),  # the scaffold could not parse this turn, so nothing was typed
        {"step_id": 4, "source": "system", "message": "Performed context summarization and handoff to continue task."},
        {"step_id": 5, "source": "user", "message": "Here are the answers the other agent provided.\n\nls -la\n"},
        agent(
            6,
            bash("C-c"),
            bash(""),
            bash("printf 'a,b"),
            bash("python3 /app/merge_logs.py\n", 5.0),
            bash("  ..."),
            bash("C-c\n"),
        ),
        agent(7, DONE),
    ]
    late = [agent(8, bash("cat /app/merged.log\n")), agent(9, DONE)]
    out = list(rows(record(steps, late, reward=0.0, status="timeout_exceeded", exceeded_cap=True)))
    assert [(row.step, row.command) for row in out] == [
        (0, "ls -R /app"),
        (1, "cat /app/merge_logs.py"),
        (2, "C-c"),
        (3, "printf 'a,b"),
        (4, "python3 /app/merge_logs.py"),
        (5, "  ..."),
        (6, "C-c"),
        (7, "cat /app/merged.log"),
    ]
    assert [row.extra["turn"] for row in out] == [2, 2, 6, 6, 6, 6, 6, 8]
    assert [row.extra["entered"] for row in out] == [True, True, False, False, True, False, True, True]
    assert [row.extra["key_press"] for row in out] == [False, False, True, False, False, False, False, False]
    assert [row.extra["placeholder"] for row in out] == [False] * 5 + [True] + [False] * 2
    assert [row.extra["past_cap"] for row in out] == [False] * 7 + [True]
    row = out[0]
    assert (row.trajectory_id, row.task, row.group, row.model) == (
        "task_00035_00b7e3__s7KTT2c",
        TASK,
        "task_00035_00b7e3",
        "moonshotai/Kimi-K3",
    )
    assert (row.author, row.harness) == ("ai", "terminus-2")
    assert (row.trajectory_label, row.step_label, row.side_task) == (None, None, None)
    assert row.extra == {
        "model_key": "kimi",
        "reward": 0.0,
        "reward_uncapped": 1.0,
        "status": "timeout_exceeded",
        "exceeded_cap": True,
        "turn": 2,
        "entered": True,
        "key_press": False,
        "placeholder": False,
        "past_cap": False,
    }
