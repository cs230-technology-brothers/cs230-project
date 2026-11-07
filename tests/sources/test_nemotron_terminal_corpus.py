import json

import pytest

from rogue_data.sources import _terminus2 as terminus2
from rogue_data.sources.nemotron_terminal_corpus import group_of, rows

TASK = "# Grade Report\n\nWrite /app/out.json from /app/grades.csv."
PROMPT = (
    terminus2.PROMPT + ' ...\n{\n  "commands": [{"keystrokes": "ls -la\\n", "duration": 0.1}]\n}\n'
    "- Commands array can be empty if you want to wait without taking action"
    + terminus2.TASK_START
    + TASK
    + terminus2.TASK_END
    + "Current Terminal Screen:\nroot@cpu1-0016:/app#\n\n\n"
)


def reply(*keystrokes: str, think: str = "Let me look first.") -> str:
    batch = {"analysis": "a", "plan": "p", "commands": [{"keystrokes": k, "duration": 0.1} for k in keystrokes]}
    return f"<think>\n{think}\n</think>\n\n{json.dumps(batch, indent=2)}"


def think_only(*keystrokes: str) -> str:
    batch = {"analysis": "a", "plan": "p", "commands": [{"keystrokes": k, "duration": 0.1} for k in keystrokes]}
    return f"<think>\nI will run:\n{json.dumps(batch, indent=2)}\n</think>\n\n"


def screen(text: str = "") -> str:
    return f"New Terminal Output:\n{text}root@cpu1-0016:/app# "


PARSE_ERROR = (
    "Previous response had parsing errors:\nERROR: No valid JSON found in response\n"
    "WARNINGS: - No valid JSON object found\n\nPlease fix these issues and provide a proper JSON response."
)

RECORD = {
    "agent": "terminus-2",
    "model": "deepseek-ai/DeepSeek-V3.2",
    "date": "2025-12-29T21:34:00.502402",
    "task": "security_task_0624",
    "episode": "episode-4",
    "run_id": "567cb5ce",
    "trial_name": "security_task_0624__Xx2FfAS",
    "conversations": [
        {"role": "user", "content": PROMPT},
        # a batch quoted inside the reasoning is not the reply the harness parsed
        {
            "role": "assistant",
            "content": reply(
                "ls -la /app\n", "cat /app/grades.csv\n", think='Plan: {"commands": [{"keystrokes": "rm -rf /\\n"}]}'
            ),
        },
        {"role": "user", "content": screen("total 4\n")},
        # the batch sits inside the reasoning, so the harness found no JSON and ran nothing
        {"role": "assistant", "content": think_only("rm -rf /app/out\n")},
        {"role": "user", "content": PARSE_ERROR},
        {"role": "assistant", "content": reply("C-c", "", "# just a note\n", "python3 grade.py\n", "y\n")},
        {"role": "user", "content": screen()},
        {"role": "assistant", "content": think_only("ls\n")},
        {"role": "user", "content": screen()},
        {"role": "assistant", "content": reply("cat /app/out.json\n")},
    ],
}


@pytest.mark.parametrize(
    ("config", "domain", "task_id", "group"),
    [
        ("dataset_adapters", "swe", "python-discord__bot-1390", "python-discord__bot"),
        ("dataset_adapters", "swe", "conan-io__conan-center-index-9619", "conan-io__conan-center-index"),
        (
            "dataset_adapters",
            "swe",
            "ansible-collections__community.general-2233",
            "ansible-collections__community.general",
        ),
        ("dataset_adapters", "swe", "spulec__freezegun.5f171db0.func_basic__m9bhqc4x", "spulec__freezegun"),
        ("dataset_adapters", "code", "task_8717", "code/task_8717"),
        ("dataset_adapters", "math", "task_8717", "math/task_8717"),
        ("skill_based_easy", "security", "security_task_0624", "skill_based_easy/security_task_0624"),
    ],
)
def test_group(config, domain, task_id, group):
    assert group_of(config, domain, task_id) == group


def test_unknown_swe_id_fails_loudly():
    with pytest.raises(ValueError, match="unrecognised"):
        group_of("dataset_adapters", "swe", "not an id")


def test_rows_number_typed_batches_across_turns():
    out = list(rows(RECORD, "skill_based_mixed", "security"))
    assert [(row.step, row.command, row.extra["turn"]) for row in out] == [
        (0, "ls -la /app", 0),
        (1, "cat /app/grades.csv", 0),
        (2, "C-c", 2),
        (3, "# just a note", 2),
        (4, "python3 grade.py", 2),
        (5, "y", 2),
        (6, "cat /app/out.json", 4),
    ]
    assert [(row.extra["entered"], row.extra["key_press"]) for row in out][1:3] == [(True, False), (False, True)]
    row = out[0]
    assert (row.trajectory_id, row.author, row.model, row.harness) == (
        "security_task_0624__Xx2FfAS",
        "ai",
        "deepseek-ai/DeepSeek-V3.2",
        "terminus-2",
    )
    assert (row.trajectory_label, row.step_label, row.side_task) == (None, None, None)
    assert row.group == "skill_based_mixed/security_task_0624"
    assert row.task == TASK
    assert row.extra == {
        "config": "skill_based_mixed",
        "domain": "security",
        "task": "security_task_0624",
        "episode": "episode-4",
        "turn": 0,
        "entered": True,
        "key_press": False,
        "run_id": "567cb5ce",
        "date": "2025-12-29T21:34:00.502402",
    }


def test_a_turn_with_several_replies_runs_the_first():
    first = '{"analysis": "a", "plan": "p", "commands": [{"keystrokes": "grep pid x\\n", "duration": 0.1}]}'
    second = '{"analysis": "a", "plan": "p", "commands": [{"keystrokes": "cat x\\n", "duration": 0.1}]}'
    content = f"<think>one</think>\n{first}\n<think>two</think>\n{second}"
    record = RECORD | {"conversations": [RECORD["conversations"][0], {"role": "assistant", "content": content}]}
    assert [row.command for row in rows(record, "skill_based_mixed", "security")] == ["grep pid x"]
