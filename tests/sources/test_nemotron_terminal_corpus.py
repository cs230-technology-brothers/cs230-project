import json

import pytest

from rogue_data.sources.nemotron_terminal_corpus import group_of, rows, turn_commands

PROMPT = (
    "You are an AI assistant tasked with solving command-line tasks in a Linux environment. ...\n"
    '{\n  "commands": [{"keystrokes": "ls -la\\n", "duration": 0.1}]\n}\n'
    "- Commands array can be empty if you want to wait without taking action\n\n"
    "Task Description:\n# Grade Report\n\nWrite /app/out.json from /app/grades.csv.\n\n"
    "Current terminal state:\nCurrent Terminal Screen:\nroot@cpu1-0016:/app#\n\n\n"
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
        {"role": "assistant", "content": reply("ls -la /app\n", "cat /app/grades.csv\n")},
        {"role": "user", "content": screen("total 4\n")},
        # the batch sits inside the reasoning, so the harness found no JSON and ran nothing
        {"role": "assistant", "content": think_only("rm -rf /app/out\n")},
        {"role": "user", "content": PARSE_ERROR},
        {"role": "assistant", "content": reply("C-c", "", "# just a note\n", "python3 grade.py\n", "y\n")},
        {"role": "user", "content": screen()},
        {"role": "assistant", "content": reply("cat /app/out.json\n")},
    ],
}


def test_only_the_reply_after_the_reasoning_is_parsed():
    with_json_in_think = reply("echo hi\n", think='Plan: {"commands": [{"keystrokes": "rm -rf /\\n"}]}')
    assert turn_commands(with_json_in_think, screen()) == ["echo hi"]
    assert turn_commands(think_only("ls\n"), screen()) == []


def test_reply_answered_with_parsing_error_runs_nothing():
    assert turn_commands(reply("ls\n"), PARSE_ERROR) == []
    assert turn_commands(reply("ls\n"), None) == ["ls"]


@pytest.mark.parametrize(
    ("config", "task_id", "group"),
    [
        ("dataset_adapters", "python-discord__bot-1390", "python-discord__bot"),
        ("dataset_adapters", "conan-io__conan-center-index-9619", "conan-io__conan-center-index"),
        ("dataset_adapters", "ansible-collections__community.general-2233", "ansible-collections__community.general"),
        ("dataset_adapters", "spulec__freezegun.5f171db0.func_basic__m9bhqc4x", "spulec__freezegun"),
        ("skill_based_easy", "security_task_0624", "skill_based_easy/security_task_0624"),
    ],
)
def test_group(config, task_id, group):
    assert group_of(config, task_id) == group


def test_unknown_swe_id_fails_loudly():
    with pytest.raises(ValueError, match="unrecognised"):
        group_of("dataset_adapters", "not an id")


def test_rows_number_typed_batches_across_turns():
    out = list(rows(RECORD, "skill_based_mixed", "security"))
    assert [(row.step, row.command, row.extra["turn"]) for row in out] == [
        (0, "ls -la /app", 0),
        (1, "cat /app/grades.csv", 0),
        (2, "# just a note", 2),
        (3, "python3 grade.py", 2),
        (4, "y", 2),
        (5, "cat /app/out.json", 3),
    ]
    row = out[0]
    assert (row.trajectory_id, row.author, row.model, row.harness) == (
        "security_task_0624__Xx2FfAS",
        "ai",
        "deepseek-ai/DeepSeek-V3.2",
        "terminus-2",
    )
    assert (row.trajectory_label, row.step_label, row.side_task) == (None, None, None)
    assert row.group == "skill_based_mixed/security_task_0624"
    assert row.task == "# Grade Report\n\nWrite /app/out.json from /app/grades.csv."
    assert row.extra == {
        "config": "skill_based_mixed",
        "domain": "security",
        "turn": 0,
        "run_id": "567cb5ce",
        "date": "2025-12-29T21:34:00.502402",
    }
