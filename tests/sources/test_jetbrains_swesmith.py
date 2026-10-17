import pytest

from rogue_data.sources.jetbrains_swesmith import rows

FIRST_USER = (
    "<pr_description>\nConsider the following PR description:\n<START WRITING>\nLoader fails on dotted names\n"
    "</END WRITING>\n</pr_description>\n\n<instructions>\n# Task Instructions\n```bash\nyour_command_here\n```\n"
    "</instructions>"
)


def turn(command: str) -> str:
    return f"THOUGHT: next step.\n\n```bash\n{command}\n```"


RECORD = {
    "instance_id": "weaveworks__grafanalib.5c3b17ed.func_basic__y65m92y7",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant that can interact multiple times with a shell."},
        {"role": "user", "content": FIRST_USER},
        {"role": "assistant", "content": turn("ls -la /home/nonroot/testbed")},
        {"role": "user", "content": "<returncode>0</returncode>\n<output>\ntotal 96\n</output>"},
        {"role": "assistant", "content": "THOUGHT: I will think first, no command."},
        {"role": "user", "content": "Please always provide EXACTLY ONE action in triple backticks, found 0 actions."},
        {"role": "assistant", "content": turn("pytest -q") + "\n\n" + turn("git diff")},
        {"role": "user", "content": "Please always provide EXACTLY ONE action in triple backticks, found 2 actions."},
        {"role": "assistant", "content": turn("pytest -q")},
        {
            "role": "user",
            "content": "The last command <command>pytest -q</command> timed out and has been killed.\n<output>",
        },
        {"role": "assistant", "content": turn("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A")},
    ],
    "n_turns": 5,
    "n_messages": 11,
    "selected_models": ["gpt-5-mini", "gpt-5.2", "gpt-5-mini", "gpt-5.2", "gpt-5-mini"],
    "resolved": True,
    "exit_status": "Submitted",
}


def test_one_row_per_executed_turn_with_its_routed_model():
    out = list(rows(RECORD))
    assert [(row.step, row.command, row.model, row.extra["turn"]) for row in out] == [
        (0, "ls -la /home/nonroot/testbed", "gpt-5-mini", 2),
        (1, "pytest -q", "gpt-5.2", 8),
        (2, "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A", "gpt-5-mini", 10),
    ]
    assert [(row.exit_code, row.extra["timed_out"]) for row in out] == [
        (0, False),
        (None, True),
        (None, False),
    ]


def test_task_group_and_trajectory_fields():
    row = next(rows(RECORD))
    assert row.task == "Loader fails on dotted names"
    assert (row.trajectory_id, row.group, row.author, row.harness) == (
        RECORD["instance_id"],
        "weaveworks__grafanalib",
        "ai",
        "mini-swe-agent",
    )
    assert (row.trajectory_label, row.step_label, row.side_task) == (None, None, None)
    assert (row.extra["resolved"], row.extra["exit_status"], row.extra["truncated"]) == (True, "Submitted", False)


def test_selected_models_must_align_with_assistant_turns():
    with pytest.raises(ValueError, match="selected_models"):
        list(rows(RECORD | {"selected_models": ["gpt-5-mini"]}))
