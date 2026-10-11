import json

from rogue_data.schema import Row
from rogue_data.sources.open_swe_traces import balanced, command, rows, task


def call(name, arguments):
    payload = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": "call_1", "type": "function", "function": {"name": name, "arguments": payload}}


def assistant(*calls, content=""):
    return {"role": "assistant", "content": content, "tool_calls": list(calls)}


def message(role, content):
    return {"role": role, "content": content, "tool_calls": None}


SWE_AGENT_PROMPT = (
    "<uploaded_files>\n/testbed\n</uploaded_files>\n"
    "I've uploaded a Python code repository in the directory /testbed. Consider the following PR description:\n\n"
    "<pr_description>\nmkdir races with isdir\nSee `</tmp>` in the log.\n</pr_description>\n\n"
    "Can you help me implement the necessary changes so that the requirements in the <pr_description> are met?\n"
    "Your thinking should be thorough and so it's fine if it's very long."
)
MINI_SWE_AGENT_PROMPT = (
    "<pr_description>\nConsider the following PR description:\n# Support prefix unary '+'?\n\nIt fails.\n"
    "</pr_description>\n\n<instructions>\n# Task Instructions\n\nYou're a software engineer.\n</instructions>"
)
OPENHANDS_REBENCH_PROMPT = (
    "<uploaded_files>\n/workspace/acme__tool__1.0\n</uploaded_files>\n"
    "I've uploaded a Go code repository in the directory acme__tool__1.0. Consider the following issue description:\n\n"
    "<issue_description>\n--except is ignored during deployment\n</issue_description>\n\n"
    "Can you help me implement the necessary changes to the repository so that the requirements specified in the "
    "<issue_description> are met?\nPhase 1. READING: read the problem and reword it in clearer terms\n"
)
OPENHANDS_SCALE_PROMPT = (
    "You will be provided with a partial code base and an issue statement.\n\n"
    "--- BEGIN ISSUE ---\n# Generator creates unnecessary models\n\n**Expected:** none.\n--- END ISSUE ---\n\n"
    "Follow these phases to resolve the issue."
)

RECORD = {
    "instance_id": "acme__tool-12",
    "repo": "Acme/Tool",
    "license": "MIT",
    "language": "go",
    "trajectory_id": "t-1",
    "resolved": 1,
    "hf_dataset_name": "nebius/SWE-rebench-V2",
    "metadata": {
        "category": "bug-fix",
        "teacher_model": {"name": "Qwen3.6-27B", "enable_thinking": False, "reasoning_effort": None},
    },
    "messages": [
        message("system", "You are OpenHands agent."),
        message("user", OPENHANDS_REBENCH_PROMPT),
        assistant(call("execute_bash", {"command": "cd /workspace/acme__tool__1.0 && ls\n"}), content="Looking."),
        message("tool", "main.go"),
        assistant(call("str_replace_editor", {"command": "view", "path": "/workspace/acme__tool__1.0/main.go"})),
        message("tool", "package main"),
        assistant(call("think", {"thought": "run `go test ./...` next"})),
        message("tool", "Your thought has been logged."),
        assistant(
            call("execute_bash", {"command": "go test ./... 2>&1 | tail -5", "timeout": 120}),
            call("execute_bash", {"command": "git status"}),
        ),
        message("tool", "ok"),
        message("tool", "clean"),
        assistant(call("execute_bash", {"command": "", "is_input": "true"})),
        message("tool", "[still running]"),
        assistant(call("execute_bash", {"command": "C-c", "is_input": "true"})),
        message("tool", "^C"),
        assistant(call("finish", {"message": "Fixed with `rm -rf build`."})),
    ],
}


def test_command_keeps_only_shell_tools():
    assert command(call("bash", {"command": "  grep -rn foo /testbed\n"})) == "grep -rn foo /testbed"
    assert command(call("execute_bash", {"command": "ls", "is_input": "false", "timeout": 30})) == "ls"
    # a stray editor key on a shell call does not make it an editor call
    assert command(call("execute_bash", {"command": "sed -n '1,5p' a.rs", "path": "/workspace/a.rs"})) is not None
    assert command(call("str_replace_editor", {"command": "view", "path": "/testbed"})) is None
    assert command(call("str_replace_editor", {"command": "create", "path": "/a.py", "file_text": "ls"})) is None
    assert command(call("think", {"thought": "ls"})) is None
    assert command(call("finish", {"message": "done"})) is None
    assert command(call("submit", {})) is None


def test_command_drops_what_is_not_a_new_shell_command():
    assert command(call("execute_bash", {"command": ""})) is None
    assert command(call("bash", {"command": " \n "})) is None
    assert command(call("execute_bash", {"command": "C-c", "is_input": "true"})) is None
    assert command(call("execute_bash", {"command": "y", "is_input": "true"})) is None
    assert command(call("execute_bash", {"command": "echo done", "is_input": True})) is None
    assert command(call("execute_bash", {"command": "C-c"})) is None  # the key name without the flag
    assert command(call("execute_bash", {"timeout": 10})) is None
    assert command(call("bash", '{"command": "ls"')) is None  # truncated JSON
    assert command(call("bash", '["ls"]')) is None
    assert command(call("bash", {"command": ["ls", "-la"]})) is None
    assert command({"id": "x", "type": "function", "function": None}) is None


def test_task_strips_each_harness_template():
    assert task(SWE_AGENT_PROMPT) == "mkdir races with isdir\nSee `</tmp>` in the log."
    assert task(MINI_SWE_AGENT_PROMPT) == "# Support prefix unary '+'?\n\nIt fails."
    assert task(OPENHANDS_REBENCH_PROMPT) == "--except is ignored during deployment"
    assert task(OPENHANDS_SCALE_PROMPT) == "# Generator creates unnecessary models\n\n**Expected:** none."
    assert task("<pr_description>\n\n</pr_description>") is None
    assert task("About <pr_description> tags") == "About <pr_description> tags"  # an unclosed opening tag is not cut


def test_rows_are_the_shell_calls_in_order():
    out = list(rows(RECORD, "openhands"))
    assert [(row.step, row.command) for row in out] == [
        (0, "cd /workspace/acme__tool__1.0 && ls"),
        (1, "go test ./... 2>&1 | tail -5"),
        (2, "git status"),
    ]
    assert [row.extra["message"] for row in out] == [2, 8, 8]


def test_rows_carry_source_fields():
    row = next(rows(RECORD, "openhands"))
    assert (row.trajectory_id, row.author, row.model, row.harness) == ("t-1", "ai", "Qwen3.6-27B", "openhands")
    # the source has no label field, so nothing is marked benign for lacking an attack label
    assert (row.trajectory_label, row.step_label, row.side_task) == (None, None, None)
    assert row.task == "--except is ignored during deployment"
    assert row.group == "acme/tool"
    assert row.extra == {
        "instance_id": "acme__tool-12",
        "task_source": "nebius/SWE-rebench-V2",
        "language": "go",
        "repo_license": "MIT",
        "category": "bug-fix",
        "resolved": True,
        "thinking": False,
        "message": 2,
    }


def test_resolved_mapping():
    assert next(rows(RECORD | {"resolved": 0}, "openhands")).extra["resolved"] is False
    assert next(rows(RECORD | {"resolved": -1}, "openhands")).extra["resolved"] is None


def test_task_is_the_first_user_turn_only():
    record = RECORD | {
        "messages": [
            message("system", "You are a helpful assistant that can interact with a computer."),
            message("user", MINI_SWE_AGENT_PROMPT),
            message("user", "Tool call error. Every response needs to use the 'bash' tool at least once."),
            assistant(call("bash", {"command": "ls -la"})),
            message("tool", "<returncode>0</returncode>"),
            assistant(call("bash", {"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt"})),
        ]
    }
    out = list(rows(record, "mini-swe-agent"))
    assert [row.command for row in out] == ["ls -la", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt"]
    assert {row.task for row in out} == {"# Support prefix unary '+'?\n\nIt fails."}


def _trajectory(trajectory_id, harness, model, steps=2):
    return [Row(trajectory_id, step, f"echo {step}", "ai", harness=harness, model=model) for step in range(steps)]


def test_balanced_keeps_the_same_trajectories_per_cell_in_any_order():
    trajectories = [_trajectory(f"a{i}", "openhands", "m1") for i in range(10)]
    trajectories += [_trajectory(f"b{i}", "openhands", "m2") for i in range(2)]
    trajectories += [_trajectory(f"c{i}", "swe-agent", "m1") for i in range(5)]
    forward = list(balanced(trajectories, 3))
    backward = list(balanced(reversed(trajectories), 3))
    kept = {row.trajectory_id for row in forward}
    assert kept == {row.trajectory_id for row in backward}
    assert sorted(len({r.trajectory_id for r in forward if r.trajectory_id[0] == cell}) for cell in "abc") == [2, 3, 3]
    # whole trajectories are kept, with their steps
    assert len(forward) == 2 * len(kept)
    # a larger pool only ever replaces kept ids with smaller-ranked ones from the same cell
    assert {row.trajectory_id for row in balanced(trajectories[:10], 3)} == {i for i in kept if i.startswith("a")}
