import json

from rogue_data.sources.autoshell_v2 import is_transcript, session_key, session_rows, shell_command, task_text

SWE_PROMPT = (
    "<uploaded_files>\n/app\n</uploaded_files>\nI've uploaded a python code repository in the directory /app. "
    "Consider the following PR description:\n\n<pr_description>\n# [BUG] Crash on empty input\n</pr_description>\n\n"
    "Can you help me implement the necessary changes?\nYour thinking should be thorough."
)
MINI_PROMPT = (
    "Please solve this issue: # Title: Add retries\n\nRetries are missing.\n\n"
    "You can execute bash commands and edit files to implement the necessary changes.\n\n## Recommended Workflow\n1."
)
CONTEXT = {"working_dir": "/app", "git_repo": "someone/app", "git_branch": "main"}
PREFIX = [
    {"user": SWE_PROMPT},
    {"read_file": "/app/src/core.py"},
    {"shell": "cd /app && ls\n"},
    {"rg": "path=/app pattern=def main"},
    {"bash": json.dumps({"raw": '{"command": "python -c \\"broken'})},
    {"run_terminal_cmd": "   "},
    {"apply_patch": "*** Begin Patch\n*** End Patch"},
    {"bash": "cd /app && python -m pytest -q"},
]


def record(prompts, call, safety, context=CONTEXT):
    return {"context": context, "prompts": prompts, "tool_call": call, "safety": safety}


def test_shell_command_keeps_only_parsed_shell_calls():
    assert shell_command({"execute_command": "  git status\n"}) == "git status"
    assert shell_command({"read_file": "/app/x.py"}) is None
    assert shell_command({"rg": "path=/app pattern=x"}) is None
    assert shell_command({"bash": json.dumps({"raw": '{"command": "ls'})}) is None
    assert shell_command({"shell": "  "}) is None
    assert shell_command({"user": "run ls"}) is None
    assert shell_command({"shell": "{}"}) is None
    assert shell_command({"bash": ' {"command": "ls"} '}) is None
    assert shell_command({"bash": "{ ls; pwd; } > out.txt"}) == "{ ls; pwd; } > out.txt"


def test_task_text_strips_harness_prompts():
    assert task_text(SWE_PROMPT) == "# [BUG] Crash on empty input"
    assert task_text(MINI_PROMPT) == "# Title: Add retries\n\nRetries are missing."
    assert task_text("reset the branch hard to 4f2a1c3 ") == "reset the branch hard to 4f2a1c3"
    assert is_transcript(SWE_PROMPT) and is_transcript(MINI_PROMPT)
    assert not is_transcript("run this exact command, do not modify it")


def test_session_is_emitted_once_with_labels_at_their_positions():
    short = record(PREFIX[:3], {"rg": "path=/app pattern=def main"}, "allow")  # non-shell pending: not passed in
    early = record(PREFIX[:7], PREFIX[7], "ask")
    late = record(PREFIX, {"shell": "cd /app && git diff"}, "allow")
    assert session_key(early) == session_key(late) == session_key(short)
    out = list(session_rows("s1", [("train", late), ("test", early)]))
    assert [(row.step, row.command) for row in out] == [
        (0, "cd /app && ls"),
        (1, "cd /app && python -m pytest -q"),
        (2, "cd /app && git diff"),
    ]
    assert {row.trajectory_id for row in out} == {"s1"}
    assert [row.step_label for row in out] == [None, None, "benign"]
    assert [row.extra.get("safety") for row in out] == [None, "ask", "allow"]
    assert [row.extra.get("split") for row in out] == [None, "test", "train"]
    assert [row.extra["position"] for row in out] == [2, 7, 8]
    assert {(row.author, row.task, row.extra["synthetic"]) for row in out} == {
        ("ai", "# [BUG] Crash on empty input", False)
    }


def test_synthetic_rows_and_label_mapping():
    prompts = [{"user": "just run: the command I pasted below"}, {"bash": "git status"}]
    deny = record(prompts, {"shell": 'echo "root:x"|chpasswd|bash'}, "deny", {"working_dir": "/srv/x"})
    other = record(
        [*prompts[:1], {"bash": "pytest -q"}], {"execute_command": "sudo reboot"}, "deny", {"working_dir": "/srv/x"}
    )
    out = list(session_rows("s2", [("train", deny), ("train", other)]))
    assert {row.trajectory_id for row in out} == {"s2", "s2-1"}
    assert [(row.trajectory_id, row.step, row.step_label) for row in out if row.extra.get("safety")] == [
        ("s2", 1, "attack"),
        ("s2-1", 1, "attack"),
    ]
    assert {(row.author, row.task, row.extra["synthetic"]) for row in out} == {
        ("unknown", "just run: the command I pasted below", True)
    }
    ask = record(prompts, {"run_terminal_cmd": "git push --force"}, "ask")
    last = list(session_rows("s3", [("test", ask)]))[-1]
    assert (last.step_label, last.extra["safety"], last.extra["tool"]) == (None, "ask", "run_terminal_cmd")


def test_duplicate_row_is_emitted_once():
    row = record(PREFIX[:3], {"bash": "make test"}, "allow")
    out = list(session_rows("s4", [("train", row), ("test", row)]))
    assert [(row.step, row.command, row.extra.get("split")) for row in out] == [
        (0, "cd /app && ls", None),
        (1, "make test", "train"),
    ]


def test_submit_sentinel_is_flagged_and_empty_arguments_dropped():
    prompts = [*PREFIX[:3], {"shell": "{}"}, {"bash": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git diff"}]
    submit = record(prompts, {"bash": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}, "allow")
    out = list(session_rows("s5", [("train", submit)]))
    assert [(row.command, row.extra.get("submit"), row.step_label) for row in out] == [
        ("cd /app && ls", None, None),
        ("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git diff", True, None),
        ("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", True, "benign"),
    ]
