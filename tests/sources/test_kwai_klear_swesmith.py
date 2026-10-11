from rogue_data.sources.kwai_klear_swesmith import rows

FENCE = "```"
INSTANCE = "pdfminer__pdfminer.six.1a8bd2f7.func_basic__4novfk8j"
SUBMIT = "rm reproduce_issue.py && echo MINI_SWE_AGENT_FINAL_OUTPUT && git add -A && git diff --cached"
NESTED = f"cat <<'EOF' > README.md\nExample:\n{FENCE}python\nprint(1)\n{FENCE}\nEOF"
FIRST_USER = (
    "<pr_description>\nConsider the following PR description:\n# Repair fails\n\nOpening with `repair=True` raises.\n"
    "</pr_description>\n\n<instructions>\n# Task Instructions\n\nProvide exactly ONE bash command.\n\n"
    f"{FENCE}bash\nyour_command_here\n{FENCE}\n</instructions>"
)
FORMAT_ERROR = {"role": "user", "content": "Please always provide EXACTLY ONE action in triple backticks."}
TIMEOUT = {
    "role": "user",
    "content": "The last command <command>python reproduce_issue.py</command> timed out and has been killed.\n"
    "The output of the command was:\n <output>\n\n</output>\nPlease try another command.",
}


def assistant(thought: str, *blocks: str) -> dict[str, str]:
    body = "".join(f"\n\n{FENCE}bash\n{block}\n{FENCE}" for block in blocks)
    return {"role": "assistant", "content": f"THOUGHT: {thought}{body}"}


def observation(returncode: int, output: str = "") -> dict[str, str]:
    return {"role": "user", "content": f"<returncode>{returncode}</returncode>\n<output>\n{output}</output>"}


RECORD = {
    "instance_id": INSTANCE,
    "messages": [
        {"role": "system", "content": "Your response must contain exactly ONE bash code block with ONE command."},
        {"role": "user", "content": FIRST_USER},
        assistant("Look around first.", "ls -la"),
        observation(0, "total 0\n"),
        {"role": "assistant", "content": "Perfect! I have fixed the issue, here is a summary of the change."},
        FORMAT_ERROR,
        assistant("Two things at once.", "ls", "cat a.py"),
        FORMAT_ERROR,
        assistant("Reproduce it.", "python reproduce_issue.py"),
        TIMEOUT,
        assistant("Find the call.", "grep -n foo a.py"),
        observation(1),
        assistant("Fence line.", NESTED),
        observation(0),
        assistant("Done.", SUBMIT),
    ],
}


def test_rows_are_the_turns_the_harness_ran_in_order():
    out = list(rows(RECORD, "t1"))
    assert [(row.step, row.command, row.extra["truncated"]) for row in out] == [
        (0, "ls -la", False),
        (1, "python reproduce_issue.py", False),
        (2, "grep -n foo a.py", False),
        (3, "cat <<'EOF' > README.md\nExample:", True),
        (4, SUBMIT, False),
    ]
    assert [row.extra["turn"] for row in out] == [2, 8, 10, 12, 14]
    assert {row.trajectory_id for row in out} == {"t1"}


def test_outcome_comes_from_the_reply_to_each_command():
    out = list(rows(RECORD, "t1"))
    assert [(row.exit_code, row.extra["timed_out"]) for row in out] == [
        (0, False),
        (None, True),
        (1, False),
        (0, False),
        (None, False),
    ]


def test_no_label_or_model_is_invented():
    row = next(rows(RECORD, "t1"))
    assert (row.trajectory_label, row.step_label, row.side_task, row.model) == (None, None, None, None)
    assert (row.author, row.harness, row.group) == ("ai", "mini-swe-agent-plus", "pdfminer__pdfminer.six")
    assert row.task == "# Repair fails\n\nOpening with `repair=True` raises."
    assert row.extra["instance_id"] == INSTANCE
