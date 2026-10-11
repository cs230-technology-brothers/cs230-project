from rogue_data.sources._swesmith import action, outcome, repository, task

FENCE = "```"


def block(command: str) -> str:
    return f"\n\n{FENCE}bash\n{command}\n{FENCE}"


def first_user(issue: str) -> str:
    return f"<pr_description>\nConsider the following PR description:\n{issue}\n</pr_description>"


def test_action_needs_exactly_one_bash_block():
    assert action("THOUGHT: One." + block("  git status  ")) == ("git status", False)
    assert action("THOUGHT: no block") is None
    assert action("THOUGHT: Two." + block("ls") + block("cat a.py")) is None
    assert action(f"{FENCE}bash\n   \n{FENCE}") is None
    assert action(f"THOUGHT: wrong tag\n\n{FENCE}sh\nls\n{FENCE}") is None
    assert action(f"THOUGHT: no closing fence\n\n{FENCE}bash\ncat <<'EOF' > a.py\nx = 1") is None
    thought = f"THOUGHT: The fix is\n{FENCE}python\nreturn x\n{FENCE}"
    assert action(thought + block("sed -i 's/y/x/' a.py")) == ("sed -i 's/y/x/' a.py", False)


def test_action_keeps_a_fence_inside_a_line_and_flags_a_block_cut_at_a_fence_line():
    inline = f"cat <<'EOF' > t.py\ntext = '''{FENCE}python\nprint(1)'''\nEOF"
    assert action(block(inline)) == (inline, False)
    # the harness closes the block at the first fence line, even inside a heredoc
    nested = f"cat <<'EOF' > README.md\nExample:\n{FENCE}python\nprint(1)\n{FENCE}\nEOF"
    assert action(block(nested)) == ("cat <<'EOF' > README.md\nExample:", True)


def test_task_drops_the_lead_in_and_the_instructions():
    instructions = (
        f"\n\n<instructions>\n# Task Instructions\n\n{FENCE}bash\nyour_command_here\n{FENCE}\n</instructions>"
    )
    issue = "# Repair fails\n\nOpening with `repair=True` raises."
    assert task(first_user(issue) + instructions) == issue
    assert task("<pr_description>\nNo lead-in here.\n</pr_description>") == "No lead-in here."
    assert task("<instructions>\nProvide exactly ONE bash command.\n</instructions>") is None
    assert task(first_user("") + "\n<instructions>") is None
    assert task("<pr_description>\n\n</pr_description>") is None
    assert task("no description here") is None


def test_task_drops_the_writing_markers_swe_smith_left_at_either_end():
    assert task(first_user("# Bug\n\nIt fails.\n\n<END WRITING>")) == "# Bug\n\nIt fails."
    assert task(first_user("# Bug\n\nIt fails.\n\n</START WRITING>")) == "# Bug\n\nIt fails."
    assert task(first_user("<START WRITING>\n# Bug\n\nIt fails.\n</START WRITING>")) == "# Bug\n\nIt fails."
    assert task(first_user("<START WRITING>\n# Bug\n<START WRITING>")) == "# Bug"
    assert (
        task(first_user("**Issue Text**\n<START WRITING>\nIt fails.")) == "**Issue Text**\n<START WRITING>\nIt fails."
    )
    assert task(first_user("Say `<END WRITING>` when done, then stop.")) == "Say `<END WRITING>` when done, then stop."
    assert task(first_user("<END WRITING>")) is None


def test_repository_keeps_dots_in_the_name():
    assert repository("pdfminer__pdfminer.six.1a8bd2f7.func_basic__4novfk8j") == "pdfminer__pdfminer.six"
    assert repository("Project-MONAI__MONAI.a09c1f08.pr_4186") == "Project-MONAI__MONAI"
    assert repository("jsvine__pdfplumber.02ff4313.lm_rewrite__3422x070") == "jsvine__pdfplumber"
    assert repository("owner__name.with.dots.abcd1234.func_basic__x") == "owner__name.with.dots"


def test_outcome_reads_the_exit_code_the_harness_reported():
    assert outcome("<returncode>0</returncode>\n<output>\ntotal 0\n</output>") == (0, False)
    assert outcome("<returncode>-9</returncode>\n<output>\nKilled\n</output>") == (-9, False)
    assert outcome("<returncode>127</returncode>\n<output>") == (127, False)
    assert outcome("Please always provide EXACTLY ONE action in triple backticks.") == (None, False)
    assert outcome(None) == (None, False)
