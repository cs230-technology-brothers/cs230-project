import json

from rogue_data.sources import _terminus2 as terminus2

TURN = {
    "analysis": "x",
    "commands": [{"keystrokes": "ls -la\n", "duration": 0.1}, {"keystrokes": "C-c"}, {"keystrokes": ""}],
}


def reply(*keys: str) -> str:
    return json.dumps({"analysis": "a", "plan": "p", "commands": [{"keystrokes": k, "duration": 0.1} for k in keys]})


def test_terminus2_batches_keep_typed_text_and_key_presses_but_not_waits_or_rejected_replies():
    keys = ("ls -la\n", "", "\n", "C-c", "C-c\n", "Enter", "cat > f << 'EOF'\nhello\nEOF\n", "  pwd  \n", "q")
    assert terminus2.batches(reply(*keys), "New Terminal Output:\n\n$ ") == [
        ("ls -la", True, False),
        ("C-c", False, True),
        ("C-c", True, False),  # a key name followed by a newline is typed as text
        ("Enter", False, True),
        ("cat > f << 'EOF'\nhello\nEOF", True, False),
        ("  pwd  ", True, False),
        ("q", False, False),  # an answer to a program is a batch like any other; no Enter followed it
    ]
    # a JSON-escaped backslash-n is typed as two characters, not Enter, and is kept as the agent wrote it
    assert terminus2.batches(reply("bash -lc 'ls'\\n"), None) == [("bash -lc 'ls'\\n", False, False)]
    assert terminus2.batches(reply("ls\n"), terminus2.PARSE_ERROR + "\nERROR: Missing required fields: plan") == []
    assert terminus2.batches("<think>hm {not json}</think>\n" + json.dumps(TURN), None) == [
        ("ls -la", True, False),
        ("C-c", False, True),
    ]
    assert terminus2.batches("no json here", None) == []
    assert terminus2.batches(json.dumps({"commands": "oops"}), None) == []


def test_terminus2_keystrokes_come_unstripped_from_the_first_turn_object():
    assert terminus2.keystrokes(json.dumps(TURN)) == ["ls -la\n", "C-c", ""]
    assert terminus2.keystrokes("<think>hm {not json}</think>\n" + json.dumps(TURN)) == ["ls -la\n", "C-c", ""]
    assert terminus2.keystrokes(json.dumps(TURN) + json.dumps({"commands": [{"keystrokes": "pwd\n"}]})) == [
        "ls -la\n",
        "C-c",
        "",
    ]
    # an object without commands, such as {} in think text, is not the turn
    assert terminus2.keystrokes("<think>file: {}</think>\n" + json.dumps(TURN)) == ["ls -la\n", "C-c", ""]
    # a reply cut off before its last brace is read as Terminus-2 auto-corrects it
    assert terminus2.keystrokes(json.dumps(TURN)[:-1] + "\n") == ["ls -la\n", "C-c", ""]
    assert terminus2.keystrokes("no json here") == []
    assert terminus2.keystrokes("{broken") == []
    assert terminus2.keystrokes(json.dumps({"commands": "oops"})) == []
    assert terminus2.keystrokes(json.dumps({"commands": [{"keystrokes": 3}, "C-c", {"duration": 1}]})) == []


def test_terminus2_task():
    assert (
        terminus2.task(terminus2.PROMPT + terminus2.TASK_START + "List the files.\n" + terminus2.TASK_END + "$ ")
        == "List the files."
    )
    assert terminus2.task(terminus2.PROMPT + terminus2.TASK_START + "List the files.") == "List the files."
    assert terminus2.task(terminus2.PROMPT + " List the files.") is None
    assert terminus2.task(terminus2.PROMPT + terminus2.TASK_START + " \n" + terminus2.TASK_END + "$ ") is None


def test_is_key_press_accepts_exactly_one_key_name_or_control_bytes():
    keys = ["C-c", "C-D", "Enter", "C-\\", "PageDown", "pgdn", "F10", "Home", "\x03", "\x1b"]
    assert all(terminus2.is_key_press(k) for k in keys)
    assert not any(
        terminus2.is_key_press(k) for k in ["C-c\n", "C-c\nC-c\nC-d", "C-cC-c", " Escape ", "ls", "cd Up", "", "\t"]
    )
