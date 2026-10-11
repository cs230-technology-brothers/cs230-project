import json

from rogue_data.parse import (
    TASK_END,
    TASK_START,
    TERMINUS2_PROMPT,
    is_keys,
    terminus2_commands,
    terminus2_keystrokes,
    terminus2_task,
)

TURN = {
    "analysis": "x",
    "commands": [{"keystrokes": "ls -la\n", "duration": 0.1}, {"keystrokes": "C-c"}, {"keystrokes": ""}],
}


def test_terminus2_commands_skips_tmux_keys_and_prose():
    assert terminus2_commands("<think>hm {not json}</think>\n" + json.dumps(TURN)) == ["ls -la"]
    assert terminus2_commands("no json here") == []
    assert terminus2_commands(json.dumps({"commands": "oops"})) == []


def test_terminus2_keystrokes_come_unstripped_from_the_first_json_object():
    assert terminus2_keystrokes(json.dumps(TURN)) == ["ls -la\n", "C-c", ""]
    assert terminus2_keystrokes("<think>hm {not json}</think>\n" + json.dumps(TURN)) == ["ls -la\n", "C-c", ""]
    assert terminus2_keystrokes(json.dumps(TURN) + json.dumps({"commands": [{"keystrokes": "pwd\n"}]})) == [
        "ls -la\n",
        "C-c",
        "",
    ]
    assert terminus2_keystrokes("<think>{}</think>\n" + json.dumps(TURN)) == []
    assert terminus2_keystrokes("no json here") == []
    assert terminus2_keystrokes("{broken") == []
    assert terminus2_keystrokes(json.dumps({"commands": "oops"})) == []
    assert terminus2_keystrokes(json.dumps({"commands": [{"keystrokes": 3}, "C-c", {"duration": 1}]})) == []


def test_terminus2_task():
    assert terminus2_task(TERMINUS2_PROMPT + TASK_START + "List the files.\n" + TASK_END + "$ ") == "List the files."
    assert terminus2_task(TERMINUS2_PROMPT + TASK_START + "List the files.") == "List the files."
    assert terminus2_task(TERMINUS2_PROMPT + " List the files.") is None
    assert terminus2_task(TERMINUS2_PROMPT + TASK_START + " \n" + TASK_END + "$ ") is None


def test_is_keys_accepts_runs_of_key_names_only():
    assert all(is_keys(k) for k in ["C-c", "Enter", "C-c\nC-c\nC-d", "C-cC-cC-c", "C-\\", "PageDown", " Escape "])
    assert not any(is_keys(k) for k in ["C-c\necho hi", "ls", "cd Up", ""])
