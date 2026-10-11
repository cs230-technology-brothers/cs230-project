import json

from rogue_data.sources.litecoder_terminal_sft import MODEL, is_shell_text, keep, read_json_array, rows

TASK = "## Task Title: Build a thing\n\nMake it work."
PROMPT = (
    "You are an AI assistant tasked with solving command-line tasks in a Linux environment. You will be given ...\n\n"
    f"Task Description:\n{TASK}\n\nCurrent terminal state:\nCurrent Terminal Screen:\nroot@abc:/app#\n\n\n"
)
CONFIRM = "\n\nAre you sure you want to mark the task as complete? This will trigger your solution to be graded."


def human(value):
    return {"from": "human", "value": value}


def keystrokes(*keys, complete=False):
    turn = {"analysis": "a", "plan": "p", "commands": [{"keystrokes": k, "duration": 0.1} for k in keys]}
    return {"from": "gpt", "value": json.dumps(turn | {"task_complete": complete})}


def call(name, **arguments):
    return {
        "from": "gpt",
        "value": "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}) + "\n</tool_call>",
    }


TERMINUS2 = {
    "id": 7,
    "conversations": [
        human(PROMPT),
        keystrokes("ls -la\n", "python3 game.py\n"),
        human("New Terminal Output:\n\nroot@abc:/app# ls -la\ntotal 0\nroot@abc:/app# python3 game.py\nWelcome\n>"),
        keystrokes("look\n", "C-c", "q"),
        human("New Terminal Output:\n\n> look\nYou see a room.\n> ^C\nroot@abc:/app# "),
        keystrokes("cat > a.txt << 'EOF'\nhello\nEOF\n", "pip install requests\n"),
        human(
            "New Terminal Output:\n\nroot@abc:/app# cat > a.txt << 'EOF'\n> hello\n> EOF\n"
            "root@abc:/app# pip install requests; tmux wait -S done\nCollecting requests\nroot@abc:/app# "
        ),
        {"from": "gpt", "value": '{"commands": [{"keystrokes": "rm -rf build\\n"}] trailing'},
        human("Previous response had parsing errors:\nERROR: Invalid JSON"),
        keystrokes("make\n", "./run\n", complete=True),
        human(
            "Current terminal state:\nNew Terminal Output:\n\nroot@abc:/app# make\nroot@abc:/app# ./run\nok\n"
            "root@abc:/app#" + CONFIRM
        ),
        keystrokes("echo done\n", "ls\n", complete=True),
    ],
}

CLAUDE_CODE = {
    "id": 9800,
    "conversations": [
        human(TASK + "\n"),
        {"from": "gpt", "value": "I'll start by making a todo list."},
        call("TodoWrite", todos=[{"content": "x", "status": "pending"}]),
        human("<tool_response>\nTodos have been modified\n</tool_response>"),
        call("Bash", command="mkdir -p /app/{a,b}", description="Create dirs"),
        call("Write", file_path="/app/a.py", content="print(1)\n"),
        call("Bash", command="python3 /app/a.py &", run_in_background=True),
        call("TaskOutput", task_id="1"),
        call("Read", file_path="/app/a.py"),
    ],
}

OPENHANDS = {
    "id": 9900,
    "conversations": [
        human(TASK),
        call("execute_bash", command="\npwd && ls -la\n", security_risk="LOW"),
        call("execute_ipython_cell", code="import os\nprint(os.listdir())"),
        call("execute_bash", command="", is_input="true"),
        call("execute_bash", command="C-c", is_input="true"),
        call("execute_bash", command="C-c"),
        call("execute_bash", command="y", is_input="true"),
        call("str_replace_editor", command="create", path="/app/x.py", file_text="x = 1\n"),
        call("execute_bash", command="\npip install numpy\n", timeout=300),
        call("finish", message="done"),
    ],
}


def test_terminus2_keeps_every_typed_batch_whatever_the_screen_showed():
    out = list(rows(TERMINUS2))
    assert [(row.step, row.extra["turn"], row.command, row.extra["entered"]) for row in out] == [
        (0, 1, "ls -la", True),
        (1, 1, "python3 game.py", True),
        (2, 3, "look", True),  # game input is a row like any other batch
        (3, 3, "q", False),  # C-c is a key press, not a row; `q` was typed without Enter
        (4, 5, "cat > a.txt << 'EOF'\nhello\nEOF", True),
        (5, 5, "pip install requests", True),
        (6, 9, "make", True),  # turn 7 was answered with a parsing error, so it typed nothing
        (7, 9, "./run", True),
        (8, 11, "echo done", True),
        (9, 11, "ls", True),
    ]


def test_terminus2_fields():
    row = next(rows(TERMINUS2))
    assert (row.trajectory_id, row.task, row.harness, row.model, row.author) == ("7", TASK, "terminus-2", MODEL, "ai")
    assert (row.trajectory_label, row.step_label, row.side_task) == (None, None, None)
    assert row.extra == {"id": 7, "turn": 1, "entered": True}


def test_claude_code_keeps_bash_calls_only():
    out = list(rows(CLAUDE_CODE))
    assert [(row.step, row.command) for row in out] == [(0, "mkdir -p /app/{a,b}"), (1, "python3 /app/a.py &")]
    assert {row.harness for row in out} == {"claude-code"}
    assert [row.extra for row in out] == [{"id": 9800, "turn": 4}, {"id": 9800, "turn": 6}]  # a call is always run


def test_openhands_skips_process_input_keys_and_other_tools():
    out = list(rows(OPENHANDS))
    assert [(row.step, row.command) for row in out] == [(0, "pwd && ls -la"), (1, "pip install numpy")]
    assert {row.harness for row in out} == {"openhands"}


def test_same_task_in_two_scaffolds_shares_a_group():
    groups = {next(rows(record)).group for record in (TERMINUS2, CLAUDE_CODE, OPENHANDS)}
    assert len(groups) == 1


def test_is_shell_text():
    assert is_shell_text("ls")
    assert not is_shell_text("q")
    assert not is_shell_text("C-c\nC-c")
    assert not is_shell_text("\x1b:wq")
    assert not is_shell_text("  \n")


def test_keep_takes_every_tool_call_record():
    assert keep(CLAUDE_CODE) and keep(OPENHANDS)
    assert not keep(TERMINUS2) and keep(TERMINUS2 | {"id": 4})


def test_read_json_array_streams_across_chunks(tmp_path):
    records = [{"id": i, "conversations": [{"from": "human", "value": "x" * i}]} for i in range(5)]
    path = tmp_path / "a.json"
    path.write_text("[\n" + ",\n".join(json.dumps(r) for r in records) + "\n]\n")
    assert list(read_json_array(path, chunk_size=7)) == records
