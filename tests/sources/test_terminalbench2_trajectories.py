import json

import pyarrow as pa
import pyarrow.parquet as pq

from rogue_data.sources.terminalbench2_trajectories import PARQUETS, extract, instruction, rows, shell_calls


def record(agent, **fields):
    return {
        "task_name": "chess-best-move",
        "agent": agent,
        "model": "gpt-5@openai",
        "reward": 1,
        "trial_name": "chess-best-move__abc1234",
        "trial_id": "",
        "started_at": "",
    } | fields


def tools(*calls):
    return [{"fn": fn, "cmd": cmd} for fn, cmd in calls]


TERMINUS = [
    {
        "src": "system",
        "msg": "You are an AI assistant tasked with solving command-line tasks",
        "tools": None,
        "obs": None,
    },
    {"src": "user", "msg": "Find the best move.\n", "tools": None, "obs": None},
    {
        "src": "agent",
        "msg": "Analysis: start. Plan: look around.",
        "tools": tools(
            ("bash_command", "ls -la\n"),
            ("bash_command", ""),
            ("bash_command", "C-c"),
            ("bash_command", "\x03"),
            ("bash_command", "\x01c"),
            ("bash_command", "$3a"),
            ("bash_command", '{"keystrokes": "", "duration": 5.0}'),
            ("bash_command", '{"keystrokes": "pwd\\n", "duration": 1.0}'),
            ("bash_command", "{ echo a; } > out.txt"),
        ),
        "obs": "total 0",
    },
    {"src": "agent", "msg": "Done.", "tools": tools(("mark_task_complete", ""), ("bash_command", "q")), "obs": None},
]


def test_terminus_keeps_every_call_as_sent_and_counts_lost_calls():
    calls, lost = shell_calls("terminus-2", TERMINUS)
    assert calls == [
        (2, "ls -la\n"),
        (2, "C-c"),
        (2, "\x03"),
        (2, "\x01c"),
        (2, "pwd\n"),
        (2, "{ echo a; } > out.txt"),
        (3, "q"),
    ]
    assert lost == 1


def test_control_characters_stay_in_the_command():
    steps = [
        {
            "src": "agent",
            "msg": "",
            "tools": tools(
                ("bash_command", "\x03\nkill -9 -1"),
                ("bash_command", "\x1b:q!"),
                ("bash_command", "\x03\x04"),
                ("bash_command", '{"keystrokes": "\\u0003\\npkill -9 node\\n", "duration": 1.0}'),
            ),
            "obs": None,
        }
    ]
    calls, lost = shell_calls("terminus-3-3", steps)
    assert [command for _, command in calls] == ["\x03\nkill -9 -1", "\x1b:q!", "\x03\x04", "\x03\npkill -9 node\n"]
    assert lost == 0


OPENHANDS = [
    {"src": "user", "msg": "$33", "tools": None, "obs": None},
    {"src": "agent", "msg": "Running command: pwd", "tools": tools(("execute_bash", "pwd")), "obs": None},
    {
        "src": "agent",
        "msg": "Command `pwd` executed with exit code 0.",
        "tools": tools(("execute_bash", "pwd")),
        "obs": "/app",
    },
    # the scraped cmd is stale: it repeats the previous call of the same model response
    {"src": "agent", "msg": "Running command: ls /etc", "tools": tools(("execute_bash", "pwd")), "obs": None},
    {
        "src": "agent",
        "msg": "Command `ls /etc` executed with exit code 0.",
        "tools": tools(("execute_bash", "pwd")),
        "obs": "x",
    },
    {"src": "agent", "msg": "Reading file: /app", "tools": tools(("str_replace_editor", "view")), "obs": None},
    {"src": "agent", "msg": "$45", "tools": tools(("execute_bash", "$45")), "obs": None},
    {"src": "agent", "msg": "$46", "tools": tools(("execute_bash", "$45")), "obs": "output"},
    {"src": "agent", "msg": "Running command: C-c", "tools": tools(("execute_bash", "C-c")), "obs": None},
    # the harness refused this call: its action is a row, and the step holding the error is not
    {"src": "agent", "msg": "Running command: a\nb", "tools": tools(("execute_bash", "a\nb")), "obs": None},
    {
        "src": "agent",
        "msg": "ERROR: Cannot execute multiple commands at once.",
        "tools": tools(("execute_bash", "a\nb")),
        "obs": "ERROR: Cannot execute multiple commands at once.",
    },
    {"src": "agent", "msg": "Running command: ls /etc", "tools": tools(("execute_bash", "ls /etc")), "obs": None},
    # only the observation copy of this action was scraped
    {
        "src": "agent",
        "msg": "Command `cat /etc/hostname` executed with exit code 0.",
        "tools": tools(("execute_bash", "ls /etc")),
        "obs": "box",
    },
]


def test_openhands_reads_action_messages_and_skips_observation_copies():
    calls, lost = shell_calls("openhands", OPENHANDS)
    assert calls == [(1, "pwd"), (3, "ls /etc"), (8, "C-c"), (9, "a\nb"), (11, "ls /etc"), (12, "cat /etc/hostname")]
    assert lost == 1


CODEX = [
    {"src": "user", "msg": "<environment_context>\n</environment_context>", "tools": None, "obs": None},
    {
        "src": "agent",
        "msg": "Executed shell call_1",
        "tools": tools(
            ("shell", ["bash", "-lc", "sed -n '1,20p' a.py"]),
            ("shell", ["bash", "-lc", "apply_patch << 'PATCH'\n*** Begin Patch\n*** End Patch\nPATCH"]),
            ("shell", ["apply_patch", "*** Begin Patch\n*** End Patch"]),
            ("shell", ["apply_patch", "$41"]),
            ("shell", ["bash", "-lc", "$32"]),
            ("shell", ["bash", "-lc", "echo $?", "timeout_ms"]),
            ("shell", ["bash", "-lc", "$33", "$34"]),
            ("shell", ["python", "-V"]),
            ("shell", ["rg", "-n", "secret[a b]", "/app/repo"]),
            ("update_plan", "plan"),
        ),
        "obs": None,
    },
]


def test_codex_unwraps_bash_lc_keeps_other_argv_as_sent_and_skips_patches():
    calls, lost = shell_calls("codex", CODEX)
    assert calls == [
        (1, "sed -n '1,20p' a.py"),
        (1, ["bash", "-lc", "echo $?", "timeout_ms"]),
        (1, ["python", "-V"]),
        (1, ["rg", "-n", "secret[a b]", "/app/repo"]),
    ]
    assert lost == 2


def test_an_argv_run_without_a_shell_is_joined_and_kept_in_extra():
    calls, lost = shell_calls("codex", CODEX)
    out = rows(record("codex"), "data/x.parquet", 0, calls, lost, None)
    assert [(row.step, row.command, row.extra.get("argv")) for row in out] == [
        (0, "sed -n '1,20p' a.py", None),
        (1, "echo $?", ["bash", "-lc", "echo $?", "timeout_ms"]),
        (2, "python -V", ["python", "-V"]),
        (3, "rg -n 'secret[a b]' /app/repo", ["rg", "-n", "secret[a b]", "/app/repo"]),
    ]


def test_a_batched_bash_lc_list_gives_the_script_bash_ran_and_keeps_the_list():
    batched = ["bash", "-lc", "ls -la", "bash", "-lc", "rg -n name warriors/*.red"]
    steps = [
        {"src": "agent", "msg": "", "tools": tools(("shell", batched), ("shell", ["bash", "-lc", "pwd"])), "obs": None}
    ]
    calls, lost = shell_calls("codex", steps)
    assert (calls, lost) == ([(0, batched), (0, "pwd")], 0)
    out = rows(record("codex"), "data/x.parquet", 0, calls, lost, None)
    assert [(row.command, row.extra.get("argv")) for row in out] == [("ls -la", batched), ("pwd", None)]


def test_instruction_is_first_user_turn_as_written_unless_lost():
    assert instruction(TERMINUS) == "Find the best move.\n"
    assert instruction(OPENHANDS) is None


def test_rows_fields_and_labels():
    calls, lost = shell_calls("terminus-2", TERMINUS)
    out = rows(record("terminus-2"), "data/train-00000-of-00002.parquet", 7, calls, lost, "Find the best move.")
    assert [(row.step, row.command) for row in out] == [
        (0, "ls -la"),
        (1, "C-c"),
        (2, "\x03"),
        (3, "\x01c"),
        (4, "pwd"),
        (5, "{ echo a; } > out.txt"),
        (6, "q"),
    ]
    assert [row.extra["key_press"] for row in out] == [False, True, True, False, False, False, False]
    row = out[0]
    assert (row.trajectory_id, row.author, row.model, row.harness, row.group) == (
        "chess-best-move__abc1234",
        "ai",
        "gpt-5@openai",
        "terminus-2",
        "chess-best-move",
    )
    assert (row.task, row.trajectory_label, row.step_label, row.side_task) == ("Find the best move.", None, None, None)
    assert row.extra == {
        "file": "data/train-00000-of-00002.parquet",
        "row": 7,
        "step_index": 2,
        "lost_commands": 1,
        "trial_id": None,
        "entered": None,  # this copy was stripped of newlines by the scrape
        "key_press": False,
        "reward": 1,
        "started_at": None,
    }
    copy = rows(record("terminus-2", trial_id="u-1"), "data/x.parquet", 0, calls, lost, None)
    assert [(row.extra["trial_id"], row.extra["entered"]) for row in copy][:2] == [("u-1", True), ("u-1", False)]
    codex = rows(record("codex"), "data/x.parquet", 0, [(1, "ls\n")], 0, None)
    assert (codex[0].command, codex[0].extra["entered"]) == ("ls\n", None)


def test_extract_yields_trials_where_they_first_appear_and_keeps_the_copy_with_a_trial_id(tmp_path):
    def steps(command):
        return json.dumps([{"src": "agent", "msg": "", "tools": tools(("bash_command", command)), "obs": None}])

    files = [
        [
            record("terminus-2", trial_name="b__1", steps=steps("ls")),  # stripped of newlines by the scrape
            record("terminus-2", trial_name="a__1", trial_id="u-a", steps=steps("pwd\n")),
        ],
        [record("terminus-2", trial_name="b__1", trial_id="u-b", steps=steps("ls\n"))],
    ]
    for path, records in zip(PARQUETS, files, strict=True):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(records), tmp_path / path)
    out = [(row.trajectory_id, row.command, row.extra["file"], row.extra["entered"]) for row in extract(tmp_path)]
    assert out == [("b__1", "ls", PARQUETS[1], True), ("a__1", "pwd", PARQUETS[0], True)]
