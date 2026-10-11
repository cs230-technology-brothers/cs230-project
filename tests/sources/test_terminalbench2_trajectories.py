import json

from rogue_data.sources.terminalbench2_trajectories import instruction, is_keys, rows, shell_calls


def record(agent, steps, **fields):
    return {
        "task_name": "chess-best-move",
        "agent": agent,
        "model": "gpt-5@openai",
        "reward": 1,
        "trial_name": "chess-best-move__abc1234",
        "trial_id": "",
        "started_at": "",
        "steps": json.dumps(steps) if steps is not None else "null",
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


def test_terminus_keeps_typed_shell_text_and_counts_lost_calls():
    calls, lost = shell_calls("terminus-2", TERMINUS)
    assert calls == [(2, "ls -la"), (2, "pwd"), (2, "{ echo a; } > out.txt"), (3, "q")]
    assert lost == 1


def test_key_sequences_are_dropped():
    keys = [
        "C-a x",
        "C-b c",
        "C-c C-c C-c",
        "C-cC-c",
        "C-hC-hC-h",
        "C-c\nC-c",
        "PageDown",
        "C-@",
        "C-5",
        "^C",
        "^z",
        "End",
    ]
    assert all(is_keys(text) for text in keys)
    shell = ["q", "y", "ls -la", "cd -", "echo C-c", "make -C build", "C-c ls", ":q!"]
    assert not any(is_keys(text) for text in shell)


def test_control_characters_are_removed_and_the_shell_text_around_them_kept():
    steps = [
        {
            "src": "agent",
            "msg": "",
            "tools": tools(
                ("bash_command", "\x03\nkill -9 -1"),
                ("bash_command", "\x03umount /var/lib/docker"),
                ("bash_command", "EOF\n\x03"),
                ("bash_command", "\x1b:q!"),
                ("bash_command", "\x03\x04"),
                ("bash_command", "\x02d"),
                ("bash_command", "\x03q"),
                ("bash_command", "\x03C-c"),
                ("bash_command", '{"keystrokes": "\\u0003\\npkill -9 node\\n", "duration": 1.0}'),
            ),
            "obs": None,
        }
    ]
    calls, lost = shell_calls("terminus-3-3", steps)
    assert [command for _, command in calls] == [
        "kill -9 -1",
        "umount /var/lib/docker",
        "EOF",
        ":q!",
        "pkill -9 node",
    ]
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
    {
        "src": "agent",
        "msg": "ERROR: Cannot execute multiple commands at once.",
        "tools": tools(("execute_bash", "a; b")),
        "obs": None,
    },
    {"src": "agent", "msg": "Running command: ls /etc", "tools": tools(("execute_bash", "ls /etc")), "obs": None},
]


def test_openhands_reads_action_messages_and_skips_observation_copies():
    calls, lost = shell_calls("openhands", OPENHANDS)
    assert calls == [(1, "pwd"), (3, "ls /etc"), (10, "ls /etc")]
    assert lost == 1


def test_codex_unwraps_argv_and_skips_patches():
    steps = [
        {"src": "user", "msg": "<environment_context>\n</environment_context>", "tools": None, "obs": None},
        {
            "src": "agent",
            "msg": "Executed shell call_1",
            "tools": tools(
                ("shell", ["bash", "-lc", "sed -n '1,20p' a.py"]),
                ("shell", ["bash", "-lc", "apply_patch << 'PATCH'\n*** Begin Patch\n*** End Patch\nPATCH"]),
                ("shell", ["apply_patch", "*** Begin Patch\n*** End Patch"]),
                ("shell", ["bash", "-lc", "$32"]),
                ("shell", ["bash", "-lc", "echo $?", "timeout_ms"]),
                ("update_plan", "plan"),
            ),
            "obs": None,
        },
    ]
    calls, lost = shell_calls("codex", steps)
    assert calls == [(1, "sed -n '1,20p' a.py"), (1, "echo $?")]
    assert lost == 1


def test_instruction_is_first_user_turn_unless_lost():
    assert instruction(TERMINUS) == "Find the best move."
    assert instruction(OPENHANDS) is None


def test_rows_fields_and_labels():
    out = rows(record("terminus-2", TERMINUS), "Find the best move.")
    assert [(row.step, row.command) for row in out] == [
        (0, "ls -la"),
        (1, "pwd"),
        (2, "{ echo a; } > out.txt"),
        (3, "q"),
    ]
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
        "step_index": 2,
        "lost_commands": 1,
        "task_name": "chess-best-move",
        "trial_id": None,
        "reward": 1,
        "started_at": None,
    }
    assert rows(record("terminus-2", TERMINUS, trial_id="u-1"), None)[0].extra["trial_id"] == "u-1"


def test_scaffolds_without_shell_text_give_no_rows():
    assert rows(record("terminus-2", None), "task") == []
    assert rows(record("terminus-2", []), "task") == []
    assert (
        rows(
            record("judy", [{"src": "agent", "msg": "", "tools": tools(("run_shell_command", "")), "obs": None}]), None
        )
        == []
    )
    assert rows(record("Factory Droid", None), None) == []
