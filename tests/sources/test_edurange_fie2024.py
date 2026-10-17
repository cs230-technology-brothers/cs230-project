import pytest

from rogue_data.sources.edurange_fie2024 import is_typed, parse, records, rows, sessions, typed, unique

LOG = (
    "INPUT|cs211user7-ulab-0|U|1632336816|cs211user7|/home/CS211user7|File_Wrangler:cat instructions.txt|%\n"
    "Description\nFile Wrangler teaches the basics.\n\nINPUT is a word here|%\n"
    "INPUT|cs211user7-ulab-1|M0|1632336820|cs211user7|/home/CS211user7|File_Wrangler: pwd |%\n"
    "/home/CS211user7\nCS211user7@File_Wrangler%\n"
    "INPUT|751ce1-file-wrangler|M2|1579209879|751ce1|/home/751ce1|File_Wrangler:ls|%codes task1 |__ __| %"
)


def entry(log_id, timestamp, command, user="u1", milestone="U"):
    return {
        "log_id": log_id,
        "milestone": milestone,
        "timestamp": timestamp,
        "user": user,
        "cwd": f"/home/{user}",
        "command": command,
    }


def test_records_split_only_at_record_starts():
    out = records(LOG)
    assert len(out) == 3
    assert "INPUT is a word here" in out[0]


def test_parse_drops_output_and_strips_command():
    first, second, third = (parse(record) for record in records(LOG))
    assert first == entry("cs211user7-ulab-0", 1632336816, "cat instructions.txt", "cs211user7") | {
        "cwd": "/home/CS211user7"
    }
    assert (second["command"], second["milestone"]) == ("pwd", "M0")
    assert (third["command"], third["log_id"], third["user"]) == ("ls", "751ce1-file-wrangler", "751ce1")


def test_parse_strips_leading_escape_residue():
    record = (
        "INPUT|891b39-file-wrangler|U|1579216263|891b39|/home/891b39|File_Wrangler:15p18pchmod 660 copied_perm1.txt|%%"
    )
    assert parse(record)["command"] == "chmod 660 copied_perm1.txt"
    assert parse(record.replace("15p18pchmod 660 copied_perm1.txt", "18pls"))["command"] == "ls"


def test_parse_rejects_other_scenarios():
    with pytest.raises(ValueError, match="unexpected record"):
        parse("INPUT|x-ulab-0|U|1|x|/home/x|Other_Scenario:ls|%%")


def test_is_typed_rejects_empty_markers_and_garbled_lines():
    for command in ("ls -!l", "iamfrustrated", "chmod 764 copied_perm2.txt", "sudo perflag", "manflag", "quit"):
        assert is_typed(command)
    assert not is_typed("")
    assert not is_typed("starting session w tty_sid") and not is_typed("end tty_sid")
    for garbled in (
        "4h 4c4h 4at4h 44h 4",
        "cd ..ess h for help or q to quit)",
        "man lsabort)",
        "manflago quit)[",
        "sudo perflagd_perm2.txt",
        "sudo manflagnamed_file1.txt",
        "man chmod_perm1.txt orw",
    ):
        assert not is_typed(garbled)


def test_unique_drops_records_written_again_but_keeps_reused_ids():
    log = [
        entry("u1-ulab-0", 10, "ls"),
        entry("u1-ulab-0", 10, "ls"),
        entry("u1-ulab-1", 10, "ls"),
        entry("u1-ulab-0", 99, "pwd"),
    ]
    assert [(e["log_id"], e["timestamp"]) for e in unique(log)] == [
        ("u1-ulab-0", 10),
        ("u1-ulab-1", 10),
        ("u1-ulab-0", 99),
    ]


def test_sessions_split_where_the_counter_restarts():
    log = [
        entry("u1-ulab-0", 1, "a"),
        entry("u1-ulab-1", 2, "b"),
        entry("u1-ulab-0", 3, "c"),
        entry("u1-ulab-2", 4, "d"),
    ]
    assert [[e["command"] for e in s] for s in sessions(log)] == [["a", "b"], ["c", "d"]]
    hashed = [entry("751ce1-file-wrangler", t, c) for t, c in [(5, "ls"), (1, "pwd")]]
    assert len(sessions(hashed)) == 1


def test_sessions_drop_the_mirror_logged_by_a_nested_ssh_login():
    outer = [
        entry("u1-ulab-0", 1, "ls"),
        entry("u1-ulab-1", 5, "ssh u1@lab -p 1"),
        entry("u1-ulab-2", 9, "instructions.txt"),
        entry("u1-ulab-3", 10, "ls"),
        entry("u1-ulab-4", 30, "cat task1"),
    ]
    inner = [
        entry("u1-ulab-0", 10, "instructions.txt"),
        entry("u1-ulab-1", 10, "ls"),
        entry("u1-ulab-2", 20, "pwd"),
        entry("u1-ulab-3", 30, "cat task1"),
    ]
    out = sessions(outer + inner)
    assert len(out) == 1
    assert [(e["timestamp"], e["command"]) for e in typed(out[0])] == [
        (1, "ls"),
        (5, "ssh u1@lab -p 1"),
        (9, "instructions.txt"),
        (10, "ls"),
        (20, "pwd"),
        (30, "cat task1"),
    ]


def test_typed_collapses_same_second_repeats_and_sorts_by_time():
    session = [
        entry("u1-file-wrangler", 20, "pwd"),
        entry("u1-file-wrangler", 20, "pwd"),
        entry("u1-file-wrangler", 25, ""),
        entry("u1-file-wrangler", 26, "starting session w tty_sid"),
        entry("u1-file-wrangler", 27, "ls"),
        entry("u1-file-wrangler", 28, "ls"),
        entry("u1-file-wrangler", 5, "cd view"),
    ]
    assert [(e["timestamp"], e["command"]) for e in typed(session)] == [
        (5, "cd view"),
        (20, "pwd"),
        (27, "ls"),
        (28, "ls"),
    ]


def test_rows_fields_and_labels():
    log = [
        entry("u1-ulab-0", 1, "pwd", milestone="M0"),
        entry("u1-ulab-1", 2, ""),
        entry("u1-ulab-2", 3, "ls -!", milestone="UF1"),
        entry("u1-ulab-0", 50, "end tty_sid"),
        entry("u1-ulab-0", 60, "cat task1"),
    ]
    out = list(rows("u1", log))
    assert [(r.trajectory_id, r.step, r.command) for r in out] == [
        ("u1/0", 0, "pwd"),
        ("u1/0", 1, "ls -!"),
        ("u1/1", 0, "cat task1"),
    ]
    first = out[0]
    assert (first.author, first.task, first.group) == ("human", None, "u1")
    assert (first.trajectory_label, first.step_label, first.model, first.harness) == (None, None, None, None)
    assert first.extra == {"log_id": "u1-ulab-0", "milestone": "M0", "timestamp": 1, "cwd": "/home/u1"}
    assert out[1].extra["milestone"] == "UF1"
