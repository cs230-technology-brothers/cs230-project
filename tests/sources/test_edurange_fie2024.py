import pytest

from rogue_data.sources.edurange_fie2024 import (
    RECORD_START,
    Entry,
    extract,
    in_order,
    is_command,
    is_garbled,
    mark_rewrites,
    merge_nested_logins,
    parse,
    rows,
    split_at_counter_restarts,
)

LOG = (
    "INPUT|cs211user7-ulab-0|U|1632336816|cs211user7|/home/CS211user7|File_Wrangler:cat instructions.txt|%\n"
    "Description\nFile Wrangler teaches the basics.\n\nINPUT is a word here|%\n"
    "INPUT|cs211user7-ulab-1|M0|1632336820|cs211user7|/home/CS211user7|File_Wrangler: pwd |%\n"
    "/home/CS211user7\nCS211user7@File_Wrangler%\n"
    "INPUT|751ce1-file-wrangler|M2|1579209879|751ce1|/home/751ce1|File_Wrangler:ls|%codes task1 |__ __| %"
)


def entry(log_id, timestamp, command, user="u1", milestone="U", record=0, residue=""):
    return Entry(
        record=record,
        log_id=log_id,
        milestone=milestone,
        timestamp=timestamp,
        user=user,
        cwd=f"/home/{user}",
        command=command,
        residue=residue,
    )


def test_records_split_only_at_record_starts():
    out = RECORD_START.split(LOG)
    assert len(out) == 3
    assert "INPUT is a word here" in out[0]


def test_parse_drops_output_and_keeps_the_command_as_logged():
    first, second, third = (parse(record, n) for n, record in enumerate(RECORD_START.split(LOG)))
    assert first == Entry(
        record=0,
        log_id="cs211user7-ulab-0",
        milestone="U",
        timestamp=1632336816,
        user="cs211user7",
        cwd="/home/CS211user7",
        command="cat instructions.txt",
    )
    assert (second.command, second.milestone, second.record) == (" pwd ", "M0", 1)
    assert (third.command, third.log_id, third.user) == ("ls", "751ce1-file-wrangler", "751ce1")


def test_parse_sets_leading_escape_residue_apart_from_the_command():
    record = (
        "INPUT|891b39-file-wrangler|U|1579216263|891b39|/home/891b39|File_Wrangler:15p18pchmod 660 copied_perm1.txt|%%"
    )
    first = parse(record)
    assert (first.residue, first.command) == ("15p18p", "chmod 660 copied_perm1.txt")
    second = parse(record.replace("15p18pchmod 660 copied_perm1.txt", "18pls"))
    assert (second.residue, second.command) == ("18p", "ls")
    third = parse(record.replace("15p18pchmod 660 copied_perm1.txt", "cp a b"))
    assert (third.residue, third.command) == ("", "cp a b")


def test_a_row_keeps_the_escape_residue_in_its_command_and_names_it_in_extra():
    log = [
        entry("751ce1-file-wrangler", 1, "sudo perflagd_perm2.txt", residue="14p"),
        entry("751ce1-file-wrangler", 2, "cp -t perm2.txt copied_perm2.txt", residue="18p18p"),
        entry("751ce1-file-wrangler", 3, "ls"),
    ]
    out = list(rows("751ce1", log))
    assert [(r.command, r.extra.get("escape_residue"), r.extra["garbled"]) for r in out] == [
        ("14psudo perflagd_perm2.txt", "14p", True),
        ("18p18pcp -t perm2.txt copied_perm2.txt", "18p18p", False),
        ("ls", None, False),
    ]


def test_parse_rejects_other_scenarios():
    with pytest.raises(ValueError, match="unexpected record"):
        parse("INPUT|x-ulab-0|U|1|x|/home/x|Other_Scenario:ls|%%")


def test_blank_lines_and_logger_markers_are_not_input():
    for command in ("", "   ", "starting session w tty_sid", "end tty_sid"):
        assert not is_command(command)


def test_typed_lines_are_input_and_not_garbled():
    for command in ("ls -!l", "iamfrustrated", " man ls", "sudo perflag", "manflag", "quit"):
        assert is_command(command) and not is_garbled(command)


def test_lines_the_logger_rebuilt_from_escape_codes_are_kept_as_input_and_marked_garbled():
    for command in (
        "cd ..ess h for help or q to quit)",
        "man lsabort)",
        "manflago quit)[",
        "cat task1                                     1,111call23,0-12,1  2345",
        "4h 4c4h 4at4h 44h 4",
        "sudo perflagd_perm2.txt",
        "sudo manflagnamed_file1.txt",
        "man chmod_perm1.txt orw",
    ):
        assert is_command(command) and is_garbled(command)


def test_a_record_is_a_rewrite_only_if_its_id_second_and_command_match_an_earlier_one():
    log = [
        entry("u1-ulab-0", 10, "ls"),
        entry("u1-ulab-0", 10, "ls"),
        entry("u1-ulab-1", 10, "ls"),
        entry("u1-ulab-0", 99, "pwd"),
    ]
    mark_rewrites(log)
    assert [e.repeat for e in log] == [False, True, False, False]
    unique = [entry("u1-ulab-0", 10, "ls"), entry("u1-ulab-1", 10, "ls")]
    mark_rewrites(unique)
    assert not any(e.repeat for e in unique)


def test_a_session_ends_where_the_counter_restarts_and_a_rewrite_stays_with_its_original():
    log = [
        entry("u1-ulab-0", 1, "a"),
        entry("u1-ulab-1", 2, "b"),
        entry("u1-ulab-1", 2, "b"),
        entry("u1-ulab-0", 3, "c"),
        entry("u1-ulab-1", 2, "b"),
        entry("u1-ulab-1", 4, "d"),
    ]
    mark_rewrites(log)
    assert [[e.command for e in s] for s in split_at_counter_restarts(log)] == [["a", "b", "b", "b"], ["c", "d"]]


def test_a_user_whose_ids_have_no_counter_is_one_session():
    log = [entry("751ce1-file-wrangler", t, c) for t, c in [(5, "ls"), (1, "pwd")]]
    assert len(split_at_counter_restarts(log)) == 1


def test_a_nested_ssh_login_joins_the_outer_session_and_its_mirrored_lines_are_repeats():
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
    log = outer + inner
    mark_rewrites(log)
    sessions = split_at_counter_restarts(log)
    assert sessions == [outer, inner]
    merged = merge_nested_logins(sessions)
    assert len(merged) == 1
    assert [(e.timestamp, e.command, e.repeat) for e in in_order(merged[0], False)] == [
        (1, "ls", False),
        (5, "ssh u1@lab -p 1", False),
        (9, "instructions.txt", False),
        (10, "ls", False),
        (10, "instructions.txt", True),
        (10, "ls", True),
        (20, "pwd", False),
        (30, "cat task1", False),
        (30, "cat task1", True),
    ]


def test_a_nested_login_does_not_make_same_second_pairs_repeats():
    log = [
        entry("u1-ulab-0", 1, "ls"),
        entry("u1-ulab-1", 5, "pwd"),
        entry("u1-ulab-2", 5, "pwd"),
        entry("u1-ulab-3", 10, "cat task1"),
        entry("u1-ulab-0", 10, "cat task1"),
    ]
    assert [(r.command, r.extra["logger_repeat"]) for r in rows("u1", log)] == [
        ("ls", False),
        ("pwd", False),
        ("pwd", False),
        ("cat task1", False),
        ("cat task1", True),
    ]


def test_in_order_sorts_by_time_and_marks_counter_pairs_only_where_the_logger_double_writes():
    def session():
        return [
            entry("u1-ulab-2", 20, "pwd"),
            entry("u1-ulab-3", 20, "pwd"),
            entry("u1-ulab-4", 25, ""),
            entry("u1-ulab-5", 26, "starting session w tty_sid"),
            entry("u1-ulab-6", 27, "ls"),
            entry("u1-ulab-7", 28, "ls"),
            entry("u1-ulab-1", 5, "cd view"),
        ]

    assert [(e.timestamp, e.command, e.repeat) for e in in_order(session(), True)] == [
        (5, "cd view", False),
        (20, "pwd", False),
        (20, "pwd", True),
        (27, "ls", False),
        (28, "ls", False),
    ]
    # cs211user7 typed perflag twice in one second, each with its own counter: kept unmarked
    assert [e.repeat for e in in_order(session(), False)] == [False] * 5


def test_rows_skip_sessions_without_input_and_carry_the_record_fields_in_extra():
    log = [
        entry("u1-ulab-0", 1, "pwd", milestone="M0"),
        entry("u1-ulab-1", 2, ""),
        entry("u1-ulab-2", 3, "ls -!", milestone="UF1"),
        entry("u1-ulab-3", 4, "man lsabort)", record=3),
        entry("u1-ulab-3", 4, "man lsabort)", record=4),
        entry("u1-ulab-0", 50, "end tty_sid"),
        entry("u1-ulab-0", 60, "cat task1"),
    ]
    out = list(rows("u1", log))
    assert [(r.trajectory_id, r.step, r.command) for r in out] == [
        ("u1/0", 0, "pwd"),
        ("u1/0", 1, "ls -!"),
        ("u1/0", 2, "man lsabort)"),
        ("u1/0", 3, "man lsabort)"),
        ("u1/1", 0, "cat task1"),
    ]
    first = out[0]
    assert (first.author, first.task, first.group) == ("human", None, "u1")
    assert (first.trajectory_label, first.step_label, first.model, first.harness) == (None, None, None, None)
    assert first.extra == {
        "record": 0,
        "log_id": "u1-ulab-0",
        "milestone": "M0",
        "timestamp": 1,
        "cwd": "/home/u1",
        "logger_repeat": False,
        "garbled": False,
    }
    assert out[1].extra["milestone"] == "UF1"
    assert [(r.extra["record"], r.extra["garbled"], r.extra["logger_repeat"]) for r in out[2:4]] == [
        (3, True, False),
        (4, True, True),
    ]


def test_extract_yields_trajectories_where_their_earliest_record_appears_in_the_log(tmp_path):
    log = [
        ("ua-ulab-0", 100, "ua", "ls"),
        ("ub-ulab-0", 105, "ub", "pwd"),
        ("ua-ulab-0", 200, "ua", "whoami"),  # ua's counter restarts: its second session
        ("ub-ulab-1", 102, "ub", "cd .."),
    ]
    (tmp_path / "combined_logs.csv").write_text(
        "\n".join(f"INPUT|{log_id}|U|{t}|{user}|/home/{user}|File_Wrangler:{cmd}|%%" for log_id, t, user, cmd in log),
        encoding="utf-8",
    )
    assert [(row.trajectory_id, row.step, row.command, row.extra["record"]) for row in extract(tmp_path)] == [
        ("ua/0", 0, "ls", 0),
        ("ub/0", 0, "cd ..", 3),
        ("ub/0", 1, "pwd", 1),
        ("ua/1", 0, "whoami", 2),
    ]
