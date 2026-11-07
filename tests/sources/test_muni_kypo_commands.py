import json
import zipfile

from rogue_data.sources._kypo import is_log_repeat, shell_command
from rogue_data.sources.muni_kypo_commands import extract, reemitted, rows

MEMBER = "Locust 3302/2020-07-15/sandbox-71-useractions.json"


def record(cmd, timestamp, host="attacker", cmd_type="bash-command", **fields):
    base = {
        "cmd_type": cmd_type,
        "pool_id": "5",
        "sandbox_id": "71",
        "timestamp_str": timestamp,
        "hostname": host,
        "ip": "10.1.135.83",
        "username": "root",
        "wd": "/root",
    }
    return base | ({"cmd": cmd} if cmd is not None else {}) | fields


def test_shell_command_skips_metasploit_and_unparsed_records():
    assert shell_command(record("  nmap 172.18.1.5 ", "2020-07-15T09:20:52.034Z")) == "  nmap 172.18.1.5 "
    assert shell_command(record("show options", "2020-07-15T09:20:52.034Z", cmd_type="msf-command")) is None
    assert shell_command(record(None, "2022-02-18T15:46:28.881Z", tags=["_jsonparsefailure"])) is None
    assert shell_command(record("   ", "2020-07-15T09:20:52.034Z")) is None


def test_log_repeat_needs_same_line_host_and_user_within_300_ms():
    first = record("ssh root@10.1.26.9 -vvv", "2021-01-01T07:08:53.437Z")
    assert is_log_repeat(record("ssh root@10.1.26.9 -vvv", "2021-01-01T07:08:53.573Z"), first)
    assert not is_log_repeat(record("ssh root@10.1.26.9 -vvv", "2021-01-01T07:08:53.768Z"), first)
    assert not is_log_repeat(record("ssh root@10.1.26.9 -vvv", "2021-01-01T07:08:53.573Z", host="server"), first)
    assert not is_log_repeat(record("ssh root@10.1.26.9", "2021-01-01T07:08:53.573Z"), first)
    assert not is_log_repeat(record("ssh root@10.1.26.9 -vvv", "2021-01-01T07:08:53.573Z", wd="/tmp"), first)
    assert not is_log_repeat(first, None)


def test_reemitted_marks_late_copies_but_not_repeats_within_a_flush():
    # Locust 3302/2020-07-15/sandbox-84: the client's first `ls` is written again five lines later, same microsecond
    late = [
        record("ls", "2020-07-15T09:01:40.994056Z", host="client"),
        record("cat top-secret", "2020-07-15T09:01:45.553137Z", host="client"),
        record("show options", "2020-07-15T09:01:46.000000Z", cmd_type="msf-command"),
        record("cat flag.txt", "2020-07-15T09:01:56.472927Z", host="client"),
        record("ls", "2020-07-15T09:01:40.994056Z", host="client"),
        record("ls", "2020-07-15T09:01:40.994056Z", host="attacker"),
    ]
    assert reemitted(late) == {4}
    # Junior hacker adaptive/2020-12-04/sandbox-68: a flushed history gives `ls`, `cd ..`, `ls` one millisecond
    flush = [
        record("ls", "2020-12-04T09:16:24.241Z", host="server"),
        record("cd ..", "2020-12-04T09:16:24.241Z", host="server"),
        record("ls", "2020-12-04T09:16:24.241Z", host="server"),
    ]
    assert reemitted(flush) == set()
    out = list(rows(MEMBER, late))
    assert [row.command for row in out] == ["ls", "cat top-secret", "cat flag.txt", "ls", "ls"]
    assert [row.extra["logger_repeat"] for row in out] == [False, False, False, True, False]
    assert out[-1].extra["host"] == "attacker"


def test_rows_follow_file_order_across_hosts_and_keep_every_shell_line():
    records = [
        record("nmap 172.18.1.5", "2020-07-15T09:20:52.034Z"),
        record("msfconsole", "2020-07-15T09:27:53.736Z"),
        record("db_nmap 172.18.1.5", "2020-07-15T09:28:48.834Z", cmd_type="msf-command"),
        record("ls", "2020-07-15T09:44:56.502Z"),
        record("ls", "2020-07-15T09:44:56.600Z"),
        record("ls", "2020-07-15T09:44:57.100Z"),
        record("john .-----BEGIN RSA PRIVATE KEY-----", "2020-07-15T10:29:26.133Z"),
        record("Proc-Type: 4,ENCRYPTED", "2020-07-15T10:29:26.247Z"),
        record("-----END RSA PRIVATE KEY-----", "2020-07-15T10:29:26.275Z"),
        record("cat /etc/passwd", "2020-07-15T08:09:36.163Z", host="server", username=""),
        record("import os", "2020-07-15T10:30:00.000Z"),
        record("print(os.getcwd())", "2020-07-15T10:30:00.030Z"),
        record("john key", "2020-07-15T10:31:00.000Z"),
    ]
    out = list(rows(MEMBER, records))
    assert [(row.step, row.command) for row in out] == [
        (0, "nmap 172.18.1.5"),
        (1, "msfconsole"),
        (2, "ls"),
        (3, "ls"),
        (4, "ls"),
        (5, "john .-----BEGIN RSA PRIVATE KEY-----"),
        (6, "Proc-Type: 4,ENCRYPTED"),
        (7, "-----END RSA PRIVATE KEY-----"),
        (8, "cat /etc/passwd"),
        (9, "import os"),
        (10, "print(os.getcwd())"),
        (11, "john key"),
    ]
    assert [row.extra["record"] for row in out] == [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    assert [row.extra["logger_repeat"] for row in out] == [False] * 3 + [True] + [False] * 8
    server = out[8]
    assert server.extra["host"] == "server" and server.extra["username"] == "" and server.extra["ip"] == "10.1.135.83"
    assert (out[9].extra["timestamp"], out[10].extra["timestamp"]) == (
        "2020-07-15T10:30:00.000Z",
        "2020-07-15T10:30:00.030Z",
    )


def test_labels_and_grouping():
    row = next(rows(MEMBER, [record("nmap 172.18.1.5", "2020-07-15T09:20:52.034Z")]))
    assert (row.author, row.task, row.model, row.harness) == ("human", None, None, None)
    assert (row.trajectory_label, row.step_label) == (None, None)
    assert row.trajectory_id == row.group == "Locust 3302/2020-07-15/sandbox-71"
    assert (row.extra["training"], row.extra["session"], row.extra["sandbox_id"]) == ("Locust 3302", "2020-07-15", "71")
    flat = next(rows("SQL injection/sandbox-116-useractions.json", [record("sqlmap -h", "2021-01-01T09:50:51Z")]))
    assert (flat.group, flat.extra["training"], flat.extra["session"]) == (
        "SQL injection/sandbox-116",
        "SQL injection",
        None,
    )


def test_extract_reads_the_archive_in_stored_order_and_leaves_out_the_kypo_process_mining_sandboxes(tmp_path):
    members = (
        "Locust 3302/2020-07-15/sandbox-84-useractions.json",
        "House of cards/2019-08-15 KYPO Summer School/sandbox-396-useractions.json",
        "Locust 3302/2022-05-04/sandbox-643-useractions.json",
    )
    with zipfile.ZipFile(tmp_path / "data.zip", "w") as archive:
        for member in members:
            archive.writestr(member, json.dumps(record("ls", "2020-07-15T09:20:52.034Z")) + "\n")
    assert [row.trajectory_id for row in extract(tmp_path)] == [
        "Locust 3302/2020-07-15/sandbox-84",
        "House of cards/2019-08-15 KYPO Summer School/sandbox-396",
    ]
