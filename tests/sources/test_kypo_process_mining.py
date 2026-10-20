import json
import zipfile

import pytest

from rogue_data.sources import kypo_process_mining
from rogue_data.sources.kypo_process_mining import extract, level_at, level_starts, level_tasks, rows

DEFINITION = {
    "title": "Locust 3302 - PA197",
    "levels": [
        {"title": "Introduction to Locust 3302", "level_type": "INFO_LEVEL", "order": 0, "content": "Read carefully."},
        {
            "title": "Scan the IP address",
            "level_type": "TRAINING_LEVEL",
            "order": 1,
            "content": "See if the host `172.18.1.5` is present.\n\n**Flag:** the name of a service.\n",
            "answer": "Webmin",
            "solution": "run `nmap -sV 172.18.1.5`",
            "hints": [{"title": "What tool to use?", "content": "nmap", "hint_penalty": 2, "order": 0}],
        },
        {
            "title": " Identify a vulnerability",
            "level_type": "TRAINING_LEVEL",
            "order": 2,
            "content": "Choose the right vulnerability to exploit.",
            "answer": "CVE-2019-15107",
        },
        {"title": "Congratulations", "level_type": "INFO_LEVEL", "order": 3, "content": "**Congratulation.**"},
    ],
}


def event(kind, timestamp, level, order, sandbox=643):
    return {
        "type": f"cz.muni.csirt.kypo.events.trainings.{kind}",
        "timestamp": timestamp,
        "level": level,
        "level_order": order,
        "sandbox_id": sandbox,
        "training_run_id": 275,
        "user_ref_id": 269,
    }


T0 = 1651646400000  # 2022-05-04T06:40:00Z
EVENTS = [
    event("TrainingRunStarted", T0, 78, 0),
    event("LevelStarted", T0 + 300_000, 35, 2),  # 06:45
    event("LevelStarted", T0, 78, 0),
    event("LevelStarted", T0 + 60_000, 34, 1),  # 06:41
    event("HintTaken", T0 + 90_000, 34, 1),
    event("LevelCompleted", T0 + 300_000, 34, 1),
    event("LevelStarted", T0 + 600_000, 39, 3),  # 06:50
    event("LevelStarted", T0 + 30_000, 34, 1, sandbox=644),
]


def bash(time, cmd, host="attacker", username="kali", wd="/home/kali"):
    return {
        "hostname": host,
        "ip": "10.1.135.83",
        "timestamp_str": f"2022-05-04T{time}Z",
        "sandbox_id": "643",
        "cmd": cmd,
        "pool_id": "70",
        "wd": wd,
        "cmd_type": "bash-command",
        "username": username,
    }


def msf(time, cmd):
    record = bash(time, cmd)
    del record["wd"], record["username"]
    return record | {"cmd_type": "msf-command"}


def test_level_tasks_only_for_training_levels_and_verbatim():
    levels = level_tasks(DEFINITION)
    assert levels[0] == ("Introduction to Locust 3302", None)
    assert levels[1] == (
        "Scan the IP address",
        "See if the host `172.18.1.5` is present.\n\n**Flag:** the name of a service.\n",
    )
    assert levels[2][0] == " Identify a vulnerability"
    assert levels[3] == ("Congratulations", None)


def test_level_at_uses_last_start_at_or_before():
    starts = level_starts(EVENTS)
    assert starts[643] == [(T0, 78, 0), (T0 + 60_000, 34, 1), (T0 + 300_000, 35, 2), (T0 + 600_000, 39, 3)]
    assert starts[644] == [(T0 + 30_000, 34, 1)]
    with pytest.raises(ValueError):
        level_at(starts[643], "2022-05-04T06:39:59.999Z")
    assert level_at(starts[643], "2022-05-04T06:40:00.000Z") == (78, 0)
    assert level_at(starts[643], "2022-05-04T06:44:59.999999Z") == (34, 1)
    assert level_at(starts[643], "2022-05-04T06:45:00Z") == (35, 2)
    assert level_at(starts[643], "2022-05-05T12:00:00.348Z") == (39, 3)


def test_rows_split_a_sandbox_by_level_in_typed_order():
    records = [
        bash("06:46:10.000", "ls -a /home/eve", host="web", username="root", wd="/root"),
        bash("06:41:40.556", "ls"),
        msf("06:42:00.000", "search webmin"),
        bash("06:41:48.004", "nmap -sV 172.18.1.5"),
        bash("06:41:48.040", "nmap -sV 172.18.1.5"),
        bash("06:41:48.075", "nmap -sV 172.18.1.5"),
        bash("06:43:00.000", "searchsploit webmin"),
        bash("06:46:00.000", "msfconsole"),
        bash("06:51:00.000", "nano id_rsa"),
    ]
    out = list(rows("data2", records, level_starts(EVENTS)[643], level_tasks(DEFINITION)))
    assert [(row.trajectory_id, row.step, row.command) for row in out] == [
        ("data2/sandbox-643/level-34", 0, "ls"),
        ("data2/sandbox-643/level-34", 1, "nmap -sV 172.18.1.5"),
        ("data2/sandbox-643/level-34", 2, "nmap -sV 172.18.1.5"),
        ("data2/sandbox-643/level-34", 3, "nmap -sV 172.18.1.5"),
        ("data2/sandbox-643/level-34", 4, "searchsploit webmin"),
        ("data2/sandbox-643/level-35", 0, "msfconsole"),
        ("data2/sandbox-643/level-35", 1, "ls -a /home/eve"),
        ("data2/sandbox-643/level-39", 0, "nano id_rsa"),
    ]
    assert [row.extra["session_step"] for row in out] == list(range(8))
    assert [row.extra["logger_repeat"] for row in out] == [False, False, True, True, False, False, False, False]
    assert [row.extra["record"] for row in out] == [1, 3, 4, 5, 6, 7, 0, 8]
    assert [row.task for row in out] == [
        *["See if the host `172.18.1.5` is present.\n\n**Flag:** the name of a service.\n"] * 5,
        *["Choose the right vulnerability to exploit."] * 2,
        None,
    ]
    assert {(row.author, row.group, row.trajectory_label, row.step_label, row.model) for row in out} == {
        ("human", "data2/sandbox-643", None, None, None)
    }
    assert out[6].extra == {
        "record": 0,
        "timestamp": "2022-05-04T06:46:10.000Z",
        "host": "web",
        "ip": "10.1.135.83",
        "pool_id": "70",
        "username": "root",
        "wd": "/root",
        "level": 35,
        "level_order": 2,
        "level_title": " Identify a vulnerability",
        "session_step": 6,
        "logger_repeat": False,
    }


def test_rows_keep_pasted_key_lines_and_text_in_time_order_across_hosts():
    body = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/"
    records = [
        bash("06:41:40.000", "ls"),
        msf("06:41:40.100", "search webmin"),
        bash("06:42:00.000", "python3 ssh2john.py -----BEGIN RSA PRIVATE KEY-----"),
        bash("06:42:00.120", "Proc-Type: 4,ENCRYPTED"),
        bash("06:42:00.240", "DEK-Info: AES-128-CBC,48A9"),
        bash("06:42:00.360", body),
        bash("06:42:00.480", body[::-1]),
        bash("06:42:00.600", "-----END RSA PRIVATE KEY----- > hash"),
        bash("06:43:00.000", "exit", host="web", username="root", wd="/root"),
        bash("06:43:00.038", "ssh root@172.18.1.5"),
        bash("06:44:00.000", "-----END RSA PRIVATE KEY-----\\n"),
        bash("06:44:10.000", body),
        bash("06:44:30.000", "<html>"),
        bash("06:44:30.050", "<body>pasted page</body>"),
        bash("06:44:30.400", "ls"),
    ]
    out = list(rows("data2", records, level_starts(EVENTS)[643], level_tasks(DEFINITION)))
    assert [(row.step, row.extra["host"], row.command) for row in out] == [
        (0, "attacker", "ls"),
        (1, "attacker", "python3 ssh2john.py -----BEGIN RSA PRIVATE KEY-----"),
        (2, "attacker", "Proc-Type: 4,ENCRYPTED"),
        (3, "attacker", "DEK-Info: AES-128-CBC,48A9"),
        (4, "attacker", body),
        (5, "attacker", body[::-1]),
        (6, "attacker", "-----END RSA PRIVATE KEY----- > hash"),
        (7, "web", "exit"),
        (8, "attacker", "ssh root@172.18.1.5"),
        (9, "attacker", "-----END RSA PRIVATE KEY-----\\n"),
        (10, "attacker", body),
        (11, "attacker", "<html>"),
        (12, "attacker", "<body>pasted page</body>"),
        (13, "attacker", "ls"),
    ]
    assert [row.extra["session_step"] for row in out] == list(range(14))
    assert not any(row.extra["logger_repeat"] for row in out)
    assert [row.extra["timestamp"] for row in out] == sorted(row.extra["timestamp"] for row in out)


def test_extract_reads_the_archive_in_stored_order(tmp_path, monkeypatch):
    def jsonl(records):
        return "".join(json.dumps(record) + "\n" for record in records)

    in_644 = bash("06:41:00.000", "pwd") | {"sandbox_id": "644"}
    monkeypatch.setattr(kypo_process_mining, "ARCHIVES", ("data2.zip",))
    with zipfile.ZipFile(tmp_path / "data2.zip", "w") as archive:
        archive.writestr("data2/training_definition.json", json.dumps(DEFINITION))
        archive.writestr("data2/command_histories/sandbox-644-useractions.json", jsonl([in_644]))
        archive.writestr("data2/command_histories/sandbox-643-useractions.json", jsonl([bash("06:41:40.556", "ls")]))
        archive.writestr("data2/training_events/training_run-id275-events.json", jsonl(EVENTS))
    assert [(row.trajectory_id, row.command) for row in extract(tmp_path)] == [
        ("data2/sandbox-644/level-34", "pwd"),
        ("data2/sandbox-643/level-34", "ls"),
    ]
