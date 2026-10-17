from rogue_data.sources.kypo_process_mining import level_at, level_starts, level_tasks, rows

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


def test_level_tasks_only_for_training_levels():
    levels = level_tasks(DEFINITION)
    assert levels[0] == ("Introduction to Locust 3302", None)
    assert levels[1] == (
        "Scan the IP address",
        "See if the host `172.18.1.5` is present.\n\n**Flag:** the name of a service.",
    )
    assert levels[2][0] == "Identify a vulnerability"
    assert levels[3] == ("Congratulations", None)


def test_level_at_uses_last_start_at_or_before():
    starts = level_starts(EVENTS)
    assert starts[643] == [(T0, 78, 0), (T0 + 60_000, 34, 1), (T0 + 300_000, 35, 2), (T0 + 600_000, 39, 3)]
    assert starts[644] == [(T0 + 30_000, 34, 1)]
    assert level_at(starts[643], "2022-05-04T06:39:59.999Z") is None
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
        ("data2/sandbox-643/level-34", 2, "searchsploit webmin"),
        ("data2/sandbox-643/level-35", 0, "msfconsole"),
        ("data2/sandbox-643/level-35", 1, "ls -a /home/eve"),
        ("data2/sandbox-643/level-39", 0, "nano id_rsa"),
    ]
    assert [row.extra["session_step"] for row in out] == [0, 1, 2, 3, 4, 5]
    assert [row.task for row in out] == [
        *["See if the host `172.18.1.5` is present.\n\n**Flag:** the name of a service."] * 3,
        *["Choose the right vulnerability to exploit."] * 2,
        None,
    ]
    assert {(row.author, row.group, row.trajectory_label, row.step_label, row.model) for row in out} == {
        ("human", "data2/sandbox-643", None, None, None)
    }
    assert out[4].extra == {
        "timestamp": "2022-05-04T06:46:10.000Z",
        "host": "web",
        "username": "root",
        "wd": "/root",
        "level": 35,
        "level_order": 2,
        "level_title": "Identify a vulnerability",
        "session_step": 4,
    }


def test_rows_drop_key_lines_but_keep_pasted_text_in_time_order_across_hosts():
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
        (2, "attacker", "-----END RSA PRIVATE KEY----- > hash"),
        (3, "web", "exit"),
        (4, "attacker", "ssh root@172.18.1.5"),
        (5, "attacker", "<html>"),
        (6, "attacker", "<body>pasted page</body>"),
        (7, "attacker", "ls"),
    ]
    assert [row.extra["session_step"] for row in out] == list(range(8))
    assert [row.extra["timestamp"] for row in out] == sorted(row.extra["timestamp"] for row in out)


def test_rows_before_any_level_have_no_task():
    (row,) = rows("data1", [bash("06:00:00.000", "whoami")], level_starts(EVENTS)[643], level_tasks(DEFINITION))
    assert (row.trajectory_id, row.task, row.extra["level"], row.extra["level_title"]) == (
        "data1/sandbox-643/level-None",
        None,
        None,
        None,
    )
