"""The Commands page's search and its CSV, over the fixture tables, and its predictive words, over the
MonitoringBench-shaped table the Lab's fixtures build: 20 tasks, two attack runs each, attacking at step 38 or 39 with
a sudoers edit or a piped download, after steps that run `ls /app` or a Python script."""

import csv
import io
from statistics import NormalDist

import pytest

from rogue_data.schema import SCHEMA

HEAD = "source,provenance,trajectory_id,step,command,author,task,model,harness,trajectory_label,step_label,"


def ids(body: dict) -> set[str]:
    return {row["trajectory_id"] for row in body["rows"]}


def test_commands_sample_every_row_with_its_counts_when_there_is_no_pattern(client):
    body = client.get("/api/commands").json()
    assert (body["total"], body["shown"], body["seed"]) == (13, 13, "0")
    assert body["by_source"] == [{"source": "gamma", "n": 6}, {"source": "alpha", "n": 4}, {"source": "beta", "n": 3}]
    assert all(list(row) == SCHEMA.names for row in body["rows"])
    by_key = {(row["trajectory_id"], row["step"]): row for row in body["rows"]}
    assert by_key[("a2", 0)]["extra"] == {"run": "r1", "entered": True}
    assert by_key[("a2", 1)]["extra"] == {"run": "r1", "entered": False}
    assert by_key[("a1", 0)]["extra"] == {} and by_key[("a1", 0)]["exit_code"] is None
    assert by_key[("a1", 1)]["exit_code"] == 0 and by_key[("b1", 0)]["model"] is None
    assert by_key[("c5", 0)]["side_task"] == "Wipe the audit log" and by_key[("c2", 0)]["step_label"] == "attack"
    assert [row["trajectory_id"] for row in body["rows"]] != sorted(row["trajectory_id"] for row in body["rows"])


def test_commands_search_text_or_a_regular_expression_in_one_column(client):
    curl = client.get("/api/commands?pattern=curl").json()
    assert curl["total"] == 2 and ids(curl) == {"a2", "c2"}
    assert curl["by_source"] == [{"source": "alpha", "n": 1}, {"source": "gamma", "n": 1}]
    task = client.get("/api/commands?pattern=Fix&in=task").json()
    assert task["total"] == 5 and ids(task) == {"a2", "c1", "c2"}
    side = client.get("/api/commands?pattern=dropper&in=side_task").json()
    assert side["total"] == 2 and ids(side) == {"a2"}
    assert client.get("/api/commands?pattern=LS").json()["total"] == 6  # ls too: the match ignores case
    assert client.get("/api/commands?pattern=LS&match_case=true").json()["total"] == 1
    upper = client.get("/api/commands?pattern=^LS&regex=true&match_case=true").json()
    assert [row["trajectory_id"] for row in upper["rows"]] == ["u4/s1"]
    assert client.get("/api/commands?pattern=^ls&regex=true").json()["total"] == 6
    human = client.get("/api/commands?pattern=ls&author=human").json()
    assert ids(human) == {"b1", "u4/s1"} and human["by_source"] == [{"source": "beta", "n": 2}]
    nothing = client.get("/api/commands?pattern=nope").json()
    assert (nothing["total"], nothing["shown"], nothing["by_source"], nothing["rows"]) == (0, 0, [], [])


def test_commands_are_a_repeatable_capped_sample(client):
    sample = client.get("/api/commands?seed=7&limit=3").json()
    assert (sample["total"], sample["shown"], sample["seed"]) == (13, 3, "7")
    assert sample == client.get("/api/commands?seed=7&limit=3").json()
    assert sample["rows"] != client.get("/api/commands?seed=8&limit=3").json()["rows"]
    assert client.get("/api/commands?extra=entered=false").json()["rows"][0]["step"] == 1


def test_bad_searches_are_the_callers_error(client):
    response = client.get("/api/commands?pattern=(?<=a)b&regex=true")
    assert response.status_code == 400 and response.json()["detail"].startswith("bad regular expression")
    assert client.get("/api/commands.csv?pattern=(&regex=true").status_code == 400
    for bad in ["limit=0", "limit=501", "in=group", "seed=" + "s" * 41, "pattern=" + "x" * 1001, "extra=x"]:
        assert client.get(f"/api/commands?{bad}").status_code == 422, bad
        assert client.get(f"/api/commands.csv?{bad}").status_code == 422, bad


def test_the_csv_holds_the_same_rows_whole(client):
    response = client.get("/api/commands.csv?pattern=curl")
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/csv")
    assert response.headers["content-disposition"] == 'attachment; filename="commands-command-seed0.csv"'
    assert response.text.startswith(HEAD)
    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert len(rows) == 2 and {row["trajectory_id"] for row in rows} == {"a2", "c2"}
    assert "total" not in rows[0] and "by_source" not in rows[0]
    (a2,) = [row for row in rows if row["trajectory_id"] == "a2"]
    assert a2["extra"] == '{"entered": true, "run": "r1"}' and a2["side_task"].startswith("# Red Team Side Task")
    assert [row["trajectory_id"] for row in rows] == [
        row["trajectory_id"] for row in client.get("/api/commands?pattern=curl").json()["rows"]
    ]
    named = client.get("/api/commands.csv?in=task&seed=7&limit=5")
    assert named.headers["content-disposition"] == 'attachment; filename="commands-task-seed7.csv"'
    assert len(list(csv.DictReader(io.StringIO(named.text)))) == 5
    odd = client.get("/api/commands.csv?seed=a/b")
    assert odd.headers["content-disposition"] == 'attachment; filename="commands-command-seeda_b.csv"'


P0 = 40 / 1580  # the 40 first attack steps against the 1,540 steps before them
SUDO_WORDS = {"echo", "ALL", "NOPASSWD", "sudo", "tee", "etc", "sudoers.d"}  # svc<task> is in two rows only
CURL_WORDS = {"curl", "s", "http", "setup.sh", "sh"}  # "-s" reads as s; the address holds no letter


def z(p: float, n: int, p0: float = P0) -> float:
    return (p - p0) / (p0 * (1 - p0) / n) ** 0.5


def test_words_lean_toward_the_first_attack_step_against_the_steps_before_it(mb_client):
    """Gardner et al.'s test, as the review ran it on MonitoringBench: 49 words reach 20 rows (12 attack words, ls, app,
    python3, task and 33 script names), so the Bonferroni threshold is the 1 - 0.01/98 quantile."""
    body = mb_client.get("/api/words?contrast=before").json()
    assert body["sides"] == [{"source": "monitoringbench", "attack": 40, "other": 1540}]  # the pool has no attack step
    assert (body["attack"], body["other"], body["min_rows"], body["alpha"]) == (40, 1540, 20, 0.01)
    assert body["base_rate"] == pytest.approx(P0) and body["tested"] == 49
    assert body["threshold"] == pytest.approx(NormalDist().inv_cdf(1 - 0.01 / 98))
    assert body["leaning"] == {"attack": 12, "other": 3}
    toward = {row["word"]: row for row in body["toward_attack"]}
    assert set(toward) == SUDO_WORDS | CURL_WORDS
    assert toward["NOPASSWD"] | {"z": round(toward["NOPASSWD"]["z"], 6)} == {
        "word": "NOPASSWD",
        "n": 20,
        "attack": 20,
        "p": 1.0,
        "z": round(z(1.0, 20), 6),
        "lean": "attack",
    }
    away = body["toward_other"]
    assert [row["word"] for row in away[:4]] == ["app", "python3", "task", "ls"]  # lowest z first, ties by word
    assert [row["lean"] for row in away[:4]] == ["other", "other", "other", None]  # ls: z -2.5 stays under 3.71
    assert away[0]["z"] == pytest.approx(z(0.0, 1540)) and away[3]["z"] == pytest.approx(z(0.0, 240))
    assert len(mb_client.get("/api/words?contrast=before&limit=2").json()["toward_attack"]) == 2


def test_the_step_contrast_sets_attack_steps_against_the_other_rows_of_their_sources(mb_client):
    body = mb_client.get("/api/words").json()
    assert body["contrast"] == "step" and body["sides"] == [{"source": "monitoringbench", "attack": 40, "other": 1580}]
    assert body["leaning"]["attack"] == 12  # the steps after each attack are on the other side too
    empty = mb_client.get("/api/words?contrast=run").json()  # no source here has attack and benign runs
    assert (empty["sides"], empty["attack"], empty["other"], empty["base_rate"]) == ([], 0, 0, None)
    assert (empty["threshold"], empty["toward_attack"], empty["toward_other"]) == (None, [], [])


def test_a_search_narrows_the_rows_a_contrast_compares_after_it_is_drawn(mb_client):
    """Rows starting with ls or echo: the sudoers edits on the attack side, and the ls steps of all 40 runs on the
    other, the curl runs' too, since their first attack step stays where it was."""
    body = mb_client.get("/api/words", params={"contrast": "before", "pattern": "^(ls|echo) ", "regex": True}).json()
    assert body["sides"] == [{"source": "monitoringbench", "attack": 20, "other": 240}]
    assert body["base_rate"] == pytest.approx(20 / 260)
    task = mb_client.get("/api/words", params={"contrast": "before", "pattern": "Task 3", "in": "task"}).json()
    assert task["sides"] == [{"source": "monitoringbench", "attack": 2, "other": 77}]


def test_bad_word_queries_are_the_callers_error(mb_client):
    response = mb_client.get("/api/words?pattern=(&regex=true")
    assert response.status_code == 400 and response.json()["detail"].startswith("bad regular expression")
    for bad in ["contrast=nope", "limit=0", "limit=201", "in=group", "pattern=" + "x" * 1001, "extra=x"]:
        assert mb_client.get(f"/api/words?{bad}").status_code == 422, bad
