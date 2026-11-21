"""The Commands page's search and its CSV, over the fixture tables."""

import csv
import io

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
