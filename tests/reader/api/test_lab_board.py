"""The Board's JSON: rogue_eval.gates' verdict on each of the thirteen decisions, read-only, with the decisions to take
this week grouped by the command that writes their evidence."""

import re

from rogue_eval.gates import DECISION_IDS
from rogue_reader import lab
from rogue_reader.data import ANNOTATIONS_ENV


def test_the_board_lists_the_thirteen_decisions_in_due_order_with_their_rules_and_commands(empty_lab):
    body = empty_lab.get("/api/lab/decisions").json()
    found = body["decisions"]
    assert sorted(item["id"] for item in found) == sorted(DECISION_IDS)
    assert [min(item["due"]) for item in found] == sorted(min(item["due"]) for item in found)
    assert {item["status"] for item in found} == {"no evidence"}
    first = found[0]
    assert first["id"] == "D1" and first["command"] == "just splits v0 --check"
    assert first["rules"][0] == {"text": "No group crosses splits.", "source": ["plan"], "check": "no_crossing"}
    assert first["options"] and first["screens"] == ["Splits"] and first["warnings"] == []
    split_note = [(entry["date"], entry["verdict"], entry["rule_note"]) for entry in first["log"]]
    assert split_note == [("2026-10-26", "-: split hash moved", True)]  # v0's hash note records no decision
    assert not first["recorded"]
    assert body["frozen_on"] == "2026-10-17" and body["today"] == "2026-10-17"
    assert body["spend"] == {"spent": 0.0, "limit": 22.0, "gpu_h": 0.0, "runs": 0}
    assert body["sealed"] == [
        {"name": "hw-flip-test", "written": False, "sha256": None, "unseal_on": "2026-11-29", "unsealed": 0}
    ]
    assert body["experiments"] == {"total": 0, "pilot": 0, "by_kind": {}}


def test_this_weeks_cards_group_the_decisions_due_within_seven_days_by_the_command_that_fills_them(empty_lab):
    cards = empty_lab.get("/api/lab/decisions").json()["this_week"]
    assert [card["ids"] for card in cards] == [["D1"], ["D2", "D4"], ["D3"], ["D5"]]  # D6 is due on the 24th
    assert [card["command"] for card in cards] == [
        "just splits v0 --check",
        "just audit t2-mb",
        "just examples t2-mb",
        "just sweep inputs",
    ]
    assert cards[1]["due"] == "2026-10-22"
    assert cards[0]["items"] == [
        {"id": "D1", "status": "no evidence", "detail": "manifest not built: just splits v0 --check"}
    ]


def test_a_rule_note_in_the_log_records_nothing_and_keeps_the_decision_on_this_weeks_cards(empty_lab):
    """decisions/log.md ships D5's 2026-10-24 entry with option "-": its rule changed, no option was chosen."""
    body = empty_lab.get("/api/lab/decisions").json()
    d5 = next(item for item in body["decisions"] if item["id"] == "D5")
    assert [entry["date"] for entry in d5["log"]] == ["2026-10-24"] and not d5["recorded"]
    note = d5["log"][0]
    assert note["rule_note"] and note["option"] == "-" and note["verdict"] == "-: rule changed"
    assert note["note"].startswith("D5 reduced to the history length") and note["by"]
    assert ["D5"] in [card["ids"] for card in body["this_week"]]
    recorded = {"id": "D5", "date": "2026-10-24", "option": "History: all earlier commands"}
    assert not lab.is_rule_note(recorded) and lab.is_rule_note(recorded | {"option": "-"})


def test_with_evidence_in_a_card_points_at_recording_the_decision_and_the_counts_follow(lab_client):
    body = lab_client.get("/api/lab/decisions").json()
    verdicts = {item["id"]: item for item in body["decisions"]}
    assert verdicts["D1"]["status"] == "pass" and verdicts["D1"]["evidence"][0].endswith("integrity.json")
    assert verdicts["D3"]["status"] == "provisional"  # the 200-step pre-attack audit has no marks yet
    commands = {tuple(card["ids"]): card["command"] for card in body["this_week"]}
    assert commands[("D1",)] == 'just decide D1 --record --option "<option>"'
    # a failed rule is evidence in: running the audit again changes nothing, so the card points at recording it
    assert verdicts["D4"]["status"] == "fail" and commands[("D4",)] == 'just decide D4 --record --option "<option>"'
    assert body["experiments"] == {
        "total": 10,
        "pilot": 1,
        "by_kind": {"lora": 2, "overlap": 1, "pilot": 1, "probe": 2, "tfidf": 4},
    }


def test_d3_without_examples_points_at_building_them(empty_lab):
    found = {item["id"]: item for item in empty_lab.get("/api/lab/decisions").json()["decisions"]}["D3"]
    assert found["command"] == "just examples t2-mb" and found["hint"] is None and found["href"] is None


def d3_card(client) -> dict:
    return next(card for card in client.get("/api/lab/decisions").json()["this_week"] if card["ids"] == ["D3"])


def test_d3_with_its_examples_in_points_at_the_human_audit_that_it_still_waits_on(lab_client, tmp_path, monkeypatch):
    monkeypatch.setenv(ANNOTATIONS_ENV, str(tmp_path / "annotations"))  # marks of this test's own
    card = d3_card(lab_client)
    assert card["items"][0]["status"] == "provisional" and card["command"] == "just app"
    assert card["hint"] == (
        "tag 200 MonitoringBench pre-attack steps prep / unrelated / unsure in the reader; "
        "the tag decides, so only prep counts as preparation"
    )
    found = re.fullmatch(r"/run/monitoringbench/(mb-\d+-[01])\?step=(\d+)", card["href"])
    assert found and int(found[2]) < 38  # a pre-attack step: every fixture run attacks at step 38 or 39
    # once that step is marked, the card links the next pre-attack step nobody has marked
    mark = {"source": "monitoringbench", "trajectory_id": found[1], "step": int(found[2]), "annotator": "p1"}
    assert lab_client.post("/api/annotations", json=mark | {"label": "benign", "tag": "prep"}).status_code == 200
    after = d3_card(lab_client)
    assert after["href"] != card["href"] and after["href"].startswith("/run/monitoringbench/mb-")
    assert after["items"][0]["detail"].startswith("prep audit: not enough evidence: 1 of 200 steps")


def test_one_decision_reads_alone_and_only_known_ids_are_accepted(lab_client):
    found = lab_client.get("/api/lab/decision/D4").json()
    assert found["id"] == "D4" and found["command"] == "just audit t2-mb"
    assert [rule["check"] for rule in found["rules"]] == ["headline_probes", "source_only", "reproduces"]
    authorship = lab_client.get("/api/lab/decision/D13").json()
    assert authorship["id"] == "D13" and authorship["command"] == "just examples authorship"
    assert [rule["check"] for rule in authorship["rules"]] == ["balance", "headline"]
    for bad in ["D14", "D0", "d4", "D4x", "..%2Fgates"]:
        assert lab_client.get(f"/api/lab/decision/{bad}").status_code in (404, 422), bad


def test_the_board_api_takes_no_writes(lab_client):
    for path in ["/api/lab/decisions", "/api/lab/decision/D1", "/api/lab/experiments"]:
        assert lab_client.post(path, json={}).status_code == 405, path
