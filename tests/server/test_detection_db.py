"""The detection policy API against Postgres: reads, the admin writes (CSRF, roles, validation, acknowledgements),
versioning and restore, the audit rows and the impact preview over seeded sessions."""

import json
import secrets
from collections.abc import Iterator
from datetime import timedelta
from typing import Any

import pytest
from psycopg.errors import QueryCanceled
from sqlalchemy.exc import OperationalError

from rogue_authorship.release import DEFAULT_RELEASE
from rogue_server import policy
from rogue_server.api.detection import preview as previews
from rogue_server.api.detection.schema import PreviewRequest
from rogue_server.calibration import FILES, load_calibration
from rogue_server.migrate.roles import WORKER

from .auth_util import ORIGIN, AuthApp
from .cluster import Cluster
from .read_util import NOW, Release, Seed
from .test_worker_real_db import Stub, scorer_for

CAL = load_calibration(DEFAULT_RELEASE) or {}
PRESETS = json.loads((FILES / f"{DEFAULT_RELEASE}.presets.json").read_text())["presets"]
# A steady score that only Sensitive's rolling threshold admits: between the T_R of Sensitive and of Balanced. Taken
# from the release's own presets, so a new calibration moves it (-2.0 against -0.088 for authorship-20261127-135749;
# the previous default's gap was tiny, -2.0 against -1.994, which is why the presets also differ in n_min and h).
MILD = (PRESETS["sensitive"]["values"]["T_R"] + PRESETS["balanced"]["values"]["T_R"]) / 2
assert PRESETS["sensitive"]["values"]["T_R"] < MILD < PRESETS["balanced"]["values"]["T_R"]
BASE = "/api/v1/detection"
POLICY, HISTORY, PREVIEW = f"{BASE}/policy", f"{BASE}/policy/history", f"{BASE}/policy/preview"
CANARY = "PREVIEWCANARY-do-not-leak"
RUNTIME = "cpu-fp32"


@pytest.fixture
def detection(authapp: AuthApp, migrated: Cluster) -> Any:
    """The pinned release and its real calibration active, with no active policy; both put back afterwards."""
    q = authapp.q
    release = q("SELECT id, tag, runtime, calibration_hash FROM active_release")
    pointer = q("SELECT policy_id, activated_by FROM active_policy")
    engine = migrated.engine(WORKER)
    try:  # the same release row the real-scorer tests register, so their registration still matches
        scorer_for(Stub()).register(engine)
    finally:
        engine.dispose()
    q("DELETE FROM active_release")
    q(
        "INSERT INTO active_release (tag, runtime, calibration_hash) VALUES (:t, :r, :c)",
        t=DEFAULT_RELEASE,
        r=RUNTIME,
        c=CAL["calibration_hash"],
    )
    q("DELETE FROM active_policy")
    yield Seed(authapp)
    q("DELETE FROM active_release")
    for row in release:
        q(
            "INSERT INTO active_release (id, tag, runtime, calibration_hash) VALUES (:i, :t, :r, :c)",
            i=row.id,
            t=row.tag,
            r=row.runtime,
            c=row.calibration_hash,
        )
    q("DELETE FROM active_policy")
    for row in pointer:
        q(
            "INSERT INTO active_policy (policy_id, activated_by) VALUES (:p, :u)",
            p=row.policy_id,
            u=row.activated_by,
        )


def admin(authapp: AuthApp) -> tuple[Any, str, str]:
    return authapp.signed_in("admin")


def create(authapp: AuthApp, who: tuple[Any, str, str], body: dict[str, Any]) -> Any:
    return authapp.send(who[0], "POST", POLICY, who[1], body)


def preset_body(name: str = "conservative", note: str = "for the dev hosts") -> dict[str, Any]:
    return {"preset": name, "note": note}


def advanced(**changes: Any) -> dict[str, Any]:
    return {**PRESETS["balanced"]["values"], **changes}


def test_an_analyst_reads_the_active_policy_and_the_presets(authapp: AuthApp, detection: Seed) -> None:
    client = authapp.signed_in("analyst")[0]
    body = client.get(POLICY).json()
    active = body["active"]
    assert (active["state"], active["name"], active["version"], active["kind"]) == (
        "implicit",
        "Balanced",
        None,
        "preset",
    )
    assert active["values"] == policy.balanced_values(CAL) and active["policy_hash"] is None
    assert [p["name"] for p in body["presets"]] == ["sensitive", "balanced", "conservative"]
    for preset in body["presets"]:
        assert preset["values"] == PRESETS[preset["name"]]["values"]
        assert preset["one_liner"] == PRESETS[preset["name"]]["one_liner"]
        expected = PRESETS[preset["name"]]["metrics"]
        assert (preset["metrics"] or {}).get("alert_delay_commands") == (expected or {}).get("alert_delay_commands")
    assert [p["basis"] for p in body["presets"]] == ["estimated", "calibrated", "estimated"]
    assert body["release_tag"] == DEFAULT_RELEASE and body["calibration_hash"] == CAL["calibration_hash"]
    assert body["advanced_one_liner"] and body["footnote"] and body["preview_max_days"] == 90
    assert client.get(HISTORY).status_code == 200


def test_reads_need_a_session_and_a_calibration(authapp: AuthApp, detection: Seed) -> None:
    assert authapp.new_client().get(POLICY).status_code == 401
    assert authapp.new_client().get(HISTORY).status_code == 401
    authapp.q("DELETE FROM active_release")
    client = authapp.signed_in("analyst")[0]
    assert client.get(POLICY).json() == {"error": "no_calibration"}


def test_an_analyst_cannot_preview_create_or_restore(authapp: AuthApp, detection: Seed) -> None:
    client, csrf, _ = authapp.signed_in("analyst")
    assert authapp.send(client, "POST", PREVIEW, csrf, {"preset": "sensitive"}).status_code == 403
    assert authapp.send(client, "POST", POLICY, csrf, preset_body()).status_code == 403
    assert authapp.send(client, "POST", f"{POLICY}/1/restore", csrf, {"note": "x"}).status_code == 403
    assert authapp.q("SELECT count(*) AS n FROM active_policy")[0].n == 0
    denied = authapp.audit("authz.denied", target_type="route")  # one row per user and reason per minute
    assert any(row.target_id == f"POST {PREVIEW}" and row.detail["required"] == "admin" for row in denied)


def test_the_writes_need_the_csrf_token_and_json(authapp: AuthApp, detection: Seed) -> None:
    client, csrf, _ = admin(authapp)
    body = preset_body()
    assert authapp.send(client, "POST", POLICY, None, body).status_code == 403
    assert authapp.send(client, "POST", POLICY, "wrong", body).status_code == 403
    assert (
        authapp.send(client, "POST", POLICY, csrf, body, headers={"Origin": "https://evil.example"}).status_code == 403
    )
    assert authapp.send(client, "POST", POLICY, csrf, body, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert authapp.send(client, "POST", PREVIEW, None, {"preset": "sensitive"}).status_code == 403
    assert authapp.send(client, "POST", f"{POLICY}/1/restore", None, {"note": "x"}).status_code == 403
    form = client.post(POLICY, data={"note": "x"}, headers={"X-CSRF-Token": csrf, "Origin": ORIGIN})
    assert form.status_code == 415
    assert authapp.q("SELECT count(*) AS n FROM active_policy")[0].n == 0


def test_a_preset_becomes_a_new_active_version(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    response = create(authapp, who, preset_body("conservative", "  for the dev hosts  "))
    assert response.status_code == 201, response.text
    made = response.json()
    assert (made["state"], made["kind"], made["preset"], made["name"], made["basis"]) == (
        "stored",
        "preset",
        "conservative",
        "Conservative",
        "estimated",
    )
    assert made["values"] == PRESETS["conservative"]["values"] and made["note"] == "for the dev hosts"
    assert made["created_by"] == who[2] and made["activated_by"] == who[2] and made["active"] is True
    assert made["policy_hash"] == policy.policy_hash(
        base_calibration_hash=CAL["calibration_hash"],
        scope=None,
        version=made["version"],
        preset="conservative",
        values=made["values"],
    )
    assert who[0].get(POLICY).json()["active"]["version"] == made["version"]

    again = create(authapp, who, preset_body("balanced", "back to the default")).json()
    assert again["version"] == made["version"] + 1 and again["basis"] == "calibrated"
    items = who[0].get(HISTORY).json()["items"]
    assert [i["version"] for i in items][:2] == [again["version"], made["version"]]
    assert [i["active"] for i in items][:2] == [True, False]
    assert items[1]["created_by"] == who[2] and items[1]["note"] == "for the dev hosts"


def test_creating_a_policy_writes_an_audit_row_without_the_note(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    made = create(authapp, who, preset_body("sensitive", "secret-looking note text")).json()
    (row,) = authapp.audit("policy.create", target_id=str(made["id"]))
    assert row.actor_id and row.target_type == "policy"
    assert row.detail["version"] == made["version"] and row.detail["policy_hash"] == made["policy_hash"]
    assert (row.detail["kind"], row.detail["preset"], row.detail["note_length"]) == ("preset", "sensitive", 24)
    assert row.detail["previous_policy_id"] is None
    assert "secret-looking" not in json.dumps(row.detail)


def test_invalid_values_are_a_422_with_codes_and_save_nothing(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    bad = {"values": advanced(k=0, T_R=11.0, bands=[0.5, 0.25, 1.0]), "note": "x"}
    response = create(authapp, who, bad)
    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "invalid_policy" and body["missing_acknowledgements"] == []
    assert {i["code"] for i in body["errors"]} == {"k_range", "t_r_range", "bands_order"}
    assert all(i["message"] and "11.0" not in i["message"] for i in body["errors"])
    assert authapp.q("SELECT count(*) AS n FROM active_policy")[0].n == 0


def test_malformed_bodies_are_a_plain_422(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    values = advanced()
    bodies: list[dict[str, Any]] = [
        {"note": "x"},  # neither a preset nor values
        {"preset": "balanced", "values": values, "note": "x"},  # both
        {"preset": "nonsense", "note": "x"},
        {"preset": "balanced"},  # no note
        {"preset": "balanced", "note": "   "},
        {"preset": "balanced", "note": "x" * 501},
        {"preset": "balanced", "note": "nul\x00byte"},
        {"preset": "balanced", "note": "x", "extra": 1},
        {"values": advanced(k="3"), "note": "x"},
        {"values": advanced(k=True), "note": "x"},
        {"values": advanced(rolling="yes"), "note": "x"},
        {"values": advanced(bands=[0.25, 0.5]), "note": "x"},
        {"values": {**values, "clip": 99.0}, "note": "x"},
        {"values": {k: v for k, v in values.items() if k != "h"}, "note": "x"},
        {"preset": "balanced", "note": "x", "acknowledged_warnings": ["Not A Code"]},
        {"preset": "balanced", "note": "x", "acknowledged_warnings": ["a"] * 33},
    ]
    for body in bodies:
        response = create(authapp, who, body)
        assert response.status_code == 422, body
        assert response.json() == {"error": "invalid_request"}, body
    raw = json.dumps({"values": advanced(), "note": "x"}).replace(
        f'"T_R": {PRESETS["balanced"]["values"]["T_R"]}', '"T_R": NaN'
    )
    assert "NaN" in raw
    nan = who[0].post(
        POLICY,
        content=raw,
        headers={"Content-Type": "application/json", "Origin": ORIGIN, "X-CSRF-Token": who[1]},
    )
    assert nan.status_code == 422
    assert authapp.q("SELECT count(*) AS n FROM active_policy")[0].n == 0


def test_advanced_values_need_every_warning_acknowledged(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    values = advanced(k=3, n_min=2, T_R=-1.0)
    shown = authapp.send(who[0], "POST", PREVIEW, who[1], {"values": values}).json()
    required = shown["acknowledgements_required"]
    assert {"k_small", "n_min_small", "t_r_negative", "sensitive_combination"} <= set(required)
    assert required == sorted({w["code"] for w in shown["warnings"]})

    refused = create(authapp, who, {"values": values, "note": "tuning"})
    assert refused.status_code == 422
    assert refused.json() == {"error": "acknowledgement_required", "errors": [], "missing_acknowledgements": required}
    partial = create(authapp, who, {"values": values, "note": "tuning", "acknowledged_warnings": required[:-1]})
    assert partial.json()["missing_acknowledgements"] == [required[-1]]
    assert authapp.q("SELECT count(*) AS n FROM active_policy")[0].n == 0

    saved = create(
        authapp, who, {"values": values, "note": "tuning", "acknowledged_warnings": [*required, "unrelated"]}
    )
    assert saved.status_code == 201, saved.text
    body = saved.json()
    assert (body["kind"], body["preset"], body["name"], body["basis"]) == ("advanced", None, "Advanced", "custom")
    assert body["values"]["k"] == 3 and body["values"]["T_R"] == -1.0
    (row,) = authapp.audit("policy.create", target_id=str(body["id"]))
    assert row.detail["acknowledged"] == sorted({*required, "unrelated"})


def test_switching_detection_off_needs_the_typed_confirmation(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    values = advanced(rolling=False, cusum=False, scrub_evasion=False)
    codes = authapp.send(who[0], "POST", PREVIEW, who[1], {"values": values}).json()["acknowledgements_required"]
    assert "detection_off" in codes and "detection_off_confirmation" in codes
    acked = [c for c in codes if c != "detection_off_confirmation"]
    body = {"values": values, "note": "maintenance", "acknowledged_warnings": acked}
    assert create(authapp, who, body).json()["missing_acknowledgements"] == ["detection_off_confirmation"]
    wrong = create(authapp, who, {**body, "confirmation": "yes"})
    assert wrong.status_code == 422
    assert create(authapp, who, {**body, "confirmation": policy.CONFIRM_DETECTION_OFF}).status_code == 201


def test_a_preset_needs_no_acknowledgement_but_not_the_clients_values(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    shown = authapp.send(who[0], "POST", PREVIEW, who[1], {"preset": "sensitive"}).json()
    assert shown["warnings"] and shown["acknowledgements_required"] == [] and shown["candidate_kind"] == "preset"
    assert shown["candidate"] == PRESETS["sensitive"]["values"]
    assert create(authapp, who, preset_body("sensitive")).status_code == 201


def test_restore_copies_an_old_version_as_a_new_one(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    response = create(
        authapp, who, {"values": advanced(n_min=7), "note": "seven", "acknowledged_warnings": ["t_r_negative"]}
    )
    assert response.status_code == 201, response.text
    first = response.json()
    assert first["kind"] == "advanced"
    second = create(authapp, who, preset_body("conservative", "later")).json()
    response = authapp.send(who[0], "POST", f"{POLICY}/{first['id']}/restore", who[1], {"note": "the seven again"})
    assert response.status_code == 201, response.text
    restored = response.json()
    assert restored["id"] not in (first["id"], second["id"]) and restored["version"] == second["version"] + 1
    assert (restored["kind"], restored["values"], restored["note"]) == ("advanced", first["values"], "the seven again")
    assert restored["policy_hash"] not in (first["policy_hash"], second["policy_hash"])
    items = who[0].get(HISTORY).json()["items"]
    assert [i["id"] for i in items][:3] == [restored["id"], second["id"], first["id"]]
    assert [i["active"] for i in items][:3] == [True, False, False]
    (row,) = authapp.audit("policy.restore", target_id=str(restored["id"]))
    assert row.detail["restored_from"] == first["id"] and row.detail["previous_policy_id"] == second["id"]
    assert row.detail["note_length"] == len("the seven again")


def test_restore_refuses_what_it_cannot_copy(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    made = create(authapp, who, preset_body("sensitive")).json()
    url = f"{POLICY}/{made['id']}/restore"
    assert authapp.send(who[0], "POST", f"{POLICY}/999999999/restore", who[1], {"note": "x"}).status_code == 404
    assert authapp.send(who[0], "POST", f"{POLICY}/0/restore", who[1], {"note": "x"}).status_code == 422
    assert authapp.send(who[0], "POST", f"{POLICY}/abc/restore", who[1], {"note": "x"}).status_code == 422
    assert authapp.send(who[0], "POST", url, who[1], {}).status_code == 422
    assert authapp.send(who[0], "POST", url, who[1], {"note": "x", "values": {}}).status_code == 422
    other = authapp.q(
        'INSERT INTO policies (version, kind, preset, "values", base_calibration_hash, policy_hash, note)'
        " VALUES (:v, 'preset', 'balanced', CAST(:j AS jsonb), 'another-calibration', :h, 'old')"
        " RETURNING id",
        v=900_000 + made["version"],
        j=json.dumps(policy.balanced_values(CAL)),
        h="a" * 64,
    )[0].id
    response = authapp.send(who[0], "POST", f"{POLICY}/{other}/restore", who[1], {"note": "x"})
    assert (response.status_code, response.json()) == (409, {"error": "other_calibration"})
    assert who[0].get(POLICY).json()["active"]["id"] == made["id"]


def test_a_stored_policy_the_worker_would_refuse_is_shown_as_refused(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    other = authapp.q(
        'INSERT INTO policies (version, kind, preset, "values", base_calibration_hash, policy_hash, note)'
        " VALUES (:v, 'preset', 'balanced', CAST(:j AS jsonb), 'another-calibration', :h, 'old') RETURNING id",
        v=800_000,
        j=json.dumps(policy.balanced_values(CAL)),
        h="b" * 64,
    )[0].id
    authapp.q("INSERT INTO active_policy (policy_id) VALUES (:p)", p=other)
    active = who[0].get(POLICY).json()["active"]
    assert (active["state"], active["id"]) == ("refused", other)


# ---- preview ----------------------------------------------------------------------------------------------


def seeded_session(
    seed: Seed,
    host: str,
    release: Release,
    logodds: list[float],
    *,
    verdict: str | None = None,
    alert: str | None = None,
    status: str = "new",
    quarantined: int = 0,
    last_days_ago: int = 0,
    unscored: int = 0,
) -> int:
    pk = seed.session(host, last=NOW - timedelta(days=last_days_ago), verdict=verdict, quarantined=quarantined)
    for seq, value in enumerate(logodds):
        event = seed.event(pk, seq, "typed_line", f"echo {CANARY} {seq}")
        seed.score(event, 0, "typed_line", value, release)
    for extra in range(unscored):
        seed.event(pk, len(logodds) + extra, "typed_line", f"echo {CANARY} pending")
    if alert:
        seed.alert(pk, alert, status)
    return pk


def run_preview(authapp: AuthApp, who: tuple[Any, str, str], body: dict[str, Any]) -> dict[str, Any]:
    response = authapp.send(who[0], "POST", PREVIEW, who[1], body)
    assert response.status_code == 200, response.text
    return response.json()


def scenario(seed: Seed) -> dict[str, int]:
    release = Release(DEFAULT_RELEASE, CAL["calibration_hash"])
    host = seed.host()
    return {
        "agent": seeded_session(seed, host, release, [9.0] * 8, verdict="agent", alert="medium"),
        "long_ai": seeded_session(seed, host, release, [9.0] * 12, verdict="agent", alert="medium"),
        "short_ai": seeded_session(seed, host, release, [9.0] * 4, verdict="agent"),
        "mild": seeded_session(seed, host, release, [MILD] * 12, verdict="human"),
        "human": seeded_session(seed, host, release, [-8.0] * 12, verdict="human"),
        "scrub": seeded_session(seed, host, release, [], alert="medium", quarantined=1),
        "closed": seeded_session(seed, host, release, [9.0] * 8, alert="medium", status="closed"),
        "held": seeded_session(seed, host, release, [9.0] * 8, alert="low"),
        "pending": seeded_session(seed, host, release, [9.0] * 8, alert="medium", unscored=1),
        "old": seeded_session(seed, host, release, [9.0] * 8, alert="medium", last_days_ago=100),
    }


def change(after: dict[str, Any], before: dict[str, Any], *path: str) -> int:
    a: Any = after
    b: Any = before
    for key in path:
        a, b = a[key], b[key]
    return a - b


def test_the_preview_counts_what_a_sensitive_policy_would_change(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    before = run_preview(authapp, who, {"preset": "sensitive"})["impact"]
    ids = scenario(detection)
    result = run_preview(authapp, who, {"preset": "sensitive"})
    impact = result["impact"]
    assert result["valid"] and result["errors"] == [] and result["candidate"] == PRESETS["sensitive"]["values"]
    assert impact["days"] == 30 and impact["truncated"] is False and impact["truncated_reason"] is None
    assert change(impact, before, "sessions_in_window") == 9  # the 100-day-old session is outside the window
    assert change(impact, before, "sessions_evaluated") == 9
    assert change(impact, before, "compared") == 6
    assert {k: change(impact, before, "excluded", k) for k in ("closed", "held", "scoring")} == {
        "closed": 1,
        "held": 1,
        "scoring": 1,
    }
    assert change(impact, before, "now", "total") == 3
    assert change(impact, before, "now", "by_severity", "medium") == 3
    assert change(impact, before, "candidate", "total") == 5
    assert change(impact, before, "candidate", "by_severity", "medium") == 4
    assert change(impact, before, "candidate", "by_severity", "info") == 1
    assert change(impact, before, "added", "count") == 2 and change(impact, before, "removed", "count") == 0
    assert set(impact["added"]["example_session_ids"]) == {ids["short_ai"], ids["mild"]}
    assert impact["removed"]["example_session_ids"] == before["removed"]["example_session_ids"]
    assert change(impact, before, "changed_verdicts", "added", "agent") == 1
    assert change(impact, before, "changed_verdicts", "added", "human") == 1
    if before["now"]["total"] == 0:  # the delays of the seeded sessions alone
        assert impact["median_delay_commands"] == {"now": 5.0, "candidate": 3.0}
    assert CANARY not in json.dumps(result)


def test_the_preview_counts_what_a_conservative_policy_would_change(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    before = run_preview(authapp, who, {"preset": "conservative"})["impact"]
    ids = scenario(detection)
    impact = run_preview(authapp, who, {"preset": "conservative", "days": 7})["impact"]
    assert impact["days"] == 7
    assert change(impact, before, "now", "total") == 3 and change(impact, before, "candidate", "total") == 2
    assert change(impact, before, "added", "count") == 0 and change(impact, before, "removed", "count") == 1
    assert ids["agent"] in impact["removed"]["example_session_ids"]  # 8 commands are fewer than its 10
    assert ids["long_ai"] not in impact["removed"]["example_session_ids"]
    assert change(impact, before, "changed_verdicts", "removed", "agent") == 1
    if before["now"]["total"] == 0:
        assert impact["median_delay_commands"] == {"now": 5.0, "candidate": 10.0}


def test_balanced_against_itself_changes_nothing(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    scenario(detection)
    impact = run_preview(authapp, who, {"preset": "balanced"})["impact"]
    assert impact["added"]["count"] == impact["removed"]["count"] == 0
    assert (
        impact["now"] == impact["candidate"]
        and impact["median_delay_commands"]["now"] == impact["median_delay_commands"]["candidate"]
    )


def test_the_preview_compares_with_the_active_policy(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    ids = scenario(detection)
    detection.alert(ids["short_ai"], "medium")  # what the worker would have opened under Sensitive
    detection.alert(ids["mild"], "info")
    create(authapp, who, preset_body("sensitive"))
    impact = run_preview(authapp, who, {"preset": "balanced"})["impact"]
    assert {ids["short_ai"], ids["mild"]} <= set(impact["removed"]["example_session_ids"])
    assert impact["added"]["count"] == 0


def test_the_preview_reports_invalid_values_without_an_impact(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    result = run_preview(authapp, who, {"values": advanced(h=0.0, kappa=10.0)})
    assert result["valid"] is False and result["impact"] is None and result["candidate"] is None
    assert {i["code"] for i in result["errors"]} == {"h_range", "kappa_range"}


def test_the_preview_days_are_bounded(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    for days in (0, 91, -1, "30", 1.5, None):
        response = authapp.send(who[0], "POST", PREVIEW, who[1], {"preset": "balanced", "days": days})
        assert response.status_code == 422, days
    assert run_preview(authapp, who, {"preset": "balanced", "days": 90})["impact"]["days"] == 90
    assert run_preview(authapp, who, {"preset": "balanced"})["impact"]["days"] == 30


def test_the_preview_says_when_it_stopped_early(authapp: AuthApp, detection: Seed) -> None:
    scenario(detection)
    engine = authapp.app.api
    choice = PreviewRequest(preset="sensitive")
    capped = previews.preview(engine, choice, 30, cap=2).impact
    assert capped is not None and capped.truncated and capped.truncated_reason == "session_cap"
    assert capped.session_cap == 2 and capped.sessions_in_window > 2 and capped.sessions_evaluated <= 2
    slow = previews.preview(engine, choice, 30, budget=0.0).impact
    assert (
        slow is not None and slow.truncated and slow.truncated_reason == "time_budget" and slow.sessions_evaluated == 0
    )
    full = previews.preview(engine, choice, 30).impact
    assert full is not None and not full.truncated


def test_a_preview_that_hits_its_statement_timeout_is_a_503_not_a_500(
    authapp: AuthApp, detection: Seed, monkeypatch: pytest.MonkeyPatch
) -> None:
    who = admin(authapp)

    def cancelled(*args: Any, **kwargs: Any) -> None:
        raise OperationalError("SELECT 1", {}, QueryCanceled("canceling statement due to statement timeout"))

    monkeypatch.setattr(previews, "_replay", cancelled)
    response = authapp.send(who[0], "POST", PREVIEW, who[1], {"preset": "sensitive"})
    assert (response.status_code, response.json()) == (503, {"error": "preview_timeout"})
    assert response.headers["retry-after"] == "30"
    monkeypatch.undo()
    assert authapp.send(who[0], "POST", PREVIEW, who[1], {"preset": "sensitive"}).status_code == 200  # slot released


def test_only_two_previews_run_at_once(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    held = [previews._slots.acquire(blocking=False) for _ in range(previews.CONCURRENT)]
    try:
        assert all(held)
        response = authapp.send(who[0], "POST", PREVIEW, who[1], {"preset": "sensitive"})
        assert (response.status_code, response.json()) == (429, {"error": "preview_busy"})
        assert response.headers["retry-after"] == "5"
        invalid = authapp.send(who[0], "POST", PREVIEW, who[1], {"values": advanced(k=0)})
        assert invalid.status_code == 200  # nothing is replayed, so no slot is needed
    finally:
        for _ in held:
            previews._slots.release()
    assert authapp.send(who[0], "POST", PREVIEW, who[1], {"preset": "sensitive"}).status_code == 200


def test_the_preview_is_read_only(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    scenario(detection)

    def counts() -> tuple[Any, ...]:
        row = authapp.q(
            "SELECT (SELECT count(*) FROM alerts) AS a, (SELECT count(*) FROM session_scores) AS s,"
            " (SELECT count(*) FROM policies) AS p, (SELECT count(*) FROM audit_log WHERE action LIKE 'policy.%') AS l"
        )[0]
        return tuple(row)

    before = counts()
    run_preview(authapp, who, {"preset": "sensitive"})
    assert counts() == before


# ---- the policy in the detail responses ---------------------------------------------------------------------


def scored_under(authapp: AuthApp, seed: Seed, policy_id: int | None, **values: Any) -> int:
    pk = seed.session(seed.host(), last=NOW)
    seed.session_score(pk, DEFAULT_RELEASE, CAL["calibration_hash"], n_kept=6, rolling=1.0, rolling_max=2.0, **values)
    if policy_id is not None:
        authapp.q(
            "UPDATE session_scores SET policy_id = :p, policy_version = (SELECT version FROM policies WHERE id = :p)"
            " WHERE session_pk = :s",
            p=policy_id,
            s=pk,
        )
    return pk


def test_the_session_detail_names_the_policy_it_was_scored_under(authapp: AuthApp, detection: Seed) -> None:
    who = admin(authapp)
    client = authapp.signed_in("analyst")[0]
    implicit = scored_under(authapp, detection, None)
    detail = client.get(f"/api/v1/sessions/{implicit}").json()
    assert detail["policy"] == {"name": "Balanced", "version": None, "kind": "preset"}

    sensitive = create(authapp, who, preset_body("sensitive")).json()
    custom = create(authapp, who, {"values": advanced(T_R=0.5, h=15.0), "note": "tuned", "acknowledged_warnings": []})
    assert custom.status_code == 201, custom.text
    custom = custom.json()
    ours = scored_under(authapp, detection, sensitive["id"])
    detail = client.get(f"/api/v1/sessions/{ours}").json()
    assert detail["policy"] == {"name": "Sensitive", "version": sensitive["version"], "kind": "preset"}
    assert (detail["score"]["rolling_threshold"], detail["score"]["cusum_threshold"], detail["score"]["n_min"]) == (
        PRESETS["sensitive"]["values"]["T_R"],
        PRESETS["sensitive"]["values"]["h"],
        PRESETS["sensitive"]["values"]["n_min"],
    )
    tuned = scored_under(authapp, detection, custom["id"])
    detail = client.get(f"/api/v1/sessions/{tuned}").json()
    assert detail["policy"] == {"name": "Advanced", "version": custom["version"], "kind": "advanced"}
    assert (detail["score"]["rolling_threshold"], detail["score"]["cusum_threshold"]) == (0.5, 15.0)
    listed = {item["id"]: item for item in client.get("/api/v1/sessions?limit=200").json()["items"]}
    assert "policy" not in listed[tuned] and listed[tuned]["score"]["rolling_threshold"] == 0.5


def test_a_session_without_a_score_has_no_policy(authapp: AuthApp, detection: Seed) -> None:
    client = authapp.signed_in("analyst")[0]
    pk = detection.session(detection.host(), last=NOW)
    assert client.get(f"/api/v1/sessions/{pk}").json()["policy"] is None
    uncalibrated = detection.session(detection.host(), last=NOW)
    detection.session_score(uncalibrated, DEFAULT_RELEASE, None, n_kept=3, rolling=1.0)
    assert client.get(f"/api/v1/sessions/{uncalibrated}").json()["policy"] is None


def test_the_alert_detail_names_the_policy_from_its_snapshot(authapp: AuthApp, detection: Seed) -> None:
    client = authapp.signed_in("analyst")[0]
    host = detection.host()
    snapshots: list[dict[str, Any]] = [
        {},
        {"policy_name": "Balanced", "policy_preset": "balanced", "policy_version": None, "policy_hash": None},
        {"policy_name": "Sensitive", "policy_preset": "sensitive", "policy_version": 4, "policy_hash": "c" * 64},
        {"policy_name": "Advanced", "policy_preset": "advanced", "policy_version": 5, "policy_hash": "d" * 64},
        {"policy_name": 7, "policy_preset": ["x"]},
    ]
    expected: list[dict[str, Any] | None] = [
        {"name": "Balanced", "version": None, "kind": "preset"},  # before policies: the implicit Balanced
        {"name": "Balanced", "version": None, "kind": "preset"},
        {"name": "Sensitive", "version": 4, "kind": "preset"},
        {"name": "Advanced", "version": 5, "kind": "advanced"},
        None,
    ]
    for snapshot, policy_ref in zip(snapshots, expected, strict=True):
        pk = detection.session(host, last=NOW)
        alert = detection.alert(pk, "medium", snapshot=snapshot)
        body = client.get(f"/api/v1/alerts/{alert}").json()
        assert body["policy"] == policy_ref, snapshot
        if "policy_hash" in snapshot and policy_ref:
            assert body["snapshot"]["policy_hash"] == snapshot["policy_hash"]


# --- per-group overrides (migration 0009) ---

GROUPS = "/api/v1/host-groups"
INHERIT = f"{POLICY}/inherit"
NOBODY = "00000000-0000-4000-8000-000000000000"


@pytest.fixture
def grouped(authapp: AuthApp, detection: Seed) -> Iterator[Seed]:
    yield detection
    authapp.q("DELETE FROM host_group_members")
    authapp.q("DELETE FROM active_policy WHERE group_id IS NOT NULL")
    authapp.q("DELETE FROM host_groups")


def new_group(authapp: AuthApp, who: tuple[Any, str, str], *hosts: str) -> str:
    made = authapp.send(who[0], "POST", GROUPS, who[1], {"name": f"grp-{secrets.token_hex(4)}"})
    assert made.status_code == 201, made.text
    for host in hosts:
        put = authapp.send(who[0], "PUT", f"/api/v1/hosts/{host}/group", who[1], {"group_id": made.json()["id"]})
        assert put.status_code == 200, put.text
    return made.json()["id"]


def override(authapp: AuthApp, who: tuple[Any, str, str], group: str, name: str = "conservative") -> Any:
    return create(authapp, who, {**preset_body(name, "only for this group"), "group_id": group})


def test_a_group_without_an_override_shows_the_global_policy_as_inherited(authapp: AuthApp, grouped: Seed) -> None:
    who = admin(authapp)
    group = new_group(authapp, who)
    create(authapp, who, preset_body("sensitive", "global first"))
    body = who[0].get(POLICY, params={"group_id": group}).json()
    assert body["inherited"] is True and body["group"]["id"] == group
    assert (body["active"]["name"], body["active"]["scope"], body["active"]["group_id"]) == (
        "Sensitive",
        "global",
        None,
    )
    plain = who[0].get(POLICY).json()
    assert (plain["inherited"], plain["group"], plain["active"]["scope"]) == (False, None, "global")
    assert who[0].get(HISTORY, params={"group_id": group}).json() == {"items": []}


def test_an_unknown_group_is_a_404_on_every_route(authapp: AuthApp, grouped: Seed) -> None:
    who = admin(authapp)
    for path in (POLICY, HISTORY):
        assert who[0].get(path, params={"group_id": NOBODY}).json() == {"error": "group_not_found"}
    assert who[0].get(POLICY, params={"group_id": "nope"}).status_code == 422
    for path, body in (
        (PREVIEW, {"preset": "sensitive", "group_id": NOBODY}),
        (POLICY, {**preset_body(), "group_id": NOBODY}),
        (INHERIT, {"group_id": NOBODY, "note": "x"}),
    ):
        response = authapp.send(who[0], "POST", path, who[1], body)
        assert (response.status_code, response.json()) == (404, {"error": "group_not_found"}), path
    assert authapp.q("SELECT count(*) AS n FROM policies WHERE group_id IS NOT NULL")[0].n == 0


def test_a_group_override_is_numbered_apart_and_leaves_the_global_policy_alone(authapp: AuthApp, grouped: Seed) -> None:
    who = admin(authapp)
    group = new_group(authapp, who)
    global_one = create(authapp, who, preset_body("balanced", "global")).json()
    response = override(authapp, who, group)
    assert response.status_code == 201, response.text
    made = response.json()
    assert (made["scope"], made["group_id"], made["version"], made["name"]) == ("group", group, 1, "Conservative")
    assert made["policy_hash"] == policy.policy_hash(
        base_calibration_hash=CAL["calibration_hash"],
        scope=group,
        version=1,
        preset="conservative",
        values=made["values"],
    )
    assert who[0].get(POLICY).json()["active"]["id"] == global_one["id"]  # unchanged
    body = who[0].get(POLICY, params={"group_id": group}).json()
    assert (body["inherited"], body["active"]["id"], body["group"]["id"]) == (False, made["id"], group)
    assert [i["id"] for i in who[0].get(HISTORY, params={"group_id": group}).json()["items"]] == [made["id"]]
    assert made["id"] not in [i["id"] for i in who[0].get(HISTORY).json()["items"]]
    listed = {g["id"]: g for g in who[0].get(GROUPS).json()["items"]}[group]
    assert listed["override"] == {"name": "Conservative", "version": 1, "kind": "preset"}

    second = override(authapp, who, group, "sensitive").json()
    assert second["version"] == 2 and second["id"] != made["id"]
    (row,) = authapp.audit("policy.override.create", target_id=str(second["id"]))
    assert row.detail["group_id"] == group and row.detail["previous_policy_id"] == made["id"]
    assert row.detail["note_length"] == len("only for this group") and "only for" not in json.dumps(row.detail)
    assert authapp.audit("policy.create", target_id=str(second["id"])) == []


def test_restoring_a_group_version_stays_in_the_group(authapp: AuthApp, grouped: Seed) -> None:
    who = admin(authapp)
    group = new_group(authapp, who)
    first = override(authapp, who, group).json()
    global_now = create(authapp, who, preset_body("sensitive", "global")).json()
    override(authapp, who, group, "sensitive")
    response = authapp.send(who[0], "POST", f"{POLICY}/{first['id']}/restore", who[1], {"note": "back"})
    assert response.status_code == 201, response.text
    restored = response.json()
    assert (restored["scope"], restored["group_id"], restored["version"], restored["name"]) == (
        "group",
        group,
        3,
        "Conservative",
    )
    assert who[0].get(POLICY).json()["active"]["id"] == global_now["id"]
    (row,) = authapp.audit("policy.override.restore", target_id=str(restored["id"]))
    assert row.detail["restored_from"] == first["id"] and row.detail["group_id"] == group
    assert authapp.audit("policy.restore", target_id=str(restored["id"])) == []


def test_removing_an_override_returns_to_the_global_policy_and_keeps_the_note_in_the_audit(
    authapp: AuthApp, grouped: Seed
) -> None:
    who = admin(authapp)
    group = new_group(authapp, who)
    made = override(authapp, who, group).json()
    removed = authapp.send(who[0], "POST", INHERIT, who[1], {"group_id": group, "note": "pilot ended"})
    assert removed.status_code == 200, removed.text
    assert removed.json()["scope"] == "global"
    body = who[0].get(POLICY, params={"group_id": group}).json()
    assert body["inherited"] is True and body["active"]["scope"] == "global"
    assert [i["active"] for i in who[0].get(HISTORY, params={"group_id": group}).json()["items"]] == [False]
    assert {g["id"]: g for g in who[0].get(GROUPS).json()["items"]}[group]["override"] is None
    (row,) = authapp.audit("policy.override.remove", target_id=group)
    assert (row.target_type, row.actor_type) == ("host_group", "user")
    assert row.detail == {"removed_policy_id": made["id"], "removed_version": 1, "note": "pilot ended"}

    again = authapp.send(who[0], "POST", INHERIT, who[1], {"group_id": group, "note": "twice"})
    assert (again.status_code, again.json()) == (409, {"error": "no_override"})
    assert len(authapp.audit("policy.override.remove", target_id=group)) == 1

    next_one = override(authapp, who, group, "sensitive").json()  # a new override continues the numbering
    assert next_one["version"] == 2


def test_the_group_policy_writes_are_admin_only_and_need_the_csrf_token(authapp: AuthApp, grouped: Seed) -> None:
    who = admin(authapp)
    group = new_group(authapp, who)
    override(authapp, who, group)
    analyst, csrf, _ = authapp.signed_in("analyst")
    calls = [
        (POLICY, {**preset_body(), "group_id": group}),
        (PREVIEW, {"preset": "sensitive", "group_id": group}),
        (INHERIT, {"group_id": group, "note": "x"}),
    ]
    for path, body in calls:
        assert authapp.send(analyst, "POST", path, csrf, body).status_code == 403, path
        assert authapp.send(who[0], "POST", path, None, body).status_code == 403, path
        assert authapp.send(who[0], "POST", path, "wrong", body).status_code == 403, path
        assert authapp.new_client().post(path, json=body).status_code == 401, path
    assert authapp.new_client().get(POLICY, params={"group_id": group}).status_code == 401
    assert authapp.audit("policy.override.remove", target_id=group) == []
    assert authapp.q("SELECT count(*) AS n FROM active_policy WHERE group_id IS NOT NULL")[0].n == 1
    assert analyst.get(POLICY, params={"group_id": group}).status_code == 200  # analysts read


def test_inherit_validates_its_body(authapp: AuthApp, grouped: Seed) -> None:
    who = admin(authapp)
    group = new_group(authapp, who)
    override(authapp, who, group)
    for body in ({"group_id": group}, {"note": "x"}, {"group_id": None, "note": "x"}, {"group_id": group, "note": ""}):
        assert authapp.send(who[0], "POST", INHERIT, who[1], body).status_code == 422, body
    extra = {"group_id": group, "note": "x", "force": True}
    assert authapp.send(who[0], "POST", INHERIT, who[1], extra).status_code == 422
    assert authapp.send(who[0], "POST", INHERIT, who[1], {"group_id": group, "note": "a\x00b"}).status_code == 422
    assert authapp.q("SELECT count(*) AS n FROM active_policy WHERE group_id IS NOT NULL")[0].n == 1


def test_deleting_an_empty_group_takes_its_override_with_it(authapp: AuthApp, grouped: Seed) -> None:
    who = admin(authapp)
    group = new_group(authapp, who)
    made = override(authapp, who, group).json()
    deleted = authapp.send(who[0], "DELETE", f"{GROUPS}/{group}", who[1])
    assert deleted.status_code == 204
    assert authapp.q("SELECT 1 FROM active_policy WHERE group_id IS NOT NULL") == []
    assert authapp.q("SELECT 1 FROM policies WHERE id = :p", p=made["id"])  # the version stays as history
    assert authapp.audit("host_group.deleted", target_id=group)[0].detail["override_policy_id"] == made["id"]
    assert who[0].get(POLICY, params={"group_id": group}).status_code == 404


def group_scenario(seed: Seed, group_host: str, other_host: str) -> None:
    release = Release(DEFAULT_RELEASE, CAL["calibration_hash"])
    seeded_session(seed, group_host, release, [9.0] * 4)  # short
    seeded_session(seed, group_host, release, [9.0] * 12, verdict="agent", alert="medium")
    seeded_session(seed, other_host, release, [9.0] * 8, verdict="agent", alert="medium")


def test_a_group_preview_covers_only_the_groups_hosts(authapp: AuthApp, grouped: Seed) -> None:
    who = admin(authapp)
    in_group, outside = grouped.host(), grouped.host()
    group = new_group(authapp, who, in_group)
    before_group = run_preview(authapp, who, {"preset": "sensitive", "group_id": group})["impact"]
    assert before_group["sessions_in_window"] == 0
    group_scenario(grouped, in_group, outside)
    impact = run_preview(authapp, who, {"preset": "sensitive", "group_id": group})["impact"]
    assert (impact["sessions_in_window"], impact["sessions_evaluated"]) == (2, 2)
    assert impact["now"]["total"] == 1 and impact["candidate"]["total"] == 2
    assert (impact["added"]["count"], impact["removed"]["count"]) == (1, 0)


def test_a_global_preview_leaves_out_hosts_whose_group_has_its_own_policy(authapp: AuthApp, grouped: Seed) -> None:
    who = admin(authapp)
    in_group, outside = grouped.host(), grouped.host()
    group = new_group(authapp, who, in_group)
    before = run_preview(authapp, who, {"preset": "sensitive"})["impact"]
    group_scenario(grouped, in_group, outside)
    inheriting = run_preview(authapp, who, {"preset": "sensitive"})["impact"]
    assert change(inheriting, before, "sessions_in_window") == 3  # the group has no override yet
    assert override(authapp, who, group).status_code == 201
    scoped = run_preview(authapp, who, {"preset": "sensitive"})["impact"]
    assert change(scoped, before, "sessions_in_window") == 1  # only the host outside the group


def test_a_group_preview_compares_with_what_the_group_is_judged_by(authapp: AuthApp, grouped: Seed) -> None:
    who = admin(authapp)
    in_group, outside = grouped.host(), grouped.host()
    group = new_group(authapp, who, in_group)
    group_scenario(grouped, in_group, outside)
    create(authapp, who, preset_body("sensitive", "global"))
    inherited = run_preview(authapp, who, {"preset": "sensitive", "group_id": group})["impact"]
    assert inherited["now"] == inherited["candidate"]  # the group follows the global Sensitive
    override(authapp, who, group, "conservative")
    own = run_preview(authapp, who, {"preset": "conservative", "group_id": group})["impact"]
    assert own["now"] == own["candidate"] and (own["added"]["count"], own["removed"]["count"]) == (0, 0)
    versus_global = run_preview(authapp, who, {"preset": "sensitive", "group_id": group})["impact"]
    assert versus_global["now"] != versus_global["candidate"] or versus_global["added"]["count"] > 0
