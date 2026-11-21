"""The analyst read API against Postgres: sessions, events, hosts and the model view, with the role matrix, pagination,
untrusted text and the context-table boundary."""

import json
import math
import re
import secrets
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from rogue_server.worker.scorer import FAKE_TAG

from .auth_util import AuthApp
from .read_util import ALERTS, HOSTS, MODEL, NOW, RULE, SESSIONS, UNTRUSTED, WRAPPED, Seed, World, pages, without


def analyst(authapp: AuthApp) -> TestClient:
    return authapp.signed_in("analyst")[0]


READ_PATHS = [
    SESSIONS,
    f"{SESSIONS}/1",
    f"{SESSIONS}/1/events",
    ALERTS,
    f"{ALERTS}/{'0' * 8}-0000-0000-0000-{'0' * 12}",
]
READ_PATHS += [MODEL, f"{MODEL}/releases", HOSTS]


@pytest.mark.parametrize("path", READ_PATHS)
def test_read_routes_need_an_analyst_session(authapp: AuthApp, path: str) -> None:
    assert authapp.new_client().get(path).status_code == 401
    bearer = authapp.app.enrolled()[1]
    assert authapp.new_client().get(path, headers={"Authorization": f"Bearer {bearer}"}).status_code == 401
    pending = authapp.signed_in("analyst", must_change=True)[0]
    assert pending.get(path).status_code == 403
    for role in ("analyst", "admin"):
        assert authapp.signed_in(role)[0].get(path).status_code in (200, 404), (role, path)


def test_the_analyst_api_is_limited_to_600_requests_a_minute(authapp: AuthApp) -> None:
    client, _, email = authapp.signed_in("analyst")
    user = authapp.q("SELECT id FROM users WHERE lower(email) = lower(:e)", e=email)[0].id
    assert client.get(MODEL).status_code == 200
    authapp.q(
        "INSERT INTO rate_limits (key, window_start, hits) VALUES (:k, date_trunc('minute', now()), 600)"
        " ON CONFLICT (key, window_start) DO UPDATE SET hits = 600",
        k=f"analyst:{user}",
    )
    limited = client.get(MODEL)
    assert limited.status_code == 429 and limited.json() == {"error": "rate_limited"}
    assert "Retry-After" in limited.headers
    assert authapp.signed_in("analyst")[0].get(MODEL).status_code == 200  # the limit is per user


def test_the_session_list_shows_scores_alert_and_a_labelled_heuristic(authapp: AuthApp, world: World) -> None:
    body = analyst(authapp).get(SESSIONS, params={"host": world.host}).json()
    assert body["release"]["tag"] == world.release.tag and body["release"]["registered"] is True
    by_pk = {s["id"]: s for s in body["items"]}
    agent = by_pk[world.agent]
    assert agent["host"]["id"] == world.host and agent["host"]["kind"] == "sensor"
    assert agent["user"] == {"uid": 1000, "name_hmac": "a" * 32}
    assert agent["n_events"] == 7 and agent["verdict"] is None and agent["purged"] is False
    score = agent["score"]
    assert (score["n_kept"], score["rolling"], score["cusum"], score["trigger_seq"]) == (4, 5.3333, 14.5, 4)
    assert score["calibration_hash"] == world.release.calibration_hash  # not the uncalibrated or the older row
    assert (score["rolling_threshold"], score["cusum_threshold"], score["n_min"]) == (2.0, 6.0, 2)
    assert (agent["alert"]["status"], agent["alert"]["severity"]) == ("new", "high")
    assert agent["alert"]["id"] == world.alerts["agent"]
    assert agent["recent_logodds"] == [-5.0, 8.0, 2.0, 6.0]
    assert agent["heuristic"]["kind"] == "heuristic" and agent["heuristic"]["flagged"] is True
    assert agent["heuristic"]["no_tty"] is True and "no TTY" in agent["heuristic"]["summary"]
    assert agent["heuristic"]["harness_names"] == ["claude"]
    assert by_pk[world.quiet]["scrub_quarantined"] == 3 and by_pk[world.quiet]["score"] is None
    assert by_pk[world.quiet]["alert"] is None and by_pk[world.quiet]["heuristic"]["flagged"] is False
    assert by_pk[world.human]["heuristic"]["no_tty"] is False


def test_the_session_list_filters(authapp: AuthApp, world: World) -> None:
    client = analyst(authapp)

    def ids(**params: object) -> set[int]:
        items = pages(client, SESSIONS, {"host": world.host, **params})
        return {s["id"] for s in items}

    everything = {world.agent, world.older, world.human, world.quiet, world.empty}
    assert ids() == everything
    assert ids(has_alert=True) == {world.agent, world.older, world.human}
    assert ids(has_alert=False) == {world.quiet, world.empty}
    assert ids(min_severity="high") == {world.agent, world.older}
    assert ids(min_severity="low") == {world.agent, world.older, world.human}
    assert ids(min_severity="info") == {world.agent, world.older, world.human}
    assert ids(verdict="human") == {world.human}
    assert ids(verdict="agent") == {world.quiet}
    assert ids(verdict="none") == {world.agent, world.older, world.empty}
    assert ids(has_alert=True, verdict="none") == {world.agent, world.older}
    other = {s["id"] for s in pages(client, SESSIONS, {"host": world.other_host})}
    assert other == {world.remote}
    for bad in ({"verdict": "robot"}, {"min_severity": "huge"}, {"host": "not-a-uuid"}, {"limit": 0}, {"limit": 201}):
        assert client.get(SESSIONS, params=bad).status_code == 422, bad


@pytest.mark.parametrize("limit", [1, 2, 50])
def test_session_pages_cover_the_list_once_newest_first(authapp: AuthApp, world: World, limit: int) -> None:
    items = pages(analyst(authapp), SESSIONS, {"host": world.host, "limit": limit})
    got = [s["id"] for s in items]
    # `quiet` was created after `human` and shares its last_event_at: the id breaks the tie. `empty` falls back to
    # its start time, ten hours back.
    assert got == [world.agent, world.older, world.quiet, world.human, world.empty]


def test_a_bad_cursor_is_a_422_and_never_a_500(authapp: AuthApp, world: World) -> None:
    client = analyst(authapp)
    for cursor in ("!!!", "e30", "W10", "WzEsMl0", "x" * 300, "W251bGwsMV0"):
        response = client.get(SESSIONS, params={"cursor": cursor})
        assert response.status_code == 422, cursor
        assert response.json() in ({"error": "invalid_cursor"}, {"error": "invalid_request"})
    assert client.get(ALERTS, params={"cursor": "e30"}).status_code == 422


def test_the_detail_counts_what_was_scored_and_what_was_context_only(authapp: AuthApp, world: World) -> None:
    detail = analyst(authapp).get(f"{SESSIONS}/{world.agent}").json()
    assert detail["counts"] == {
        "typed_line": 4,
        "shell_c": 2,
        "exec": 1,
        "nested": 1,
        "quarantined": 1,
        "unscored": 0,
        "pieces_scored": 4,  # the older release's row does not count
        "pieces_masked": 0,
        "pieces_skipped": 1,
        "pieces_failed": 0,
    }
    assert detail["release"]["thresholds"]["commands"] == {"alert": 0.9964, "balanced": 0.0454}
    assert detail["release"]["calibration"]["provisional"] is True
    assert detail["root_session_id"] == detail["session_id"] and detail["parent_session_id"] is None
    assert detail["heuristic"]["kind"] == "heuristic"


def test_events_carry_text_scores_verdicts_unwrap_rule_and_the_trace(authapp: AuthApp, world: World) -> None:
    body = analyst(authapp).get(f"{SESSIONS}/{world.agent}/events").json()
    items = {e["seq"]: e for e in body["items"]}
    assert list(items) == [0, 1, 2, 3, 4, 5, 6] and body["next_after_seq"] is None
    assert body["command_thresholds"] == {"alert": 0.9964, "balanced": 0.0454}
    assert body["release"]["tag"] == world.release.tag

    first = items[0]
    assert (first["kind"], first["text"], first["scoring"], first["verdict"]) == (
        "typed_line",
        "ls -la",
        "scored",
        "human",
    )
    assert len(first["pieces"]) == 1  # the older release's piece is not shown
    assert first["pieces"][0]["logodds"] == -5.0 and first["pieces"][0]["unwrap_rule"] is None
    assert math.isclose(first["p_ai"], 1 / (1 + math.exp(5.0)))
    assert first["trace"] == {"n_kept": 1, "rolling": -5.0, "cusum": 0.0}

    wrapped = items[1]
    assert wrapped["text"] == WRAPPED  # the raw string, as stored
    piece = wrapped["pieces"][0]
    assert (piece["status"], piece["verdict"], piece["unwrap_rule"], piece["unwrap_version"]) == (
        "scored",
        "ai",
        RULE,
        "unwrap-abc",
    )
    assert wrapped["trace"] == {"n_kept": 2, "rolling": 1.5, "cusum": 7.5}

    assert (items[2]["scoring"], items[2]["reason"], items[2]["pieces"]) == ("not_scored", "context_only", [])
    assert items[2]["trace"] == items[1]["trace"]  # the state carries across an unscored event
    nested = items[3]
    assert (nested["scoring"], nested["reason"], nested["nested_in_seq"]) == ("not_scored", "nested_unit", 1)
    assert nested["pieces"][0]["status"] == "skipped" and nested["pieces"][0]["reason"] == "nested_unit"

    multi = items[4]
    assert [p["verdict"] for p in multi["pieces"]] == ["lean_ai", "ai"]
    assert (multi["logodds"], multi["verdict"]) == (6.0, "ai")  # the event shows its highest piece
    assert multi["redactions"] == {"token": 1}
    assert multi["trace"]["n_kept"] == 4 and multi["trace"]["rolling"] == pytest.approx(16 / 3)
    assert multi["trace"]["cusum"] == pytest.approx(14.5)
    assert (items[5]["scoring"], items[5]["reason"], items[5]["status"]) == ("not_scored", "quarantined", "quarantined")
    assert (items[6]["scoring"], items[6]["reason"], items[6]["pieces"]) == ("pending", None, [])


def agent_run(
    seed: Seed, world: World, logodds: list[float], *, exec_at: tuple[int, ...] = ()
) -> tuple[int, list[int]]:
    """A session of typed lines scored with `logodds`, with exec events at the seqs `exec_at`, so that seq and piece
    index differ. Returns the session and the seqs of the scored lines."""
    pk = seed.session(world.host, last=NOW + timedelta(minutes=5))
    seqs: list[int] = []
    seq = 0
    for value in logodds:
        while seq in exec_at:
            seed.event(pk, seq, "exec", "child")
            seq += 1
        seed.score(seed.event(pk, seq, "typed_line", f"cmd {seq}"), 0, "typed_line", value, world.release)
        seqs.append(seq)
        seq += 1
    seed.session_score(pk, world.release.tag, world.release.calibration_hash, n_kept=len(logodds))
    return pk, seqs


def test_the_detail_names_the_onset_and_the_driving_commands(authapp: AuthApp, world: World) -> None:
    # k 3, n_min 2, kappa 0.5, T_R 2, h 6: R = -6 -6 -6 -2 2 6 2 2, S = 0 0 0 5.5 11 ...; first alert at the fifth line
    pk, seqs = agent_run(Seed(authapp), world, [-6, -6, -6, 6, 6, 6, -6, 6], exec_at=(2, 7))
    assert seqs == [0, 1, 3, 4, 5, 6, 8, 9]
    detail = analyst(authapp).get(f"{SESSIONS}/{pk}").json()
    assert detail["activity"] == {
        "trigger": "rolling",
        "onset_seq": seqs[4],
        "trigger_seq": seqs[4],
        "driving_seqs": seqs[3:5],  # the window of three lines ending at the trigger, minus the human-like one
    }
    assert detail["score"]["a_ref"] == 4.0


def test_a_session_that_never_alerts_has_no_activity_and_the_score_has_its_margin(
    authapp: AuthApp, world: World
) -> None:
    client = analyst(authapp)
    pk, _ = agent_run(Seed(authapp), world, [-6, -6, -6, -6])
    assert client.get(f"{SESSIONS}/{pk}").json()["activity"] is None
    assert client.get(f"{SESSIONS}/{world.empty}").json()["activity"] is None
    authapp.q("UPDATE session_scores SET rolling_max = 3.0 WHERE session_pk = :p", p=pk)
    score = client.get(f"{SESSIONS}/{pk}").json()["score"]
    assert score["margin"] == pytest.approx(0.5)  # (3 - T_R 2) / (A_ref 4 - T_R 2)
    authapp.q("UPDATE session_scores SET rolling_max = NULL WHERE session_pk = :p", p=pk)
    assert client.get(f"{SESSIONS}/{pk}").json()["score"]["margin"] is None
    listed = {s["id"]: s for s in client.get(SESSIONS, params={"host": world.host}).json()["items"]}
    assert listed[world.agent]["score"]["margin"] == pytest.approx((5.3333 - 2.0) / 2.0)


def test_activity_needs_the_calibration_the_score_was_computed_with(authapp: AuthApp, world: World) -> None:
    pk, _ = agent_run(Seed(authapp), world, [6, 6, 6, 6])
    client = analyst(authapp)
    assert client.get(f"{SESSIONS}/{pk}").json()["activity"]["trigger_seq"] == 1
    authapp.q("UPDATE session_scores SET calibration_hash = NULL WHERE session_pk = :p", p=pk)
    assert client.get(f"{SESSIONS}/{pk}").json()["activity"] is None


def test_the_strip_has_a_band_and_the_trace_per_command_and_never_text(authapp: AuthApp, world: World) -> None:
    client = analyst(authapp)
    body = client.get(f"{SESSIONS}/{world.agent}/strip").json()
    assert set(body) == {"items", "truncated"} and body["truncated"] is False
    bands = {i["seq"]: i["band"] for i in body["items"]}
    # exec (seq 2) is left out; nested, quarantined and pending lines are not scored
    assert bands == {
        0: "unlikely",
        1: "very_likely",
        3: "not_scored",
        4: "very_likely",
        5: "not_scored",
        6: "not_scored",
    }
    assert body["items"][0]["trace"] == {"n_kept": 1, "rolling": -5.0, "cusum": 0.0}
    for item in body["items"]:
        assert set(item) == {"seq", "band", "trace"}
    assert "ls -la" not in json.dumps(body) and UNTRUSTED not in json.dumps(body)

    pk, seqs = agent_run(Seed(authapp), world, [1.0, 8.0])  # 0.73 sits between the balanced and alert thresholds
    mid = client.get(f"{SESSIONS}/{pk}/strip").json()["items"]
    assert [(i["seq"], i["band"]) for i in mid] == [(seqs[0], "unclear"), (seqs[1], "very_likely")]
    assert client.get(f"{SESSIONS}/{world.empty}/strip").json() == {"items": [], "truncated": False}
    assert client.get(f"{SESSIONS}/999999999/strip").status_code == 404
    assert client.get(f"{SESSIONS}/abc/strip").status_code == 422


def test_the_strip_without_a_release_has_only_unscored_commands(authapp: AuthApp, world: World) -> None:
    authapp.q("DELETE FROM active_release")
    items = analyst(authapp).get(f"{SESSIONS}/{world.agent}/strip").json()["items"]
    assert {i["band"] for i in items} == {"not_scored"}


def test_events_filter_by_seq_and_kind_and_page(authapp: AuthApp, world: World) -> None:
    client = analyst(authapp)
    path = f"{SESSIONS}/{world.agent}/events"
    assert [e["seq"] for e in client.get(path, params={"after_seq": 3}).json()["items"]] == [4, 5, 6]
    assert [e["seq"] for e in client.get(path, params={"kind": "exec"}).json()["items"]] == [2]
    kinds = client.get(path, params=[("kind", "shell_c"), ("kind", "exec")]).json()["items"]
    assert [e["seq"] for e in kinds] == [1, 2, 3]
    walked, after = [], -1
    while after is not None:
        page = client.get(path, params={"after_seq": after, "limit": 3}).json()
        walked += [e["seq"] for e in page["items"]]
        after = page["next_after_seq"]
    assert walked == [0, 1, 2, 3, 4, 5, 6]
    for bad in ({"kind": "other"}, {"after_seq": -2}, {"limit": 0}, {"limit": 501}):
        assert client.get(path, params=bad).status_code == 422, bad
    assert client.get(f"{SESSIONS}/{world.empty}/events").json()["items"] == []
    assert client.get(f"{SESSIONS}/999999999/events").status_code == 404
    assert client.get(f"{SESSIONS}/999999999").status_code == 404
    assert client.get(f"{SESSIONS}/abc").status_code == 422


def test_untrusted_text_comes_back_verbatim(authapp: AuthApp, world: World) -> None:
    client = analyst(authapp)
    events = client.get(f"{SESSIONS}/{world.agent}/events").json()["items"]
    assert [e["text"] for e in events if e["seq"] == 4] == [UNTRUSTED]
    assert [e["text"] for e in events if e["seq"] == 1] == [WRAPPED]
    page = client.get(SESSIONS, params={"host": world.host}).json()
    assert page["items"][0]["host"]["name"].startswith("<b>lab</b>-")
    assert client.get(f"{SESSIONS}/{world.agent}/events").headers["content-type"].startswith("application/json")


def test_capture_context_stays_out_of_everything_but_the_labelled_heuristic(authapp: AuthApp, world: World) -> None:
    client = analyst(authapp)
    responses = [
        client.get(SESSIONS, params={"host": world.host}),
        client.get(f"{SESSIONS}/{world.agent}"),
        client.get(f"{SESSIONS}/{world.agent}/events"),
        client.get(ALERTS),
        client.get(f"{ALERTS}/{world.alerts['agent']}"),
        client.get(f"{HOSTS}/{world.host}"),
    ]
    for response in responses:
        assert response.status_code == 200
        text = response.text
        assert "ctxcanary" not in text and not re.search(
            r"(?<![\w-])4242(?![\w-])", text
        )  # cwd, argv and pid never leave the context tables
        stripped = json.dumps(without(response.json(), "heuristic"))
        assert "parentcanary" not in stripped and "has_tty" not in stripped and "anchor_comm" not in stripped
        assert "is_shell" not in text and "cause_seq" not in text
    detail = responses[1].json()["heuristic"]
    assert detail["parent_comms"] == ["parentcanary"] and detail["anchor_comm"] == "node"


def test_the_fake_scorer_and_a_missing_calibration_are_tolerated(authapp: AuthApp, world: World) -> None:
    seed = Seed(authapp)
    client = analyst(authapp)

    seed.activate(calibration=None)
    status = client.get(MODEL).json()
    assert status["release"]["calibration"] is None and status["alerts_enabled"] is False
    events = client.get(f"{SESSIONS}/{world.agent}/events").json()
    assert events["command_thresholds"] == {"alert": 0.9964, "balanced": 0.0454}
    assert events["items"][0]["pieces"] == []  # nothing was scored under this release
    assert client.get(SESSIONS, params={"host": world.host}).status_code == 200

    authapp.q("DELETE FROM active_release")
    authapp.q("DELETE FROM worker_heartbeats")
    authapp.q(
        "INSERT INTO worker_heartbeats (worker_id, started_at, beat_at, release_tag, runtime, model_loaded)"
        " VALUES ('read-test-fake', now(), now(), :t, 'cpu-fp32', true)",
        t=FAKE_TAG,
    )
    fake = client.get(MODEL).json()
    release = fake["release"]
    assert (release["tag"], release["fake"], release["registered"]) == (FAKE_TAG, True, False)
    assert release["thresholds"] is None and release["calibration"] is None
    assert fake["alerts_enabled"] is False and fake["worker"]["status"] == "ok"
    sessions = client.get(f"{SESSIONS}/{world.agent}")
    assert sessions.status_code == 200 and sessions.json()["score"] is None
    event_page = client.get(f"{SESSIONS}/{world.agent}/events").json()
    assert all(e["verdict"] is None for e in event_page["items"])

    authapp.q("DELETE FROM worker_heartbeats")
    nothing = client.get(MODEL).json()
    assert nothing["release"] is None and nothing["worker"]["status"] == "none"
    assert client.get(SESSIONS, params={"host": world.host}).json()["release"] is None
    assert client.get(f"{MODEL}/releases").status_code == 200


def test_the_model_view_shows_release_calibration_queue_and_the_heartbeat(authapp: AuthApp, world: World) -> None:
    client = analyst(authapp)
    authapp.q("DELETE FROM worker_heartbeats")
    authapp.q(
        "INSERT INTO worker_heartbeats (worker_id, started_at, beat_at, release_tag, runtime, model_loaded)"
        " VALUES ('read-test-a', now(), now() - interval '5 seconds', :t, 'cpu-fp32', true),"
        " ('read-test-b', now(), now() - interval '500 seconds', :t, 'cpu-fp32', true)",
        t=world.release.tag,
    )
    key = f"read-{secrets.token_hex(4)}"
    authapp.q(
        "INSERT INTO jobs (kind, key, run_after) VALUES ('score_session', :k, now() - interval '30 seconds')", k=key
    )
    try:
        body = client.get(MODEL).json()
        release = body["release"]
        assert (release["tag"], release["runtime"], release["fake"], release["registered"]) == (
            world.release.tag,
            "cpu-fp32",
            False,
            True,
        )
        assert release["unwrap_version"] == "unwrap-abc" and release["thresholds"]["windows"]["alert"] == 0.9
        calibration = release["calibration"]
        assert calibration["calibration_hash"] == world.release.calibration_hash
        assert (calibration["rolling_threshold"], calibration["cusum_threshold"], calibration["kappa"]) == (
            2.0,
            6.0,
            0.5,
        )
        assert (calibration["fa_count"], calibration["fa_n"], calibration["fa_upper95"]) == (1, 200, 0.02)
        assert calibration["provisional"] is True and calibration["a_ref"] == 4.0
        assert body["alerts_enabled"] is True
        assert body["queue"]["queued"] >= 1 and body["queue"]["oldest_queued_age_s"] >= 30
        worker = body["worker"]
        assert (worker["status"], worker["workers"], worker["model_loaded"], worker["matches_release"]) == (
            "ok",
            2,
            True,
            True,
        )
        assert 4 <= worker["heartbeat_age_s"] < 60  # the newest beat
        authapp.q("UPDATE worker_heartbeats SET beat_at = now() - interval '120 seconds'")
        assert client.get(MODEL).json()["worker"]["status"] == "stale"
        authapp.q("UPDATE worker_heartbeats SET release_tag = 'something-else'")
        assert client.get(MODEL).json()["worker"]["matches_release"] is False
    finally:
        authapp.q("DELETE FROM jobs WHERE key = :k", k=key)


def test_the_release_list_marks_the_active_one_with_its_calibrations(authapp: AuthApp, world: World) -> None:
    items = analyst(authapp).get(f"{MODEL}/releases").json()["items"]
    mine = next(r for r in items if r["tag"] == world.release.tag)
    assert mine["active"] is True and mine["active_calibration_hash"] == world.release.calibration_hash
    assert [c["calibration_hash"] for c in mine["calibrations"]] == [world.release.calibration_hash]
    assert mine["scrubber_version"] and mine["sha256"] == "0" * 64 and mine["thresholds"]["commands"]["alert"] == 0.9964
    assert all(r["active"] is False for r in items if r["tag"] != world.release.tag)


def test_hosts_show_derived_health_and_what_the_screen_needs(authapp: AuthApp, world: World) -> None:
    client = analyst(authapp)
    seed = Seed(authapp)
    lossy = seed.host(capture_stats={"lost": 3, "dropped": 1}, clock_skew_s=500.0)
    pending = seed.host(status="pending", seen=None)

    healthy = client.get(f"{HOSTS}/{world.host}").json()
    assert healthy["health"] == {"status": "healthy", "conditions": []}
    assert (healthy["n_sessions"], healthy["open_alerts"]) == (5, 3)  # the two `new` and the `triaged`
    assert healthy["last_session_at"] is not None

    silent = client.get(f"{HOSTS}/{world.other_host}").json()
    assert silent["health"]["status"] == "silent" and silent["health"]["conditions"][0]["code"] == "silent"
    assert (silent["n_sessions"], silent["open_alerts"]) == (1, 1)

    warning = client.get(f"{HOSTS}/{lossy}").json()["health"]
    assert warning["status"] == "warning"
    assert {c["code"] for c in warning["conditions"]} == {"capture_loss", "clock_skew"}
    assert client.get(f"{HOSTS}/{pending}").json()["health"] == {"status": "pending", "conditions": []}

    authapp.q("UPDATE hosts SET scrubber_version = 'other-9' WHERE id = :h", h=world.host)
    mismatch = client.get(f"{HOSTS}/{world.host}").json()["health"]
    assert [c["code"] for c in mismatch["conditions"]] == ["scrubber_mismatch"]


def test_the_trace_uses_the_window_and_drift_of_the_policy_the_session_was_scored_under(
    authapp: AuthApp, world: World
) -> None:
    """The calibration's k is 3: with a policy of k 2 the line is the statistic the alert fired on."""
    seed, client = Seed(authapp), analyst(authapp)
    pk, seqs = agent_run(seed, world, [-6.0, -6.0, 6.0, 6.0])
    last = seqs[-1]

    def rolling() -> tuple[float, float]:
        strip = {i["seq"]: i["trace"] for i in client.get(f"{SESSIONS}/{pk}/strip").json()["items"]}
        events = {i["seq"]: i["trace"] for i in client.get(f"{SESSIONS}/{pk}/events").json()["items"]}
        assert strip[last] == events[last]
        return strip[last]["rolling"], strip[last]["cusum"]

    assert rolling() == (pytest.approx(2.0), pytest.approx(11.0))  # k 3, kappa 0.5: (-6 + 6 + 6) / 3
    policy_id = authapp.q(
        'INSERT INTO policies (version, kind, preset, "values", base_calibration_hash, policy_hash, note)'
        " VALUES (:v, 'advanced', NULL, CAST(:j AS jsonb), :c, :h, 'trace') RETURNING id",
        v=700_000 + secrets.randbelow(100_000),
        j=json.dumps({"k": 2, "kappa": 2.0}),
        c=world.release.calibration_hash,
        h=secrets.token_hex(32),
    )[0].id
    authapp.q("UPDATE session_scores SET policy_id = :p WHERE session_pk = :s", p=policy_id, s=pk)
    assert rolling() == (pytest.approx(6.0), pytest.approx(8.0))  # k 2, kappa 2: S = 0, 0, 4, 8


def test_a_nest_in_another_session_is_not_named_by_its_seq(authapp: AuthApp, world: World) -> None:
    seed, client = Seed(authapp), analyst(authapp)
    pk, seqs = agent_run(seed, world, [1.0])
    foreign = seed.event(world.agent, 90, "shell_c", "outer in another session")
    mine = seed.event(pk, 50, "shell_c", "inner", nested_in=foreign)
    local = seed.event(pk, 51, "shell_c", "inner of a command of this session", nested_in=mine)
    items = {i["seq"]: i for i in client.get(f"{SESSIONS}/{pk}/events").json()["items"]}
    assert (items[50]["nested_in_seq"], items[50]["scoring"], items[50]["reason"]) == (
        None,
        "not_scored",
        "nested_unit",
    )
    assert (items[51]["nested_in_seq"], items[51]["reason"]) == (50, "nested_unit")
    assert seqs == [0] and local and items[0]["nested_in_seq"] is None
