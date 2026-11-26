"""`GET /api/v1/overview`: counts, detection status, session bands, the daily trend and the attention list."""

import secrets
from datetime import UTC, datetime, time, timedelta
from typing import Any

import pytest
from sqlalchemy import create_engine

from rogue_server import likelihood
from rogue_server.api.overview import store as overview_store
from rogue_server.api.sessions import store as sessions_store

from .auth_util import AuthApp
from .read_util import CALIBRATION, HOSTS, Release, Seed, pages

OVERVIEW = "/api/v1/overview"
POLICY_CALIBRATION = CALIBRATION | {"clip": 8.0}  # the fields a policy is built on
TODAY = datetime.now(UTC).date()


def noon(days_ago: int) -> datetime:
    return datetime.combine(TODAY - timedelta(days=days_ago), time(12), tzinfo=UTC)


@pytest.fixture
def slate(authapp: AuthApp) -> Seed:
    """Alerts, hosts, jobs and heartbeats of the other tests removed, so the aggregates are exact."""
    for table in ("alerts", "hosts", "jobs", "worker_heartbeats"):
        authapp.q(f"DELETE FROM {table}")
    return Seed(authapp)


def get(authapp: AuthApp, **params: Any) -> dict:
    response = authapp.signed_in("analyst")[0].get(OVERVIEW, params=params)
    assert response.status_code == 200, response.text
    return response.json()


def scored_session(seed: Seed, host: str, release: Release, days_ago: int, **score: Any) -> int:
    pk = seed.session(host, last=noon(days_ago), started=noon(days_ago))
    if score:
        seed.session_score(pk, release.tag, release.calibration_hash, **score)
    return pk


def beat(authapp: AuthApp, tag: str, *, age_s: int = 5) -> None:
    authapp.q(
        "INSERT INTO worker_heartbeats (worker_id, started_at, beat_at, release_tag, runtime, model_loaded)"
        " VALUES ('read-test-ov', now(), now() - make_interval(secs => :a), :t, 'cpu-fp32', true)",
        a=age_s,
        t=tag,
    )


@pytest.mark.parametrize("path", [OVERVIEW, f"{OVERVIEW}?days=7"])
def test_the_overview_needs_an_analyst_session(authapp: AuthApp, path: str) -> None:
    assert authapp.new_client().get(path).status_code == 401
    bearer = authapp.app.enrolled()[1]
    assert authapp.new_client().get(path, headers={"Authorization": f"Bearer {bearer}"}).status_code == 401
    assert authapp.signed_in("analyst", must_change=True)[0].get(path).status_code == 403
    assert authapp.signed_in("analyst")[0].get(path).status_code == 200


@pytest.mark.parametrize("days", [0, 91, -1, "x"])
def test_days_is_bounded(authapp: AuthApp, days: int | str) -> None:
    assert authapp.signed_in("analyst")[0].get(OVERVIEW, params={"days": days}).status_code == 422


def test_sessions_are_bucketed_by_band_and_window(authapp: AuthApp, slate: Seed) -> None:
    release = slate.activate()  # T_R 2, h 6, A_ref 4, n_min 2
    host = slate.host()
    scored_session(slate, host, release, 0, n_kept=5, rolling_max=4.0, cusum_max=1.0)  # very likely
    scored_session(slate, host, release, 1, n_kept=5, rolling_max=2.5, cusum_max=1.0)  # likely
    scored_session(slate, host, release, 2, n_kept=5, rolling_max=2.1, cusum_max=1.0)  # unclear
    scored_session(slate, host, release, 2, n_kept=5, rolling_max=1.0, cusum_max=7.0)  # unclear (CUSUM only)
    scored_session(slate, host, release, 3, n_kept=5, rolling_max=1.0, cusum_max=1.0)  # human-like
    scored_session(slate, host, release, 3, n_kept=1, rolling_max=9.0, cusum_max=9.0)  # under n_min
    scored_session(slate, host, release, 4)  # not scored yet
    scored_session(slate, host, release, 10, n_kept=5, rolling_max=1.0, cusum_max=1.0)  # human-like, 30 d only
    scored_session(slate, host, release, 29, n_kept=5, rolling_max=3.5, cusum_max=1.0)  # AI-like, 30 d only
    scored_session(slate, host, release, 31, n_kept=5, rolling_max=3.5, cusum_max=1.0)  # outside both

    body = get(authapp)
    assert body["sessions"]["last_7d"] == {"ai_like": 2, "unclear": 2, "human_like": 1, "too_short": 2}
    assert body["sessions"]["last_30d"] == {"ai_like": 3, "unclear": 2, "human_like": 2, "too_short": 2}
    assert body["likelihood"] == {
        "ai_like_margin": likelihood.AI_LIKE_MARGIN,
        "very_likely_margin": likelihood.VERY_LIKELY_MARGIN,
    }


def test_the_session_list_filters_by_the_overview_band(
    authapp: AuthApp, slate: Seed, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("rogue_server.api.sessions.store.BAND_BATCH", 2)  # several keyset batches
    release = slate.activate()
    host = slate.host()
    expected: dict[str, set[int]] = {"ai_like": set(), "unclear": set(), "human_like": set(), "too_short": set()}
    cases = [
        ("ai_like", dict(n_kept=5, rolling_max=4.0, cusum_max=1.0)),
        ("human_like", dict(n_kept=5, rolling_max=1.0, cusum_max=1.0)),
        ("too_short", dict(n_kept=1, rolling_max=9.0, cusum_max=9.0)),
        ("unclear", dict(n_kept=5, rolling_max=2.1, cusum_max=1.0)),
        ("ai_like", dict(n_kept=5, rolling_max=2.5, cusum_max=1.0)),
        ("too_short", {}),
        ("human_like", dict(n_kept=5, rolling_max=1.5, cusum_max=1.0)),
        ("ai_like", dict(n_kept=5, rolling_max=3.0, cusum_max=1.0)),
    ]
    for hours, (name, score) in enumerate(cases):
        pk = slate.session(host, last=noon(0) - timedelta(hours=hours), started=noon(0) - timedelta(hours=hours))
        if score:
            slate.session_score(pk, release.tag, release.calibration_hash, **score)
        expected[name].add(pk)
    client = authapp.signed_in("analyst")[0]
    for name, ids in expected.items():
        for limit in (1, 2, 50):
            got = pages(client, "/api/v1/sessions", {"host": host, "band": name, "limit": limit})
            assert [s["id"] for s in got] == sorted(ids), (name, limit)  # older hours have later ids
    assert client.get("/api/v1/sessions", params={"band": "robot"}).status_code == 422


def seed_scan(slate: Seed, release: Release, host: str, humans: int) -> int:
    """The oldest session is AI-like, the `humans` newer ones are not; returns the AI-like one."""
    ai = slate.session(host, last=noon(1), started=noon(1))
    slate.session_score(ai, release.tag, release.calibration_hash, n_kept=5, rolling_max=4.0, cusum_max=1.0)
    for hours in range(humans):
        pk = slate.session(host, last=noon(0) - timedelta(hours=hours), started=noon(0) - timedelta(hours=hours))
        slate.session_score(pk, release.tag, release.calibration_hash, n_kept=5, rolling_max=1.0, cusum_max=1.0)
    return ai


def test_a_band_filter_stops_at_the_scan_cap_and_the_cursor_continues_the_scan(
    authapp: AuthApp, slate: Seed, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sessions_store, "BAND_BATCH", 2)
    monkeypatch.setattr(sessions_store, "BAND_MAX_BATCHES", 2)
    release = slate.activate()
    host = slate.host()
    ai = seed_scan(slate, release, host, humans=7)
    client = authapp.signed_in("analyst")[0]
    params = {"host": host, "band": "ai_like", "limit": 5}

    first = client.get("/api/v1/sessions", params=params).json()
    assert (first["items"], first["scan_truncated"]) == ([], True)  # 4 of 8 sessions looked at
    assert first["next_cursor"] is not None
    second = client.get("/api/v1/sessions", params=params | {"cursor": first["next_cursor"]}).json()
    # 4 more, the last of them the AI-like one; the cap ended the scan, so the end is not known yet
    assert ([s["id"] for s in second["items"]], second["scan_truncated"]) == ([ai], True)
    third = client.get("/api/v1/sessions", params=params | {"cursor": second["next_cursor"]}).json()
    assert (third["items"], third["next_cursor"], third["scan_truncated"]) == ([], None, False)
    plain = client.get("/api/v1/sessions", params={"host": host, "limit": 3}).json()
    assert plain["scan_truncated"] is False


def test_a_band_filter_that_finishes_inside_the_cap_is_not_truncated(
    authapp: AuthApp, slate: Seed, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sessions_store, "BAND_BATCH", 2)
    monkeypatch.setattr(sessions_store, "BAND_MAX_BATCHES", 2)
    release = slate.activate()
    host = slate.host()
    ai = seed_scan(slate, release, host, humans=2)  # 3 sessions: a full batch, then a short one
    body = authapp.signed_in("analyst")[0].get("/api/v1/sessions", params={"host": host, "band": "ai_like"}).json()
    assert ([s["id"] for s in body["items"]], body["next_cursor"], body["scan_truncated"]) == ([ai], None, False)


def test_a_slow_band_scan_ends_at_the_statement_timeout_with_a_cursor(
    authapp: AuthApp, slate: Seed, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sessions_store, "BAND_BATCH", 2)
    monkeypatch.setattr(sessions_store, "STATEMENT_TIMEOUT_MS", 150)
    monkeypatch.setattr(
        sessions_store,
        "COLUMNS",
        sessions_store.COLUMNS + ", CASE WHEN s.uid = 4242 THEN pg_sleep(0.5)::text END AS nap",
    )
    release = slate.activate()
    host = slate.host()
    seed_scan(slate, release, host, humans=5)
    older = noon(0) - timedelta(hours=1)
    slate.q("UPDATE sessions SET uid = 4242 WHERE host_id = :h AND last_event_at < :t", h=host, t=older)
    response = authapp.signed_in("analyst")[0].get("/api/v1/sessions", params={"host": host, "band": "ai_like"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["items"], body["scan_truncated"]) == ([], True)
    assert body["next_cursor"] is not None


def test_the_latest_score_under_the_active_release_wins_and_other_releases_do_not_count(
    authapp: AuthApp, slate: Seed
) -> None:
    release = slate.activate()
    host = slate.host()
    pk = scored_session(slate, host, release, 0, n_kept=5, rolling_max=1.0, cusum_max=0.0)
    slate.session_score(pk, "an-older-release", None, n_kept=5, rolling_max=9.0, cusum_max=9.0)
    assert get(authapp)["sessions"]["last_7d"]["human_like"] == 1
    slate.activate(calibration=None)  # nothing to judge against
    body = get(authapp)
    assert body["sessions"]["last_7d"] == {"ai_like": 0, "unclear": 0, "human_like": 0, "too_short": 1}
    assert body["detection"]["alerts_enabled"] is False


def test_the_trend_has_one_row_per_day_with_alerts_opened(authapp: AuthApp, slate: Seed) -> None:
    release = slate.activate()
    host = slate.host()
    today = [scored_session(slate, host, release, 0, n_kept=5, rolling_max=4.0, cusum_max=1.0) for _ in range(2)]
    scored_session(slate, host, release, 0, n_kept=5, rolling_max=1.0, cusum_max=1.0)
    older = [scored_session(slate, host, release, 3, n_kept=5, rolling_max=2.1, cusum_max=1.0) for _ in range(2)]
    slate.alert(today[0], "high", opened=noon(0))
    slate.alert(today[1], "low", opened=noon(0))
    slate.alert(older[0], "medium", opened=noon(3))
    slate.alert(older[1], "medium", opened=noon(40))

    body = get(authapp, days=5)
    trend = body["trend"]
    assert [row["date"] for row in trend] == [(TODAY - timedelta(days=n)).isoformat() for n in range(4, -1, -1)]
    by_date = {row["date"]: row for row in trend}
    assert by_date[TODAY.isoformat()] == {
        "date": TODAY.isoformat(),
        "ai_like": 2,
        "unclear": 0,
        "human_like": 1,
        "too_short": 0,
        "alerts_opened": 2,
    }
    three = by_date[(TODAY - timedelta(days=3)).isoformat()]
    assert (three["unclear"], three["alerts_opened"]) == (2, 1)
    assert sum(r["alerts_opened"] for r in trend) == 3  # the alert from 40 days ago is outside
    assert len(get(authapp)["trend"]) == 14
    longest = get(authapp, days=90)["trend"]
    assert len(longest) == 90 and sum(r["alerts_opened"] for r in longest) == 4
    # the totals stay 7 and 30 days whatever `days` is
    assert get(authapp, days=1)["sessions"]["last_7d"] == get(authapp, days=90)["sessions"]["last_7d"]
    assert len(get(authapp, days=1)["trend"]) == 1


def test_open_alerts_count_by_severity_and_status(authapp: AuthApp, slate: Seed) -> None:
    host = slate.host()
    for severity, status in [("high", "new"), ("high", "triaged"), ("low", "new"), ("medium", "closed")]:
        slate.alert(slate.session(host, last=noon(0)), severity, status)
    counts = get(authapp)["alerts"]
    assert counts["total"] == 3
    assert counts["severity"] == {"info": 0, "low": 1, "medium": 0, "high": 2}
    assert counts["status"] == {"new": 2, "triaged": 1}


def test_host_counts_follow_the_hosts_page_and_test_hosts_are_opt_in(authapp: AuthApp, slate: Seed) -> None:
    slate.activate()
    slate.host()  # healthy
    slate.host(capture_stats={"lost": 2})  # warning: still reporting
    slate.host(seen=noon(2))  # silent
    slate.host(seen=None)  # never reported: silent
    slate.host(status="pending", seen=None)
    slate.host(status="disabled")
    replay = slate.host()
    slate.q("UPDATE hosts SET kind = 'replay' WHERE id = :h", h=replay)

    body = get(authapp)
    assert body["hosts"] == {"total": 6, "reporting": 2, "silent": 2, "pending": 1, "disabled": 1, "test": 1}
    with_test = get(authapp, include_test="true")
    assert with_test["include_test"] is True
    assert with_test["hosts"] == {"total": 7, "reporting": 2, "silent": 2, "pending": 1, "disabled": 1, "test": 1}

    client = authapp.signed_in("analyst")[0]
    states = [h["state"] for h in pages(client, HOSTS, {})]
    assert states.count("silent") == body["hosts"]["silent"]
    assert states.count("not_enrolled") + states.count("revoked") == body["hosts"]["pending"]
    assert states.count("disabled") == body["hosts"]["disabled"]
    assert states.count("healthy") + states.count("warning") == body["hosts"]["reporting"]
    assert states.count("test") == body["hosts"]["test"] == with_test["hosts"]["test"]


def test_replay_sessions_and_alerts_are_left_out_unless_asked_for(authapp: AuthApp, slate: Seed) -> None:
    release = slate.activate()
    beat(authapp, release.tag)
    replay = slate.host()
    slate.q("UPDATE hosts SET kind = 'replay' WHERE id = :h", h=replay)
    pk = scored_session(slate, replay, release, 0, n_kept=5, rolling_max=4.0, cusum_max=1.0)
    slate.alert(pk, "high", opened=noon(0))

    plain = get(authapp)
    assert plain["alerts"]["total"] == 0 and plain["sessions"]["last_7d"]["ai_like"] == 0
    assert plain["trend"][-1]["alerts_opened"] == 0 and plain["attention"] == []
    shown = get(authapp, include_test="true")
    assert shown["alerts"]["total"] == 1 and shown["sessions"]["last_7d"]["ai_like"] == 1
    assert shown["trend"][-1]["alerts_opened"] == 1 and [a["type"] for a in shown["attention"]] == ["alert"]


def test_building_the_overview_needs_one_connection_only(authapp: AuthApp, slate: Seed) -> None:
    """The detection status used to open a second connection while the build held the first: with a pool of one it
    waited for itself."""
    slate.activate(calibration=POLICY_CALIBRATION)
    tight = create_engine(authapp.app.api.url, pool_size=1, max_overflow=0, pool_timeout=2)
    try:
        built = overview_store._build(tight, 7, False)
    finally:
        tight.dispose()
    assert built.overview.detection.worker == "none"


def test_detection_status_covers_none_running_and_stalled(authapp: AuthApp, slate: Seed) -> None:
    release = slate.activate(calibration=POLICY_CALIBRATION)
    none = get(authapp)["detection"]
    assert (none["worker"], none["reason"], none["heartbeat_age_s"]) == ("none", "no_worker", None)
    assert none["model"] == {"tag": release.tag, "runtime": "cpu-fp32", "provisional": True, "fake": False}
    assert none["policy"] == {"name": "Balanced", "version": None, "kind": "preset"}
    assert none["alerts_enabled"] is True

    beat(authapp, release.tag)
    running = get(authapp)["detection"]
    assert (running["worker"], running["reason"]) == ("running", None)
    assert running["queue_backlog"] == 0 and running["oldest_queued_age_s"] is None

    authapp.q("INSERT INTO jobs (kind, key, run_after) VALUES ('score_session', 'ov-1', now() - interval '30 seconds')")
    authapp.q("INSERT INTO jobs (kind, key, state) VALUES ('score_session', 'ov-2', 'failed')")
    busy = get(authapp)["detection"]
    assert (busy["worker"], busy["queue_backlog"], busy["failed_jobs"]) == ("running", 1, 1)

    authapp.q("UPDATE jobs SET run_after = now() - interval '10 minutes' WHERE key = 'ov-1'")
    stuck = get(authapp)["detection"]
    assert (stuck["worker"], stuck["reason"]) == ("stalled", "queue_stuck")

    authapp.q("DELETE FROM jobs")
    authapp.q("UPDATE worker_heartbeats SET beat_at = now() - interval '5 minutes'")
    stale = get(authapp)["detection"]
    assert (stale["worker"], stale["reason"]) == ("stalled", "heartbeat_stale")
    assert stale["heartbeat_age_s"] >= 300


def test_attention_lists_new_high_and_medium_alerts_silent_hosts_and_a_stalled_worker(
    authapp: AuthApp, slate: Seed
) -> None:
    slate.activate()
    healthy = slate.host(name="web-1")
    gone = slate.host(name="db-1", seen=noon(1))
    never = slate.host(name="new-1", seen=None)
    now = datetime.now(UTC)
    high = slate.alert(slate.session(healthy, last=now), "high", opened=now - timedelta(hours=2))
    medium = slate.alert(slate.session(healthy, last=now), "medium", opened=now - timedelta(minutes=1))
    slate.alert(slate.session(healthy, last=now), "low", opened=now)  # not high or medium
    slate.alert(slate.session(healthy, last=now), "high", "triaged", opened=now)  # not new

    body = get(authapp)
    items = body["attention"]
    assert [(i["type"], i["id"]) for i in items] == [
        ("worker", None),
        ("alert", high),
        ("alert", medium),
        ("host", gone),
        ("host", never),
    ]
    worker, first = items[0], items[1]
    assert worker["title"] == "Detection is not running" and worker["severity"] is None
    assert first["title"] == "Possible AI agent on web-1" and first["severity"] == "high"
    assert first["at"] is not None and items[3]["title"] == "db-1 stopped reporting"
    assert items[4]["title"] == "new-1 has not reported yet" and items[4]["at"] is not None


def test_attention_starts_with_the_callers_open_alerts(authapp: AuthApp, slate: Seed) -> None:
    release = slate.activate()
    beat(authapp, release.tag)
    host = slate.host(name="web-1")
    now = datetime.now(UTC)
    new_high = slate.alert(slate.session(host, last=now), "high", opened=now)
    mine_low = slate.alert(slate.session(host, last=now), "low", "triaged", opened=now - timedelta(hours=1))
    mine_high = slate.alert(slate.session(host, last=now), "high", opened=now - timedelta(hours=2))
    closed = slate.alert(slate.session(host, last=now), "high", "closed", opened=now)
    theirs = slate.alert(slate.session(host, last=now), "low", opened=now)
    client, _, email = authapp.signed_in("analyst")
    other = authapp.user("analyst")[0]
    for alert, who in ((mine_low, email), (mine_high, email), (closed, email), (theirs, other)):
        authapp.q(
            "UPDATE alerts SET assignee_id = (SELECT id FROM users WHERE email = :e) WHERE id = :a", e=who, a=alert
        )

    items = client.get(OVERVIEW).json()["attention"]
    assert [(i["id"], i["assigned_to_you"]) for i in items] == [(mine_high, True), (mine_low, True), (new_high, False)]
    assert items[0]["title"] == "Assigned to you: Possible AI agent on web-1" and items[0]["severity"] == "high"
    assert items[2]["title"] == "Possible AI agent on web-1"
    others = get(authapp)["attention"]  # another analyst: the new high alerts, none assigned to them
    assert [(i["id"], i["assigned_to_you"]) for i in others] == [(new_high, False), (mine_high, False)]


def test_attention_is_capped_and_keeps_room_for_silent_hosts(authapp: AuthApp, slate: Seed) -> None:
    release = slate.activate()
    beat(authapp, release.tag)
    healthy = slate.host()
    for _ in range(3):
        slate.host(seen=noon(1))
    for n in range(8):
        slate.alert(slate.session(healthy, last=noon(0)), "high", opened=noon(0) - timedelta(minutes=n))

    items = get(authapp)["attention"]
    assert [i["type"] for i in items] == ["alert", "alert", "alert", "host", "host"]
    assert get(authapp)["hosts"]["silent"] == 3


def test_nothing_needs_attention_on_a_quiet_system(authapp: AuthApp, slate: Seed) -> None:
    release = slate.activate()
    beat(authapp, release.tag)
    slate.host()
    body = get(authapp)
    assert body["attention"] == [] and body["detection"]["worker"] == "running"
    assert body["alerts"]["total"] == 0


def test_a_session_is_judged_against_the_policy_it_was_scored_under(authapp: AuthApp, slate: Seed) -> None:
    release = slate.activate(calibration=POLICY_CALIBRATION)
    host = slate.host()
    pk = scored_session(slate, host, release, 0)
    policy = slate.q(
        'INSERT INTO policies (group_id, version, kind, preset, "values", base_calibration_hash, policy_hash, note)'
        " VALUES (gen_random_uuid(), 1, 'advanced', NULL, CAST(:v AS jsonb), :c, :h, 'stricter') RETURNING id",
        v='{"T_R": 3.0, "h": 6.0, "n_min": 2}',
        c=release.calibration_hash,
        h=secrets.token_hex(32),
    )[0].id
    slate.q(
        "INSERT INTO session_scores (session_pk, model_tag, runtime, calibration_hash, n_kept, rolling_max,"
        " cusum_max, policy_id) VALUES (:p, :t, 'cpu-fp32', :c, 5, 2.1, 1.0, :pol)",
        p=pk,
        t=release.tag,
        c=release.calibration_hash,
        pol=policy,
    )
    assert get(authapp)["sessions"]["last_7d"] == {"ai_like": 0, "unclear": 0, "human_like": 1, "too_short": 0}


def test_the_aggregates_are_cached_per_days_and_include_test_but_attention_is_not(
    authapp: AuthApp, slate: Seed, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(overview_store, "CACHE_SECONDS", 30.0)
    release = slate.activate()
    beat(authapp, release.tag)
    host = slate.host(name="web-1")
    first = get(authapp)
    assert first["hosts"]["total"] == 1 and first["attention"] == []
    slate.host(name="web-2")
    alert = slate.alert(slate.session(host, last=datetime.now(UTC)), "high", opened=datetime.now(UTC))
    cached = get(authapp)
    assert (cached["generated_at"], cached["hosts"]["total"], cached["alerts"]) == (
        first["generated_at"],
        1,
        first["alerts"],
    )
    assert [i["id"] for i in cached["attention"]] == [alert]  # per caller, always fresh
    assert get(authapp, days=7)["hosts"]["total"] == 2  # another key
    assert get(authapp, include_test="true")["hosts"]["total"] == 2  # another key
    monkeypatch.setattr(overview_store, "CACHE_SECONDS", 0.0)
    assert get(authapp)["hosts"]["total"] == 2


def test_a_cached_overview_does_not_carry_one_callers_assignments_to_another(
    authapp: AuthApp, slate: Seed, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(overview_store, "CACHE_SECONDS", 30.0)
    release = slate.activate()
    beat(authapp, release.tag)
    host = slate.host(name="web-1")
    mine = slate.alert(slate.session(host, last=datetime.now(UTC)), "low", "triaged", opened=datetime.now(UTC))
    client, _, email = authapp.signed_in("analyst")
    authapp.q("UPDATE alerts SET assignee_id = (SELECT id FROM users WHERE email = :e) WHERE id = :a", e=email, a=mine)
    assert [i["assigned_to_you"] for i in client.get(OVERVIEW).json()["attention"]] == [True]
    assert get(authapp)["attention"] == []  # another analyst, same cache entry


def test_a_slow_overview_query_is_a_503_with_a_retry_hint(
    authapp: AuthApp, slate: Seed, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = slate.activate()
    scored_session(slate, slate.host(), release, 0, n_kept=5, rolling_max=1.0, cusum_max=1.0)
    monkeypatch.setattr(overview_store, "STATEMENT_TIMEOUT_MS", 100)
    monkeypatch.setattr(
        overview_store, "SESSION_ROWS_SQL", overview_store.SESSION_ROWS_SQL + " AND pg_sleep(1) IS NULL"
    )
    response = authapp.signed_in("analyst")[0].get(OVERVIEW)
    assert (response.status_code, response.json(), response.headers["Retry-After"]) == (
        503,
        {"error": "overview_timeout"},
        "30",
    )
    monkeypatch.undo()
    assert get(authapp)["hosts"]["total"] == 1  # nothing cached from the failure
