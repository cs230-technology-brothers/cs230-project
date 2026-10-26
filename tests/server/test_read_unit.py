"""The read API without a database: the trace statistic, the heuristic, verdicts, cursors and the committed schema."""

import math
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import create_engine

from rogue_server.api import cursor, heuristic, openapi
from rogue_server.api.app import create_app
from rogue_server.api.auth import guard
from rogue_server.api.deps import ApiError
from rogue_server.api.hosts.health import derive
from rogue_server.api.release import Thresholds, calibration_summary, p_ai, score_verdict
from rogue_server.api.trace import trace_points
from rogue_server.settings import Settings

from .test_auth_unit import api_routes

NOW = datetime(2026, 10, 25, 12, 0, tzinfo=UTC)


def test_the_trace_is_the_rolling_mean_and_cusum_after_each_event() -> None:
    pieces = [(0, 2.0), (0, 4.0), (2, -1.0)]  # 4.0 is clipped to 3
    points = trace_points(pieces, [0, 1, 2, 3], k=2, clip=3.0, kappa=1.0)
    assert (points[0].n_kept, points[0].rolling, points[0].cusum) == (2, 2.5, 3.0)
    assert points[1] == points[0]  # an event without a score carries the state forward
    assert (points[2].n_kept, points[2].rolling, points[2].cusum) == (3, 1.0, 1.0)
    assert points[3] == points[2]


def test_the_trace_is_empty_before_the_first_scored_command() -> None:
    points = trace_points([(2, 1.0)], [0, 1, 2], k=10, clip=10.0, kappa=None)
    assert (points[0].n_kept, points[0].rolling, points[0].cusum) == (0, None, None)
    assert points[1] == points[0]
    assert (points[2].n_kept, points[2].rolling, points[2].cusum) == (1, 1.0, None)  # no kappa, no CUSUM


def test_the_trace_only_reports_the_requested_events_but_counts_all_pieces() -> None:
    points = trace_points([(0, 1.0), (1, 3.0), (2, 5.0)], [2], k=2, clip=10.0, kappa=None)
    assert set(points) == {2} and points[2].rolling == 4.0 and points[2].n_kept == 3


def test_the_heuristic_names_the_capture_path_and_stays_quiet_otherwise() -> None:
    quiet = heuristic.heuristic(True, "sshd", {"sshd", "bash"}, {"bash", "git"}, set())
    assert (quiet.flagged, quiet.summary, quiet.no_tty) == (False, None, False)
    flagged = heuristic.heuristic(False, "node", {"node"}, {"bash"}, set())
    assert (flagged.flagged, flagged.summary, flagged.parent_comms) == (True, "no TTY · parent node", ["node"])
    harness = heuristic.heuristic(True, "sshd", {"claude"}, {"bash"}, {"claude"})
    assert harness.flagged and harness.harness_names == ["claude"] and harness.summary == "harness claude"
    assert heuristic.heuristic(None, None, set(), set(), set()).no_tty is None
    assert flagged.kind == "heuristic"


def test_the_verdict_follows_the_library_rule() -> None:
    t = Thresholds(alert=0.9, balanced=0.2)
    assert score_verdict(math.log(0.95 / 0.05), t) == "ai"
    assert score_verdict(math.log(0.5 / 0.5), t) == "lean_ai"
    assert score_verdict(math.log(0.1 / 0.9), t) == "human"
    assert score_verdict(1.0, None) is None
    assert p_ai(-800.0) == pytest.approx(0.0) and p_ai(800.0) == pytest.approx(1.0)


def test_a_calibration_is_read_whatever_spelling_and_garbage_it_holds() -> None:
    now = datetime.now(UTC)
    full = calibration_summary(
        "h1",
        now,
        {"k": 10, "n_min": 5, "L": 10, "κ": 1.5, "T_R": 2.0, "h": 8, "A_ref": 3.0, "α": 0.01}
        | {"fa_count": 1, "fa_n": 300, "fa_upper95": 0.0147, "provisional": False},
    )
    assert (full.k, full.clip, full.kappa, full.rolling_threshold, full.cusum_threshold) == (10, 10.0, 1.5, 2.0, 8.0)
    assert (full.fa_count, full.fa_n, full.fa_upper95, full.provisional) == (1, 300, 0.0147, False)
    junk = calibration_summary("h2", now, {"T_R": "high", "k": 2.5, "provisional": "no", "h": float("inf")})
    assert (junk.rolling_threshold, junk.cusum_threshold, junk.k) == (None, None, None)
    assert junk.provisional is True  # unknown means provisional
    assert calibration_summary("h3", now, None).rolling_threshold is None


def test_cursors_round_trip_and_reject_anything_else() -> None:
    raw = cursor.encode("2026-10-25T12:00:00+00:00", 42)
    at, pk = cursor.decode(raw, cursor.timestamp, cursor.integer)
    assert (at, pk) == (datetime(2026, 10, 25, 12, tzinfo=UTC), 42)
    for bad in ("", "!!!", cursor.encode(1), cursor.encode("x", 1), cursor.encode("2026-10-25T12:00:00", 1)):
        with pytest.raises(ApiError) as caught:
            cursor.decode(bad, cursor.timestamp, cursor.integer)
        assert (caught.value.status, caught.value.code) == (422, "invalid_cursor")
    with pytest.raises(ApiError):
        cursor.decode(cursor.encode("2026-10-25T12:00:00+00:00", True), cursor.timestamp, cursor.integer)


def host(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "status": "active",
        "kind": "sensor",
        "last_seen_at": NOW,
        "capture_stats": {},
        "unresolved_causes": 0,
        "scrubber_version": "scrub-1",
        "late_redactions": 0,
        "scrub_timeouts": 0,
        "scrub_budget_refusals": 0,
        "clock_skew_s": 0.5,
    }
    return base | over


def codes(**over: Any) -> list[str]:
    return [c.code for c in derive(host(**over), expected_scrubber="scrub-1", now=NOW).conditions]


def test_host_health_follows_section_11() -> None:
    assert derive(host(), expected_scrubber="scrub-1", now=NOW).status == "healthy"
    silent = derive(host(last_seen_at=datetime(2026, 10, 25, 11, 55, tzinfo=UTC)), expected_scrubber="scrub-1", now=NOW)
    assert silent.status == "silent" and silent.conditions[0].message == "Nothing received for 5 min"
    assert codes(last_seen_at=None) == ["silent"]
    assert codes(kind="replay", last_seen_at=None) == []  # a replay host has no heartbeat to miss
    assert codes(capture_stats={"lost": 2}) == ["capture_loss"]
    assert codes(capture_stats={"truncated": 1}, unresolved_causes=1) == ["gaps"]
    assert codes(scrubber_version="scrub-0") == ["scrubber_mismatch"]
    assert codes(scrub_timeouts=1) == ["late_redaction"]
    assert codes(clock_skew_s=-300.0) == ["clock_skew"]
    assert derive(host(scrub_timeouts=1), expected_scrubber="scrub-1", now=NOW).status == "warning"
    for status in ("pending", "disabled"):
        assert derive(host(status=status, last_seen_at=None), expected_scrubber="scrub-1", now=NOW).conditions == []


def test_the_committed_openapi_matches_the_app() -> None:
    text = openapi.render(openapi.build())
    assert text == openapi.render(openapi.build())  # deterministic
    assert openapi.DEFAULT_PATH.read_text(encoding="utf-8") == text, "web/openapi.json is stale: run `just api-schema`"


def test_the_schema_describes_our_errors_and_every_read_route() -> None:
    schema = openapi.build()
    assert "HTTPValidationError" not in schema["components"]["schemas"]
    assert schema["components"]["schemas"]["ErrorBody"]["properties"]["error"]
    paths = schema["paths"]
    for route in ("/api/v1/sessions", "/api/v1/sessions/{id}", "/api/v1/sessions/{id}/events", "/api/v1/alerts"):
        assert "get" in paths[route]
    assert {"get", "patch"} <= set(paths["/api/v1/alerts/{alert_id}"])
    assert "post" in paths["/api/v1/alerts/{alert_id}/verdict"] and "post" in paths["/api/v1/alerts/{alert_id}/notes"]
    assert "get" in paths["/api/v1/model"] and "get" in paths["/api/v1/model/releases"]
    ref = paths["/api/v1/sessions"]["get"]["responses"]["422"]["content"]["application/json"]["schema"]["$ref"]
    assert ref.endswith("/ErrorBody")


def _calls(dependant: Any) -> set[Any]:
    found = {dependant.call}
    for sub in dependant.dependencies:
        found |= _calls(sub)
    return found


def test_the_read_and_triage_routes_need_an_analyst_and_nothing_is_open_by_accident() -> None:
    app = create_app(Settings.model_construct(rogue_env="production"), create_engine("sqlite://"))
    open_paths = []
    for path, _, dependant in api_routes(app):
        calls = _calls(dependant)
        if path.startswith(("/api/v1/sessions", "/api/v1/alerts", "/api/v1/model")):
            assert calls & {guard.analyst, guard.admin}, path  # session_user alone would let a forced-change user in
        if not calls & {guard.session_user, guard.analyst, guard.admin}:
            open_paths.append(path)
    # Ingest checks its bearer tokens inside the handlers; login is the sign-in; the sensor downloads are public by
    # design (no secrets, allow-listed names); the rest is the ops routes.
    assert set(open_paths) == {
        "/api/v1/ingest/enroll",
        "/api/v1/ingest/token/rotate",
        "/api/v1/ingest/config",
        "/api/v1/ingest/batches",
        "/api/v1/auth/login",
        "/downloads/sensor/{name}",
        "/healthz",
        "/readyz",
    }
