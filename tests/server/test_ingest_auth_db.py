"""Enrollment, rotation and config of the ingest API against a real Postgres (ADR 0005)."""

import hashlib

from rogue_server.tokens import new_token

from .ingest_util import Ingest, dump, headers
from .test_auth_unit import INGEST_PATHS

UNAUTHORIZED = {"error": "unauthorized"}


def swap_secret(token: str) -> str:
    """Same id, wrong secret."""
    head, _, secret = token.partition(".")
    return f"{head}.{('A' if secret[0] != 'A' else 'B') + secret[1:]}"


def audit(ingest: Ingest, action: str, host_id: str) -> int:
    rows = ingest.q("SELECT count(*) FROM audit_log WHERE action = :a AND actor_id = :h", a=action, h=host_id)
    return rows[0][0]


def host_status(ingest: Ingest, host_id: str) -> str:
    return ingest.q("SELECT status FROM hosts WHERE id = :h", h=host_id)[0][0]


def test_enroll_issues_a_host_token_once(ingest: Ingest) -> None:
    host_id, enrollment = ingest.host()
    response = ingest.enroll(enrollment)
    body = response.json()
    assert response.status_code == 200
    assert set(body) == {"host_id", "host_token", "expires_at", "rotate_after"}
    assert body["host_id"] == host_id
    assert body["host_token"].startswith("rgh_")
    assert body["rotate_after"] < body["expires_at"]
    assert host_status(ingest, host_id) == "active"
    assert audit(ingest, "host.enrolled", host_id) == 1
    stored = ingest.q("SELECT secret_sha256 FROM host_tokens WHERE host_id = :h", h=host_id)
    secret = body["host_token"].partition(".")[2]
    assert [bytes(row[0]) for row in stored] == [hashlib.sha256(secret.encode()).digest()]  # only the hash is kept
    again = ingest.enroll(enrollment)
    assert (again.status_code, again.json()) == (401, UNAUTHORIZED)


def test_enroll_failures_are_all_the_same_401(ingest: Ingest) -> None:
    host_id, enrollment = ingest.host()
    expired_id, expired = ingest.host()
    ingest.q("UPDATE enrollment_tokens SET expires_at = now() - interval '1 minute' WHERE host_id = :h", h=expired_id)
    revoked_id, revoked = ingest.host()
    ingest.q("UPDATE enrollment_tokens SET status = 'revoked' WHERE host_id = :h", h=revoked_id)
    disabled_id, disabled = ingest.host()
    ingest.q("UPDATE hosts SET status = 'disabled' WHERE id = :h", h=disabled_id)
    unknown = new_token("rge")[0]
    host_token = ingest.enrolled()[1]
    for token in (swap_secret(enrollment), expired, revoked, disabled, unknown, host_token, "garbage", ""):
        ingest.q("DELETE FROM rate_limits")  # the limit is per IP and every probe here comes from one
        response = ingest.enroll(token)
        assert (response.status_code, response.json()) == (401, UNAUTHORIZED), token
        assert response.headers["www-authenticate"] == "Bearer"
    assert ingest.client.post("/api/v1/ingest/enroll", content=b"{}", headers=headers()).status_code == 401
    assert host_status(ingest, host_id) == "pending"
    assert host_status(ingest, disabled_id) == "disabled"


def test_enroll_validates_the_body(ingest: Ingest) -> None:
    _, enrollment = ingest.host()
    for body in (b"{}", b'{"sensor_version": "has space"}', b'{"sensor_version": "1", "x": 1}', b"[]"):
        assert ingest.enroll(enrollment, body).status_code in (400, 422)
    assert ingest.enroll(enrollment).status_code == 200  # none of the bad bodies used the token


def test_enroll_is_rate_limited_per_ip_and_failures_count_double(ingest: Ingest) -> None:
    codes = [ingest.enroll("rge_bad").status_code for _ in range(8)]
    assert codes[:5] == [401] * 5
    assert 429 in codes
    limited = ingest.enroll("rge_bad")
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) >= 1
    assert limited.json() == {"error": "rate_limited"}


def test_a_replay_host_enrolls_like_any_other(ingest: Ingest) -> None:
    host_id, enrollment = ingest.host(kind="replay")
    assert ingest.enroll(enrollment).status_code == 200
    assert ingest.q("SELECT kind FROM hosts WHERE id = :h", h=host_id)[0][0] == "replay"


def test_every_ingest_route_ignores_cookies(ingest: Ingest) -> None:
    _, token = ingest.enrolled()
    for method, url in (("GET", "/api/v1/ingest/config"), ("POST", "/api/v1/ingest/batches")):
        response = ingest.client.request(
            method, url, content=b"{}", headers={**headers(), "Cookie": f"rogue_session={token}; session={token}"}
        )
        assert response.status_code == 401


def test_config_tells_a_sensor_its_limits_scrubber_and_key(ingest: Ingest) -> None:
    _, token = ingest.enrolled()
    response = ingest.config(token)
    body = response.json()
    assert response.status_code == 200
    assert body["scrubber_version"] == ingest.scrubber_version
    assert body["name_hmac_key"] == "n" * 40
    assert body["limits"]["max_events"] == 1000
    assert body["limits"]["max_body_bytes"] == 1024 * 1024
    assert body["limits"]["max_inflated_bytes"] == 4096 * 1024
    assert body["server_time"].endswith("Z")


def test_config_needs_a_live_host_token(ingest: Ingest) -> None:
    token = ingest.enrolled()[1]
    enrollment_id, enrollment = ingest.host()
    expired_id, expired = ingest.enrolled()
    ingest.q("UPDATE host_tokens SET expires_at = now() - interval '1 second' WHERE host_id = :h", h=expired_id)
    revoked_id, revoked = ingest.enrolled()
    ingest.q("UPDATE host_tokens SET status = 'revoked' WHERE host_id = :h", h=revoked_id)
    disabled_id, disabled = ingest.enrolled()
    ingest.q("UPDATE hosts SET status = 'disabled' WHERE id = :h", h=disabled_id)
    for bad in (None, "", "garbage", swap_secret(token), enrollment, expired, revoked, disabled):
        response = ingest.config(bad)
        assert (response.status_code, response.json()) == (401, UNAUTHORIZED), bad
    assert ingest.config(token).status_code == 200
    assert host_status(ingest, enrollment_id) == "pending"


def test_rotate_keeps_the_old_token_for_the_grace_period(ingest: Ingest) -> None:
    host_id, first = ingest.enrolled()
    response = ingest.rotate(first)
    second = response.json()["host_token"]
    assert response.status_code == 200
    assert second != first
    assert response.json()["host_id"] == host_id
    assert ingest.config(first).status_code == 200  # grace
    assert ingest.config(second).status_code == 200
    statuses = ingest.q("SELECT status FROM host_tokens WHERE host_id = :h ORDER BY created_at", h=host_id)
    assert [row[0] for row in statuses] == ["grace", "active"]
    assert audit(ingest, "token.rotated", host_id) == 1


def test_a_retry_with_the_same_rotation_id_replaces_the_unused_successor(ingest: Ingest) -> None:
    host_id, first = ingest.enrolled()
    lost = ingest.rotate(first, "rotation-abcd").json()["host_token"]  # the response never arrived
    retried = ingest.rotate(first, "rotation-abcd")
    assert retried.status_code == 200
    kept = retried.json()["host_token"]
    assert kept != lost
    assert ingest.config(lost).status_code == 401
    assert ingest.config(kept).status_code == 200
    assert host_status(ingest, host_id) == "active"
    assert audit(ingest, "token.theft_suspected", host_id) == 0


def test_the_old_token_after_the_new_one_was_used_is_theft(ingest: Ingest) -> None:
    host_id, first = ingest.enrolled()
    second = ingest.rotate(first).json()["host_token"]
    assert ingest.config(second).status_code == 200
    assert ingest.config(first).status_code == 401
    assert ingest.config(second).status_code == 401  # the whole chain is revoked
    assert host_status(ingest, host_id) == "pending"
    statuses = {row[0] for row in ingest.q("SELECT status FROM host_tokens WHERE host_id = :h", h=host_id)}
    assert statuses == {"revoked"}
    assert audit(ingest, "token.theft_suspected", host_id) == 1


def test_the_grace_token_rotating_again_with_another_id_is_theft(ingest: Ingest) -> None:
    host_id, first = ingest.enrolled()
    ingest.rotate(first, "rotation-aaaa")
    other = ingest.rotate(first, "rotation-bbbb")
    assert (other.status_code, other.json()) == (401, UNAUTHORIZED)
    assert host_status(ingest, host_id) == "pending"
    assert audit(ingest, "token.theft_suspected", host_id) == 1


def test_a_token_past_its_grace_is_revoked(ingest: Ingest) -> None:
    host_id, first = ingest.enrolled()
    second = ingest.rotate(first).json()["host_token"]
    ingest.q(
        "UPDATE host_tokens SET grace_until = now() - interval '1 second' WHERE status = 'grace' AND host_id = :h",
        h=host_id,
    )
    assert ingest.config(first).status_code == 401
    assert ingest.config(second).status_code == 200
    assert host_status(ingest, host_id) == "active"


def test_rotate_is_rate_limited_per_host(ingest: Ingest) -> None:
    _, token = ingest.enrolled()
    codes = []
    for n in range(6):
        response = ingest.rotate(token, f"rotation-{n:04d}")
        codes.append(response.status_code)
        if response.status_code == 200:
            token = response.json()["host_token"]
            assert ingest.config(token).status_code == 200
    assert codes == [200] * 5 + [429]


def test_rotate_validates_its_body_and_needs_a_host_token(ingest: Ingest) -> None:
    _, token = ingest.enrolled()
    _, enrollment = ingest.host()
    for body in (b"{}", dump({"rotation_id": "short"}), dump({"rotation_id": "has space in it"})):
        response = ingest.client.post("/api/v1/ingest/token/rotate", content=body, headers=headers(token))
        assert response.status_code == 422
        assert response.json() == {"error": "invalid_body"}
    for bad in (None, enrollment, swap_secret(token)):
        assert ingest.rotate(bad).status_code == 401


def test_every_ingest_route_is_401_without_a_token(ingest: Ingest) -> None:
    body = dump({})
    for path in sorted(INGEST_PATHS):
        for method in ("GET", "POST"):
            if path.endswith("/config") != (method == "GET"):
                continue
            response = ingest.client.request(method, path, content=body, headers=headers(None))
            assert (response.status_code, response.json()) == (401, UNAUTHORIZED), path
            assert response.headers["www-authenticate"] == "Bearer"
            ingest.q("DELETE FROM rate_limits")


def test_a_token_dropped_by_a_second_rotation_inside_its_grace_is_theft_when_used(ingest: Ingest) -> None:
    host_id, first = ingest.enrolled()
    second = ingest.rotate(first, "rotation-0001").json()["host_token"]
    assert ingest.config(second).status_code == 200
    third = ingest.rotate(second, "rotation-0002").json()["host_token"]
    assert ingest.config(third).status_code == 200
    assert audit(ingest, "token.theft_suspected", host_id) == 0
    assert ingest.config(first).status_code == 401  # superseded twice over, still inside its grace
    assert audit(ingest, "token.theft_suspected", host_id) == 1
    assert host_status(ingest, host_id) == "pending"
    assert ingest.config(third).status_code == 401  # the chain is revoked
