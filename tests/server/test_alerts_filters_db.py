"""The alert list's severity filter, `q` search and `counts`, over Postgres."""

import secrets
from datetime import timedelta

import pytest

from .auth_util import AuthApp
from .read_util import ALERTS, NOW, Seed, pages

ZERO = {"info": 0, "low": 0, "medium": 0, "high": 0}


def seeded(authapp: AuthApp, name: str, alerts: list[tuple[str, str]], *, uid: int | None = None) -> dict[str, str]:
    """A host `name` with one session and alert per (severity, status); returns severity-status -> alert id."""
    seed = Seed(authapp)
    seed.activate()
    host = seed.host(name=name)
    out = {}
    for n, (severity, status) in enumerate(alerts):
        pk = seed.session(host, last=NOW)
        if uid is not None:
            seed.q("UPDATE sessions SET uid = :u WHERE id = :p", u=uid, p=pk)
        out[f"{severity}-{status}"] = seed.alert(pk, severity, status, opened=NOW - timedelta(minutes=n))
    return out


def ids(items: list[dict]) -> set[str]:
    return {a["id"] for a in items}


def test_severity_filter_takes_several_values_and_keeps_the_totals(authapp: AuthApp) -> None:
    tag = f"sevf-{secrets.token_hex(4)}"
    made = seeded(
        authapp, tag, [("high", "new"), ("medium", "triaged"), ("low", "new"), ("info", "new"), ("high", "closed")]
    )
    client = authapp.signed_in("analyst")[0]

    def listed(**params: object) -> list[dict]:
        return pages(client, ALERTS, {"q": tag, **params})

    assert ids(listed()) == set(made.values())
    assert ids(listed(severity="high")) == {made["high-new"], made["high-closed"]}
    assert ids(listed(severity=["high", "low"])) == {made["high-new"], made["high-closed"], made["low-new"]}
    assert ids(listed(severity=["high"], status=["new"])) == {made["high-new"]}
    assert ids(listed(severity=["info", "medium", "low", "high"])) == set(made.values())

    page = client.get(ALERTS, params={"q": tag, "severity": "high", "status": "closed"}).json()
    assert page["counts"] == {
        "total": 4,
        "severity": {**ZERO, "high": 1, "medium": 1, "low": 1, "info": 1},
        "status": {"new": 3, "triaged": 1},
    }


def test_filtered_pages_follow_the_cursor(authapp: AuthApp) -> None:
    tag = f"curs-{secrets.token_hex(4)}"
    made = seeded(
        authapp, tag, [("high", "new"), ("low", "new"), ("high", "triaged"), ("medium", "new"), ("high", "closed")]
    )
    client = authapp.signed_in("analyst")[0]
    got = [a["id"] for a in pages(client, ALERTS, {"q": tag, "severity": ["high", "medium"], "limit": 1})]
    assert got == [made["high-new"], made["high-triaged"], made["high-closed"], made["medium-new"]]


def test_q_matches_the_host_name_as_text_not_as_a_pattern(authapp: AuthApp) -> None:
    token = secrets.token_hex(4)
    underscore = seeded(authapp, f"web_{token}", [("high", "new")])
    plain = seeded(authapp, f"webX{token}", [("high", "new")])
    client = authapp.signed_in("analyst")[0]

    def listed(q: str) -> set[str]:
        return ids(pages(client, ALERTS, {"q": q}))

    assert listed(f"web_{token}") == set(underscore.values())  # `_` is not a wildcard
    assert listed(f"WEBX{token}") == set(plain.values())  # case-insensitive
    assert listed(f"EB_{token[:2]}") == set(underscore.values())  # contains
    assert listed("%") == set() and listed("\\") == set() and listed("'; DROP TABLE alerts; --") == set()


def test_q_matches_the_user_id(authapp: AuthApp) -> None:
    uid = 4_000_000 + secrets.randbelow(900_000)
    made = seeded(authapp, f"uidq-{secrets.token_hex(4)}", [("low", "new")], uid=uid)
    client = authapp.signed_in("analyst")[0]
    for q in (str(uid), f"uid {uid}", f"UID{uid}", f" {uid} "):
        assert ids(pages(client, ALERTS, {"q": q})) == set(made.values()), q
    assert ids(pages(client, ALERTS, {"q": f"{uid}0"})) == set()


def test_counts_cover_open_alerts_matching_q_and_move_with_triage(authapp: AuthApp) -> None:
    tag = f"cnt-{secrets.token_hex(4)}"
    made = seeded(authapp, tag, [("high", "new"), ("high", "triaged"), ("low", "new"), ("medium", "closed")])
    client, csrf, _ = authapp.signed_in("analyst")
    expected = {"total": 3, "severity": {**ZERO, "high": 2, "low": 1}, "status": {"new": 2, "triaged": 1}}
    assert client.get(ALERTS, params={"q": tag}).json()["counts"] == expected

    closed = authapp.send(client, "PATCH", f"{ALERTS}/{made['low-new']}", csrf, {"status": "closed"})
    assert closed.status_code == 200
    after = client.get(ALERTS, params={"q": tag}).json()["counts"]
    assert after == {"total": 2, "severity": {**ZERO, "high": 2}, "status": {"new": 1, "triaged": 1}}

    everything = client.get(ALERTS).json()["counts"]  # the whole queue: at least these
    assert everything["total"] >= 2 and everything["severity"]["high"] >= 2
    assert everything["total"] == sum(everything["severity"].values()) == sum(everything["status"].values())


@pytest.mark.parametrize(
    "params", [{"severity": "huge"}, {"severity": ["high"] * 5}, {"q": "x" * 65}, {"status": "open"}]
)
def test_bad_filters_are_a_422(authapp: AuthApp, params: dict) -> None:
    assert authapp.signed_in("analyst")[0].get(ALERTS, params=params).status_code == 422


def test_a_blank_q_is_no_filter(authapp: AuthApp) -> None:
    client = authapp.signed_in("analyst")[0]
    assert client.get(ALERTS, params={"q": "   "}).json()["counts"] == client.get(ALERTS).json()["counts"]
