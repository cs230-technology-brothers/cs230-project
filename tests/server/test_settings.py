"""The production and development-mode checks of architecture.md section 8. No database."""

import os

import pytest

from rogue_authorship.release import DEFAULT_RELEASE
from rogue_server import scrub
from rogue_server.settings import (
    DB_USER,
    EX_CONFIG,
    Settings,
    bare_origin,
    is_loopback_bind,
    is_loopback_public_url,
    load_settings,
    public_url_allowed,
    weak,
)

STRONG = "Zk3p9Qv7Lm2Xc8Rt5Yh1Nb6Wd4Fg0Js_-aBcDeFgHi"  # 43 characters, no placeholder
SECRET_NAMES = ("ROGUE_", "DATABASE_URL", "FORWARDED_ALLOW_IPS", "POSTGRES_")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith(SECRET_NAMES):
            monkeypatch.delenv(name)
    monkeypatch.setattr(scrub, "REAL", True)  # the dev stub is refused in production; see the test below


def url(role: str, password: str = STRONG, user: str | None = None) -> str:
    return f"postgresql+psycopg://{user or DB_USER[role]}:{password}@db:5432/rogue"


def prod_env(role: str) -> dict[str, str]:
    env = {
        "ROGUE_ENV": "production",
        "ROGUE_PUBLIC_URL": "https://rogue.lab:8443",
        "ROGUE_MODEL_RELEASE": DEFAULT_RELEASE,
        "ROGUE_SECRET_KEY": STRONG,
        "ROGUE_NAME_HMAC_KEY": STRONG + "x",
        "DATABASE_URL": url(role),
    }
    if role == "migrate":
        env |= {
            "ROGUE_DB_ADMIN_URL": url(role, user="rogue"),
            "ROGUE_DB_OWNER_PASSWORD": STRONG,
            "ROGUE_DB_API_PASSWORD": STRONG + "a",
            "ROGUE_DB_WORKER_PASSWORD": STRONG + "w",
            "ROGUE_DB_NOTIFIER_PASSWORD": STRONG + "n",
        }
    return env


def dev_env(role: str) -> dict[str, str]:
    return prod_env(role) | {"ROGUE_ENV": "development", "ROGUE_PUBLIC_URL": "http://localhost:8080"}


def problems(monkeypatch: pytest.MonkeyPatch, role: str, env: dict[str, str]) -> list[str]:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return Settings().check(role)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("role", ["api", "worker", "notifier", "migrate"])
def test_good_production_env_passes(monkeypatch: pytest.MonkeyPatch, role: str) -> None:
    assert problems(monkeypatch, role, prod_env(role)) == []


def test_unset_env_is_production(monkeypatch: pytest.MonkeyPatch) -> None:
    env = prod_env("api")
    del env["ROGUE_ENV"]
    env["ROGUE_PUBLIC_URL"] = "http://rogue.lab"
    assert problems(monkeypatch, "api", env) == ["ROGUE_PUBLIC_URL"]


@pytest.mark.parametrize("name", ["ROGUE_SECRET_KEY", "ROGUE_NAME_HMAC_KEY"])
@pytest.mark.parametrize("value", ["CHANGE_ME", "change_me", "dev-only-" + "x" * 40, "short-secret", "x" * 31, ""])
def test_production_refuses_placeholder_dev_short_and_empty_keys(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    assert problems(monkeypatch, "api", prod_env("api") | {name: value}) == [name]


def test_key_of_32_characters_is_enough(monkeypatch: pytest.MonkeyPatch) -> None:
    assert problems(monkeypatch, "api", prod_env("api") | {"ROGUE_SECRET_KEY": "k" * 32}) == []


@pytest.mark.parametrize("password", ["CHANGE_ME", "dev-only-" + "x" * 30, "x" * 23])
def test_production_parses_the_password_out_of_database_url(monkeypatch: pytest.MonkeyPatch, password: str) -> None:
    env = prod_env("worker") | {"DATABASE_URL": url("worker", password)}
    assert problems(monkeypatch, "worker", env) == ["DATABASE_URL"]


def test_url_encoded_password_is_decoded_before_the_length_check(monkeypatch: pytest.MonkeyPatch) -> None:
    # 30 characters in the URL, 10 once decoded
    assert problems(monkeypatch, "api", prod_env("api") | {"DATABASE_URL": url("api", "%40" * 10)}) == ["DATABASE_URL"]
    assert (
        problems(monkeypatch, "api", prod_env("api") | {"DATABASE_URL": url("api", STRONG[:20] + "%40%40%40%40")}) == []
    )


@pytest.mark.parametrize(
    ("role", "wrong"), [("api", "rogue_worker"), ("worker", "rogue_api"), ("migrate", "rogue_api")]
)
def test_database_url_must_name_the_process_own_role(monkeypatch: pytest.MonkeyPatch, role: str, wrong: str) -> None:
    assert problems(monkeypatch, role, prod_env(role) | {"DATABASE_URL": url(role, user=wrong)}) == ["DATABASE_URL"]


def test_database_url_must_be_postgres(monkeypatch: pytest.MonkeyPatch) -> None:
    env = prod_env("api") | {"DATABASE_URL": "sqlite:///rogue.db"}
    assert problems(monkeypatch, "api", env) == ["DATABASE_URL"]


@pytest.mark.parametrize("role", ["api", "worker", "notifier"])
def test_api_and_worker_refuse_the_admin_url(monkeypatch: pytest.MonkeyPatch, role: str) -> None:
    env = prod_env(role) | {"ROGUE_DB_ADMIN_URL": url("migrate", user="rogue")}
    assert problems(monkeypatch, role, env) == ["ROGUE_DB_ADMIN_URL"]


@pytest.mark.parametrize(
    "name",
    ["ROGUE_DB_OWNER_PASSWORD", "ROGUE_DB_API_PASSWORD", "ROGUE_DB_WORKER_PASSWORD", "ROGUE_DB_NOTIFIER_PASSWORD"],
)
@pytest.mark.parametrize("value", ["CHANGE_ME", "dev-only-" + "x" * 30, "x" * 23, ""])
def test_migrate_refuses_weak_role_passwords(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    assert problems(monkeypatch, "migrate", prod_env("migrate") | {name: value}) == [name]


def test_migrate_refuses_a_weak_admin_password(monkeypatch: pytest.MonkeyPatch) -> None:
    env = prod_env("migrate") | {"ROGUE_DB_ADMIN_URL": url("migrate", "CHANGE_ME", user="rogue")}
    assert problems(monkeypatch, "migrate", env) == ["ROGUE_DB_ADMIN_URL"]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("ROGUE_PUBLIC_URL", "http://rogue.lab:8443"),
        ("ROGUE_LOG_LEVEL", "debug"),
        ("ROGUE_MODEL_RELEASE", ""),
        ("ROGUE_MODEL_RELEASE", "authorship-unpinned"),
        ("ROGUE_MODELS_SOURCE", "../runs"),
        ("ROGUE_MODELS_SOURCE", "/srv/models"),
        ("ROGUE_DEV_ENROLL_TOKEN", "rge_abcdefghijkl.secret"),
        ("ROGUE_SCORER", "fake"),
    ],
)
def test_production_refuses_dev_features(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    assert problems(monkeypatch, "api", prod_env("api") | {name: value}) == [name]


def test_empty_optional_variables_count_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    env = prod_env("api") | {
        "ROGUE_DEV_ENROLL_TOKEN": "",
        "GH_TOKEN": "",
        "ROGUE_SCORER": "",
        "ROGUE_MODELS_SOURCE": "",
    }
    assert problems(monkeypatch, "api", env) == []


@pytest.mark.parametrize("role", ["api", "worker", "notifier", "migrate"])
def test_good_development_env_passes(monkeypatch: pytest.MonkeyPatch, role: str) -> None:
    assert problems(monkeypatch, role, dev_env(role)) == []


@pytest.mark.parametrize(
    "public_url",
    [
        "http://localhost:8080",
        "http://rogue.localhost:8080",
        "http://127.0.0.1:8080",
        "http://[::1]:8080",
        "https://rogue.localhost:8443",
        "https://localhost",
        "https://127.0.0.1:8443",
        "https://[::1]:8443",
    ],
)
def test_development_accepts_loopback_origins_over_http_or_https(
    monkeypatch: pytest.MonkeyPatch, public_url: str
) -> None:
    assert problems(monkeypatch, "api", dev_env("api") | {"ROGUE_PUBLIC_URL": public_url}) == []


@pytest.mark.parametrize(
    "public_url",
    [
        "http://rogue.lab:8080",
        "https://rogue.lab:8443",
        "https://10.0.0.5",
        "http://10.0.0.5:8080",
        "https://localhost.evil.example",
        "ftp://localhost",
    ],
)
def test_development_refuses_other_origins(monkeypatch: pytest.MonkeyPatch, public_url: str) -> None:
    assert problems(monkeypatch, "api", dev_env("api") | {"ROGUE_PUBLIC_URL": public_url}) == ["ROGUE_PUBLIC_URL"]


@pytest.mark.parametrize("public_url", ["http://localhost:8080", "http://127.0.0.1:8080", "http://app.localhost"])
@pytest.mark.parametrize("addr", ["", "127.0.0.1", "::1"])
def test_production_accepts_http_only_for_a_loopback_url_and_bind(
    monkeypatch: pytest.MonkeyPatch, public_url: str, addr: str
) -> None:
    env = prod_env("api") | {"ROGUE_PUBLIC_URL": public_url, "ROGUE_BIND_ADDR": addr}
    assert problems(monkeypatch, "api", env) == []


@pytest.mark.parametrize("addr", ["0.0.0.0", "192.168.1.10", "::"])
def test_production_refuses_http_when_the_bind_address_is_not_loopback(
    monkeypatch: pytest.MonkeyPatch, addr: str
) -> None:
    env = prod_env("api") | {"ROGUE_PUBLIC_URL": "http://localhost:8080", "ROGUE_BIND_ADDR": addr}
    assert problems(monkeypatch, "api", env) == ["ROGUE_PUBLIC_URL"]


@pytest.mark.parametrize("public_url", ["http://rogue.lab:8080", "http://10.0.0.5", "http://localhost.evil.example"])
def test_production_refuses_http_for_a_non_loopback_host_even_on_loopback_bind(
    monkeypatch: pytest.MonkeyPatch, public_url: str
) -> None:
    env = prod_env("api") | {"ROGUE_PUBLIC_URL": public_url, "ROGUE_BIND_ADDR": "127.0.0.1"}
    assert problems(monkeypatch, "api", env) == ["ROGUE_PUBLIC_URL"]


def test_production_accepts_https_for_any_host_and_bind(monkeypatch: pytest.MonkeyPatch) -> None:
    env = prod_env("api") | {"ROGUE_PUBLIC_URL": "https://rogue.lab", "ROGUE_BIND_ADDR": "192.168.1.10"}
    assert problems(monkeypatch, "api", env) == []


@pytest.mark.parametrize(
    ("name", "floor"), [("retention_days", 7), ("audit_retention_days", 90), ("ingest_batch_retention_days", 7)]
)
def test_retention_defaults_and_floors(name: str, floor: int) -> None:
    field = f"rogue_{name}"
    assert getattr(Settings(), field) == (365 if name == "audit_retention_days" else 30)
    assert Settings(**{field: floor}).model_dump()[field] == floor  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match=field):
        Settings(**{field: floor - 1})  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("addr", ["", "127.0.0.1", "127.0.0.2", "::1", "[::1]"])
def test_development_accepts_loopback_bind(monkeypatch: pytest.MonkeyPatch, addr: str) -> None:
    assert problems(monkeypatch, "worker", dev_env("worker") | {"ROGUE_BIND_ADDR": addr}) == []


@pytest.mark.parametrize("addr", ["0.0.0.0", "::", "192.168.1.10", "rogue.lab", "localhost"])
def test_development_refuses_non_loopback_bind(monkeypatch: pytest.MonkeyPatch, addr: str) -> None:
    assert problems(monkeypatch, "worker", dev_env("worker") | {"ROGUE_BIND_ADDR": addr}) == ["ROGUE_BIND_ADDR"]


def test_development_relaxes_exactly_the_documented_list(monkeypatch: pytest.MonkeyPatch) -> None:
    env = dev_env("api") | {
        "ROGUE_SCORER": "fake",
        "ROGUE_MODEL_RELEASE": "",
        "ROGUE_LOG_LEVEL": "debug",
        "ROGUE_MODELS_SOURCE": "../runs",
        "ROGUE_DEV_ENROLL_TOKEN": "rge_abcdefghijkl.secret",
        "ROGUE_SECRET_KEY": "dev-only-key",
        "DATABASE_URL": url("api", "dev-only-password"),
    }
    assert problems(monkeypatch, "api", env) == []


def test_development_still_needs_keys_and_the_right_database_role(monkeypatch: pytest.MonkeyPatch) -> None:
    env = dev_env("api") | {"ROGUE_SECRET_KEY": "", "DATABASE_URL": url("api", user="rogue_worker")}
    assert problems(monkeypatch, "api", env) == ["DATABASE_URL", "ROGUE_SECRET_KEY"]


def test_development_still_refuses_the_admin_url_in_api(monkeypatch: pytest.MonkeyPatch) -> None:
    env = dev_env("api") | {"ROGUE_DB_ADMIN_URL": url("migrate", user="rogue")}
    assert problems(monkeypatch, "api", env) == ["ROGUE_DB_ADMIN_URL"]


def test_models_role_has_nothing_to_check(monkeypatch: pytest.MonkeyPatch) -> None:
    assert problems(monkeypatch, "models", {}) == []


def test_problems_name_variables_but_never_values(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "dev-only-" + "canary-value"
    env = prod_env("migrate") | {"ROGUE_SECRET_KEY": secret, "DATABASE_URL": url("migrate", secret)}
    found = problems(monkeypatch, "migrate", env)
    assert found == ["DATABASE_URL", "ROGUE_SECRET_KEY"]
    assert secret not in " ".join(found)


def test_load_settings_exits_78_with_names_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "canary-secret-value"
    for name, value in (prod_env("api") | {"ROGUE_SECRET_KEY": secret}).items():
        monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit) as exit_info:
        load_settings("api")
    assert exit_info.value.code == EX_CONFIG
    err = capsys.readouterr().err
    assert "ROGUE_SECRET_KEY" in err
    assert secret not in err


def test_load_settings_names_invalid_values_without_echoing_them(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name, value in (prod_env("api") | {"ROGUE_RETENTION_DAYS": "not-a-number-canary"}).items():
        monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit) as exit_info:
        load_settings("api")
    assert exit_info.value.code == EX_CONFIG
    err = capsys.readouterr().err
    assert "ROGUE_RETENTION_DAYS" in err
    assert "canary" not in err


def test_ingest_limits_cannot_exceed_the_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROGUE_INGEST_MAX_BODY_KB", "2048")
    with pytest.raises(ValueError, match="rogue_ingest_max_body_kb"):
        Settings()


def test_secrets_are_hidden_in_repr() -> None:
    settings = Settings(rogue_secret_key=STRONG, database_url=url("api"))
    assert STRONG not in repr(settings)
    assert STRONG not in str(settings.summary())


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, True),
        ("CHANGE_ME", True),
        ("change_me", True),
        ("dev-only-abcdefgh", True),
        ("abc", True),
        (STRONG, False),
    ],
)
def test_weak(value: str | None, expected: bool) -> None:
    assert weak(value, 24) is expected


@pytest.mark.parametrize(
    ("addr", "expected"), [("", True), ("127.0.0.1", True), ("::1", True), ("0.0.0.0", False), ("x", False)]
)
def test_is_loopback_bind(addr: str, expected: bool) -> None:
    assert is_loopback_bind(addr) is expected


@pytest.mark.parametrize(
    ("origin", "expected"),
    [
        ("https://rogue.localhost:8443", True),
        ("http://localhost", True),
        ("http://127.0.0.1:8080", True),
        ("http://example.com", False),
        ("https://example.com", False),
        ("ftp://localhost", False),
        ("", False),
    ],
)
def test_is_loopback_public_url(origin: str, expected: bool) -> None:
    assert is_loopback_public_url(origin) is expected


NOT_BARE_ORIGINS = [
    "http://user:pw@localhost:8080",
    "http://localhost@evil.com",
    "http://evil.com\\@localhost:8080",
    "http://localhost:8080/app",
    "http://localhost:8080?x=1",
    "http://localhost:8080?",
    "http://localhost:8080#",
    "http://localhost#@evil.com",
    "http://localhost:99999",
    "http://localhost:80 80",
    "http://",
    "localhost:8080",
]


@pytest.mark.parametrize("origin", NOT_BARE_ORIGINS)
def test_only_a_bare_origin_is_a_public_url(origin: str) -> None:
    assert bare_origin(origin) is None
    assert not is_loopback_public_url(origin)
    assert not public_url_allowed(origin, "127.0.0.1")
    assert not public_url_allowed(origin.replace("http://", "https://", 1), "")


@pytest.mark.parametrize(
    "origin", ["http://localhost:8080", "http://localhost:8080/", "https://rogue.lab", "http://[::1]:8080"]
)
def test_a_bare_origin_parses(origin: str) -> None:
    assert bare_origin(origin) is not None


def test_production_refuses_a_public_url_that_is_not_a_bare_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    env = prod_env("api") | {"ROGUE_PUBLIC_URL": "https://rogue.lab/app"}
    assert problems(monkeypatch, "api", env) == ["ROGUE_PUBLIC_URL"]


def test_the_production_api_refuses_the_scrubber_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scrub, "REAL", False)
    assert "rogue_data.scrub" in problems(monkeypatch, "api", prod_env("api"))
    assert problems(monkeypatch, "worker", prod_env("worker")) == []
    assert "rogue_data.scrub" not in problems(monkeypatch, "api", dev_env("api"))
