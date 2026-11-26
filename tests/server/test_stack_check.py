"""deploy/stack_check.py: what `just stack-up` refuses before compose starts."""

import importlib.util
import sys
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[2] / "deploy"

spec = importlib.util.spec_from_file_location("stack_check", DEPLOY / "stack_check.py")
assert spec is not None and spec.loader is not None
stack_check = importlib.util.module_from_spec(spec)
sys.modules["stack_check"] = stack_check
spec.loader.exec_module(stack_check)

PROD = {
    "ROGUE_ENV": "production",
    "ROGUE_PUBLIC_URL": "http://localhost:8080",
    "ROGUE_HOSTNAME": "localhost",
    "ROGUE_BIND_ADDR": "127.0.0.1",
    "ROGUE_HTTP_PORT": "8080",
}
DEV = PROD | {"ROGUE_ENV": "development"}


def problems(base: dict[str, str], **changes: str) -> list[str]:
    return stack_check.problems(base | changes)


@pytest.mark.parametrize("base", [PROD, DEV])
def test_the_default_files_pass(base: dict[str, str]) -> None:
    assert problems(base) == []


@pytest.mark.parametrize("base", [PROD, DEV])
@pytest.mark.parametrize("addr", ["0.0.0.0", "192.168.1.10", "::", "rogue.lab"])
@pytest.mark.parametrize("url", ["http://localhost:8080", "https://rogue.lab"])
def test_a_non_loopback_bind_is_refused_in_every_profile_whatever_the_url(
    base: dict[str, str], addr: str, url: str
) -> None:
    assert "ROGUE_BIND_ADDR" in problems(base, ROGUE_BIND_ADDR=addr, ROGUE_PUBLIC_URL=url)


@pytest.mark.parametrize("addr", ["", "127.0.0.1", "127.0.0.2", "::1"])
def test_a_loopback_or_empty_bind_passes(addr: str) -> None:
    assert problems(PROD, ROGUE_BIND_ADDR=addr) == []


def test_production_accepts_an_https_front_on_a_loopback_bind() -> None:
    env = {"ROGUE_PUBLIC_URL": "https://rogue.lab", "ROGUE_HOSTNAME": "rogue.lab"}
    assert problems(PROD, **env) == []
    assert problems(PROD, ROGUE_PUBLIC_URL="https://other.example") == []


def test_production_refuses_a_bind_mounted_models_source() -> None:
    assert problems(PROD, ROGUE_MODELS_SOURCE="/srv/runs") == ["ROGUE_MODELS_SOURCE"]
    assert problems(PROD, ROGUE_MODELS_SOURCE="model-cache") == []


@pytest.mark.parametrize("base", [PROD, DEV])
@pytest.mark.parametrize(
    "url",
    [
        "http://[::1]:8080",
        "http://127.0.0.2:8080",
        "http://app.localhost:8080",
        "http://localhost:9090",
        "http://localhost",
        "http://rogue.lab:8080",
    ],
)
def test_an_http_url_the_proxy_would_answer_with_421_is_refused(base: dict[str, str], url: str) -> None:
    assert problems(base, ROGUE_PUBLIC_URL=url) == ["ROGUE_PUBLIC_URL"]


@pytest.mark.parametrize("base", [PROD, DEV])
@pytest.mark.parametrize("url", ["http://localhost:8080", "http://127.0.0.1:8080", "http://localhost:8080/"])
def test_an_http_url_on_an_allowed_host_and_the_published_port_passes(base: dict[str, str], url: str) -> None:
    assert problems(base, ROGUE_PUBLIC_URL=url) == []


def test_the_http_url_may_name_the_hostname_and_follows_the_published_port() -> None:
    assert problems(DEV, ROGUE_HOSTNAME="app.localhost", ROGUE_PUBLIC_URL="http://app.localhost:8080") == []
    assert problems(PROD, ROGUE_HTTP_PORT="9090", ROGUE_PUBLIC_URL="http://localhost:9090") == []
    assert problems(PROD, ROGUE_HTTP_PORT="9090", ROGUE_PUBLIC_URL="http://localhost:8080") == ["ROGUE_PUBLIC_URL"]
    assert problems(PROD, ROGUE_HTTP_PORT="80", ROGUE_PUBLIC_URL="http://localhost") == []
    env = {"ROGUE_HTTP_PORT": ""}  # empty means the default 8080
    assert problems(PROD, **env) == []


@pytest.mark.parametrize("base", [PROD, DEV])
@pytest.mark.parametrize(
    "url",
    [
        "http://user:pw@localhost:8080",
        "http://evil.com\\@localhost:8080",
        "http://localhost#@evil.com",
        "http://localhost:8080/path",
        "http://localhost:8080?x=1",
        "https://rogue.lab/app",
        "https://rogue.lab?x",
        "https://user@rogue.lab",
    ],
)
def test_a_public_url_that_is_not_a_bare_origin_is_refused(base: dict[str, str], url: str) -> None:
    assert problems(base, ROGUE_PUBLIC_URL=url) == ["ROGUE_PUBLIC_URL"]


@pytest.mark.parametrize(
    "hostname", ["", "x'] || true || ['", "a b", "rogue.lab'", "[::1]", "rogue.lab:8080", "a,b", 'a"b', "a/b", "é.lab"]
)
def test_a_hostname_that_could_alter_the_caddy_expression_is_refused(hostname: str) -> None:
    assert problems(PROD, ROGUE_HOSTNAME=hostname) == ["ROGUE_HOSTNAME"]
    assert "ROGUE_HOSTNAME" in stack_check.problems({k: v for k, v in PROD.items() if k != "ROGUE_HOSTNAME"})


@pytest.mark.parametrize("hostname", ["localhost", "rogue.lab", "rogue-1.example.com", "10.0.0.5", "ROGUE.Lab"])
def test_a_plain_dns_name_or_ip_is_a_hostname(hostname: str) -> None:
    assert problems(PROD, ROGUE_HOSTNAME=hostname) == []


@pytest.mark.parametrize("port", ["0", "65536", "80a", "-1", "8080'", "1 2"])
def test_a_port_that_is_not_a_port_number_is_refused(port: str) -> None:
    assert "ROGUE_HTTP_PORT" in problems(PROD, ROGUE_HTTP_PORT=port)


def test_main_prints_names_only_and_exits_78(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    env = tmp_path / ".env"
    env.write_text("\n".join(f"{k}={v}" for k, v in (PROD | {"ROGUE_BIND_ADDR": "10.9.8.7"}).items()) + "\n")
    assert stack_check.main([str(env)]) == 78
    shown = capsys.readouterr().err
    assert "ROGUE_BIND_ADDR" in shown and "10.9.8.7" not in shown
    env.write_text("\n".join(f"{k}={v}" for k, v in PROD.items()) + "\n")
    assert stack_check.main([str(env)]) == 0


def test_a_variable_in_the_shell_overrides_the_file_as_it_does_in_compose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    env = tmp_path / ".env"
    env.write_text("\n".join(f"{k}={v}" for k, v in PROD.items()) + "\n")
    monkeypatch.setenv("ROGUE_BIND_ADDR", "0.0.0.0")
    assert stack_check.main([str(env)]) == 78
    shown = capsys.readouterr().err
    assert "ROGUE_BIND_ADDR" in shown and "0.0.0.0" not in shown


@pytest.mark.parametrize("line", ["export ROGUE_BIND_ADDR=0.0.0.0", "ROGUE_BIND_ADDR: 0.0.0.0", "export  ROGUE_ENV: x"])
def test_the_spellings_only_compose_reads_are_refused(
    tmp_path: Path, line: str, capsys: pytest.CaptureFixture[str]
) -> None:
    env = tmp_path / ".env"
    env.write_text("\n".join(f"{k}={v}" for k, v in PROD.items()) + f"\n{line}\n")
    assert stack_check.main([str(env)]) == 78
    assert "0.0.0.0" not in capsys.readouterr().err
