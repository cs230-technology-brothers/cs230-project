"""`just stack-env`: generated secrets, no overwrite without --force, mode 0600, no secret on stdout."""

import importlib.util
import re
import stat
import sys
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[2] / "deploy"
TEMPLATE = DEPLOY / ".env.example"

spec = importlib.util.spec_from_file_location("stack_env", DEPLOY / "stack_env.py")
assert spec is not None and spec.loader is not None
stack_env = importlib.util.module_from_spec(spec)
sys.modules["stack_env"] = stack_env
spec.loader.exec_module(stack_env)

SECRET_NAMES = [
    "POSTGRES_PASSWORD",
    "ROGUE_DB_OWNER_PASSWORD",
    "ROGUE_DB_API_PASSWORD",
    "ROGUE_DB_WORKER_PASSWORD",
    "ROGUE_SECRET_KEY",
    "ROGUE_NAME_HMAC_KEY",
    "ROGUE_BOOTSTRAP_ADMIN_PASSWORD",
]


def parse(text: str) -> dict[str, str]:
    return dict(line.split("=", 1) for line in text.splitlines() if re.match(r"[A-Z][A-Z0-9_]*=", line))


def run(directory: Path, *args: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / ".env"
    assert stack_env.main([*args, "--out", str(out)]) == 0
    return out


def test_template_marks_every_secret_with_the_placeholder() -> None:
    template = parse(TEMPLATE.read_text())
    assert [name for name, value in template.items() if value == "CHANGE_ME"] == SECRET_NAMES


def test_every_secret_is_random_long_and_distinct(tmp_path: Path) -> None:
    env = parse(run(tmp_path).read_text())
    values = [env[name] for name in SECRET_NAMES]
    assert all(len(value) >= 43 and re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in values)
    assert len(set(values)) == len(values)
    assert "CHANGE_ME" not in env.values()


def test_two_runs_differ(tmp_path: Path) -> None:
    first = parse(run(tmp_path / "a").read_text())
    second = parse(run(tmp_path / "b").read_text())
    assert all(first[name] != second[name] for name in SECRET_NAMES)


def test_production_profile_keeps_the_template_and_has_no_dev_token(tmp_path: Path) -> None:
    env = parse(run(tmp_path).read_text())
    template = parse(TEMPLATE.read_text())
    assert env["ROGUE_ENV"] == "production"
    assert env["ROGUE_DEV_ENROLL_TOKEN"] == ""
    assert {k: v for k, v in env.items() if k not in SECRET_NAMES} == {
        k: v for k, v in template.items() if k not in SECRET_NAMES
    }


def test_dev_profile_is_loopback_with_fake_scorer_and_enroll_token(tmp_path: Path) -> None:
    env = parse(run(tmp_path, "--dev").read_text())
    assert env["ROGUE_ENV"] == "development"
    assert env["ROGUE_PUBLIC_URL"] == "https://rogue.localhost:8443"
    assert env["ROGUE_HOSTNAME"] == "rogue.localhost"
    assert env["ROGUE_BIND_ADDR"] == "127.0.0.1"
    assert env["ROGUE_SCORER"] == "fake"
    assert env["ROGUE_MODEL_RELEASE"] == ""
    assert env["ROGUE_HSTS_MAX_AGE"] == "0"
    assert re.fullmatch(r"rge_[A-Za-z0-9]{12}\.[A-Za-z0-9_-]{43}", env["ROGUE_DEV_ENROLL_TOKEN"])


def test_dev_profile_passes_the_stack_check(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("stack_check", DEPLOY / "stack_check.py")
    assert spec is not None and spec.loader is not None
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    assert check.problems(parse(run(tmp_path / "dev", "--dev").read_text())) == []
    assert check.problems(parse(run(tmp_path / "prod").read_text())) == []


def test_file_mode_is_0600(tmp_path: Path) -> None:
    out = run(tmp_path)
    assert stat.S_IMODE(out.stat().st_mode) == 0o600


def test_refuses_to_overwrite_without_force(tmp_path: Path) -> None:
    out = run(tmp_path)
    before = out.read_text()
    with pytest.raises(SystemExit, match="--force"):
        stack_env.main(["--out", str(out)])
    assert out.read_text() == before


def test_force_replaces_the_file_atomically_with_mode_0600(tmp_path: Path) -> None:
    out = run(tmp_path)
    before = parse(out.read_text())
    out.chmod(0o644)
    assert stack_env.main(["--force", "--out", str(out)]) == 0
    after = parse(out.read_text())
    assert all(before[name] != after[name] for name in SECRET_NAMES)
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    assert [p.name for p in tmp_path.iterdir()] == [".env"]


def test_never_prints_a_secret(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = run(tmp_path, "--dev")
    shown = capsys.readouterr()
    env = parse(out.read_text())
    for name in [*SECRET_NAMES, "ROGUE_DEV_ENROLL_TOKEN"]:
        assert env[name] not in shown.out + shown.err
    assert "ROGUE_DEV_ENROLL_TOKEN" in shown.out  # names are fine


def test_a_template_without_a_dev_key_is_an_error(tmp_path: Path) -> None:
    template = tmp_path / "t"
    template.write_text("ROGUE_ENV=production\n")
    with pytest.raises(SystemExit, match="lacks"):
        stack_env.main(["--dev", "--template", str(template), "--out", str(tmp_path / ".env")])
