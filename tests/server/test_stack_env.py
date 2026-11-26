"""`just stack-env`: generated secrets, idempotent re-runs that keep secrets, mode 0600, no secret on stdout."""

import importlib.util
import os
import re
import stat
import sys
from pathlib import Path

import pytest

from rogue_authorship.release import RELEASES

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
    "ROGUE_DB_NOTIFIER_PASSWORD",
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


def test_dev_profile_is_loopback_with_the_real_scorer_and_enroll_token(tmp_path: Path) -> None:
    env = parse(run(tmp_path, "--dev").read_text())
    assert env["ROGUE_ENV"] == "development"
    assert env["ROGUE_PUBLIC_URL"] == "http://localhost:8080"
    assert env["ROGUE_HOSTNAME"] == "localhost"
    assert env["ROGUE_BIND_ADDR"] == "127.0.0.1"
    assert env["ROGUE_SCORER"] == "real"
    assert env["ROGUE_MODEL_RELEASE"] in RELEASES
    assert env["ROGUE_MODELS_SOURCE"] == "../runs"
    assert env["ROGUE_MODELS_USER"] == f"{os.getuid()}:{os.getgid()}"
    assert not {"ROGUE_HSTS_MAX_AGE", "ROGUE_TLS", "ROGUE_HTTPS_PORT"} & env.keys()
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


def test_rerun_keeps_every_existing_value_and_succeeds(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = run(tmp_path)
    before = out.read_text()
    out.chmod(0o644)
    capsys.readouterr()
    assert stack_env.main(["--out", str(out)]) == 0
    assert out.read_text() == before
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    shown = capsys.readouterr().out
    assert "kept" in shown and "POSTGRES_PASSWORD" in shown
    assert not any(value in shown for name, value in parse(before).items() if name in SECRET_NAMES)


def test_dev_rerun_keeps_secrets_and_the_enroll_token(tmp_path: Path) -> None:
    first = parse(run(tmp_path, "--dev").read_text())
    second = parse(run(tmp_path, "--dev").read_text())
    assert second == first


def test_rerun_generates_only_the_missing_secrets_and_drops_retired_variables(tmp_path: Path) -> None:
    out = run(tmp_path)
    old = parse(out.read_text())
    lines = [line for line in out.read_text().splitlines() if not line.startswith("ROGUE_SECRET_KEY=")]
    out.write_text("\n".join([*lines, "ROGUE_TLS=internal", "ROGUE_HTTPS_PORT=8443"]) + "\n")
    assert stack_env.main(["--out", str(out)]) == 0
    new = parse(out.read_text())
    assert new["ROGUE_SECRET_KEY"] not in ("", "CHANGE_ME", old["ROGUE_SECRET_KEY"])
    assert {k: v for k, v in new.items() if k != "ROGUE_SECRET_KEY"} == {
        k: v for k, v in old.items() if k != "ROGUE_SECRET_KEY"
    }


def test_rerun_adds_variables_new_in_the_template_and_keeps_edited_values(tmp_path: Path) -> None:
    out = run(tmp_path)
    text = out.read_text().replace("ROGUE_LOG_LEVEL=info", "ROGUE_LOG_LEVEL=warning")
    text = "\n".join(line for line in text.splitlines() if not line.startswith("ROGUE_INGEST_BATCH_RETENTION_DAYS="))
    out.write_text(text + "\n")
    assert stack_env.main(["--out", str(out)]) == 0
    env = parse(out.read_text())
    assert env["ROGUE_LOG_LEVEL"] == "warning"
    assert env["ROGUE_INGEST_BATCH_RETENTION_DAYS"] == "30"


def test_dev_rerun_upgrades_an_old_https_dev_file_without_rotating_secrets(tmp_path: Path) -> None:
    out = run(tmp_path, "--dev")
    old = parse(out.read_text())
    legacy = {
        "ROGUE_PUBLIC_URL": "https://rogue.localhost:8443",
        "ROGUE_HOSTNAME": "rogue.localhost",
    }
    text = out.read_text()
    for name, value in legacy.items():
        text = text.replace(f"{name}={old[name]}", f"{name}={value}")
    out.write_text(
        text
        + "ROGUE_HSTS_MAX_AGE=0\nROGUE_TLS=internal\nROGUE_HTTPS_PORT=8443\nROGUE_REPLAY_URL=https://rogue.localhost\n"
    )
    assert stack_env.main(["--dev", "--out", str(out)]) == 0
    assert parse(out.read_text()) == old


def test_a_profile_switch_needs_force_and_leaves_the_file_alone(tmp_path: Path) -> None:
    dev = run(tmp_path / "dev", "--dev")
    before = dev.read_text()
    with pytest.raises(SystemExit, match="--force"):
        stack_env.main(["--out", str(dev)])
    assert dev.read_text() == before
    prod = run(tmp_path / "prod")
    before = prod.read_text()
    with pytest.raises(SystemExit, match="--force"):
        stack_env.main(["--dev", "--out", str(prod)])
    assert prod.read_text() == before
    assert stack_env.main(["--dev", "--force", "--out", str(prod)]) == 0
    assert parse(prod.read_text())["ROGUE_ENV"] == "development"


def test_force_replaces_the_file_atomically_with_mode_0600(tmp_path: Path) -> None:
    out = run(tmp_path)
    before = parse(out.read_text())
    out.chmod(0o644)
    assert stack_env.main(["--force", "--out", str(out)]) == 0
    after = parse(out.read_text())
    assert all(before[name] != after[name] for name in SECRET_NAMES)
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    assert sorted(p.name for p in tmp_path.iterdir()) == [".env", ".env.bak"]
    assert parse((tmp_path / ".env.bak").read_text()) == before  # the old secrets, for the old database volume
    assert stat.S_IMODE((tmp_path / ".env.bak").stat().st_mode) == 0o600


def test_rerun_keeps_an_active_value_the_template_only_shows_commented(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(tmp_path)
    out.write_text(out.read_text() + "ROGUE_SMTP_HOST=smtp.lab\nROGUE_SMTP_PASSWORD=s3cret-smtp\nRETIRED_SETTING=1\n")
    before = parse(out.read_text())
    capsys.readouterr()
    assert stack_env.main(["--out", str(out)]) == 0
    shown = capsys.readouterr().out
    after = parse(out.read_text())
    assert after["ROGUE_SMTP_HOST"] == "smtp.lab" and after["ROGUE_SMTP_PASSWORD"] == "s3cret-smtp"
    assert "RETIRED_SETTING" not in after and "removed (not in template): RETIRED_SETTING" in shown
    assert "s3cret-smtp" not in shown and "smtp.lab" not in shown
    assert parse((tmp_path / ".env.bak").read_text()) == before  # the file it replaced
    assert stack_env.main(["--out", str(out)]) == 0  # and now nothing changes
    assert parse(out.read_text()) == after


def test_an_unchanged_rerun_leaves_no_backup(tmp_path: Path) -> None:
    out = run(tmp_path)
    run(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == [out.name]


def test_rerun_lists_the_dropped_variables_by_name_under_a_clear_heading(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(tmp_path)
    out.write_text(out.read_text() + "MY_LOCAL_SETTING=hunter2\nROGUE_TLS=internal\n")
    capsys.readouterr()
    assert stack_env.main(["--out", str(out)]) == 0
    shown = capsys.readouterr().out
    assert "removed (not in template): MY_LOCAL_SETTING, ROGUE_TLS" in shown
    assert "hunter2" not in shown
    assert stack_env.main(["--out", str(out)]) == 0
    assert "removed" not in capsys.readouterr().out


def test_force_over_an_existing_file_says_the_old_database_volume_needs_stack_down_v(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = run(tmp_path)
    capsys.readouterr()
    assert stack_env.main(["--force", "--out", str(out)]) == 0
    assert "just stack-down -v" in capsys.readouterr().out
    fresh = run(tmp_path / "fresh")
    capsys.readouterr()
    assert stack_env.main(["--force", "--out", str(tmp_path / "fresh" / "new")]) == 0
    assert "stack-down" not in capsys.readouterr().out
    assert fresh.exists()


def test_the_temp_file_is_synced_before_it_replaces_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    real_fsync, real_replace = stack_env.os.fsync, stack_env.os.replace
    monkeypatch.setattr(stack_env.os, "fsync", lambda fd: (calls.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(stack_env.os, "replace", lambda a, b: (calls.append("replace"), real_replace(a, b))[1])
    run(tmp_path)
    assert calls == ["fsync", "replace"]


def test_never_prints_a_secret(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = run(tmp_path, "--dev")
    stack_env.main(["--dev", "--out", str(out)])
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
