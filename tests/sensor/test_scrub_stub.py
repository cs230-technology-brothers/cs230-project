"""The dev stub scrubber, shared by the server re-scrub and the sensor side, and how it is loaded."""

import importlib
import importlib.util
import json
import sys
import time
import types
import uuid
from datetime import UTC, datetime

import pytest

from rogue_data import scrub_load, scrub_stub
from rogue_data.scrub_stub import STUB_PATTERNS, stub_scrub
from rogue_sensor.build import Builder, Limits
from rogue_sensor.inputs import ReplayEvent, ReplaySession

# The kind names of the real scrubber (rogue_data/scrub.py); the stub must stay inside them.
REAL_KINDS = {
    "uri_password", "private_key", "aws_access_key", "github_token", "huggingface_token", "api_key", "stripe_key",
    "slack_token", "vault_token", "jwt", "bearer_token", "basic_auth", "password_flag", "credential_assignment",
    "home_user", "email",
}  # fmt: skip

GH = "ghp_" + "A1b2C3d4" * 5
ROGUE_ENROLL = "rge_" + "AbCdEf123456" + "." + "x" * 43
ROGUE_HOST = "rgh_" + "AbCdEf123456" + "." + "y_-" * 14 + "z"

SECRETS = [
    ("GH_TOKEN=" + GH, GH),
    ("export GH_TOKEN=" + GH, GH),
    ("DB_PASSWORD=hunter2hunter2", "hunter2hunter2"),
    ("AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "wJalrXUtnFEMI"),
    ("ROGUE_ENROLL_TOKEN=" + ROGUE_ENROLL, ROGUE_ENROLL.split(".")[1]),
    ("curl -H 'X: " + ROGUE_ENROLL + "'", ROGUE_ENROLL.split(".")[1]),
    ("--token " + ROGUE_HOST, ROGUE_HOST.split(".")[1]),
    ("git clone https://x@host/r.git # " + GH, GH),
    ("pip install --token github_pat_" + "Z9" * 25, "Z9Z9Z9Z9"),
    ("mysql --password=s3cretpw", "s3cretpw"),
    ("mysql --password s3cretpw", "s3cretpw"),
    ("mysql --password='s3cretpw'", "s3cretpw"),
    ("sshpass -p s3cretpw ssh h", "s3cretpw"),
    ("password: 'hunter2hunter2'", "hunter2hunter2"),
    ("MYTOKEN=abcd1234efgh", "abcd1234efgh"),
    ("APITOKEN=abcd1234efgh", "abcd1234efgh"),
    ("DBPASSWORD=hunter2hunter2", "hunter2hunter2"),
    ("export my_api_key=zzzz1234yyyy", "zzzz1234yyyy"),
    ("STRIPE_APIKEY=zzzz1234yyyy", "zzzz1234yyyy"),
    ("mysql -u root -ps3cretpw db", "s3cretpw"),
    ("mysqldump -h db -u root -ps3cretpw db > out.sql", "s3cretpw"),
    ("mariadb -e 'select 1' -p's3cretpw'", "s3cretpw"),
    ("/usr/bin/mysql --host=h -ps3cretpw", "s3cretpw"),
]


@pytest.mark.parametrize(("command", "secret"), SECRETS)
def test_the_stub_redacts_env_var_tokens_rogue_tokens_and_password_flags(command: str, secret: str) -> None:
    out, found = stub_scrub(command)
    assert secret not in out
    assert "<REDACTED:" in out
    assert sum(found.values()) >= 1


def test_the_stub_still_redacts_the_original_patterns_and_leaves_plain_commands_alone() -> None:
    out, found = stub_scrub("token=abcdefgh1234 Bearer abcdefghijklmnopqrstuvwx AKIAIOSFODNN7EXAMPLE")
    assert "abcdefgh1234" not in out and "AKIAIOSFODNN7EXAMPLE" not in out
    assert found["credential_assignment"] == 1 and found["bearer_token"] == 1 and found["aws_access_key"] == 1
    for plain in ("ls -la /tmp", "grep -r tokenize src", "echo $PASSWORD", "mysql --password", "git push origin main"):
        assert stub_scrub(plain) == (plain, {})


def test_mysql_p_is_redacted_only_after_a_mysql_client_and_a_bare_p_is_left_alone() -> None:
    for plain in (
        "mysql -u root -p mydb", "mysql -P 3306 -h db", "mysqldump --protocol=tcp db", "grep -ps3cretpw file",
        "mysql -u a | tee -ps3cretpw", "echo mysql; ls -ps3cretpw",
    ):  # fmt: skip
        assert stub_scrub(plain) == (plain, {})
    assert stub_scrub("mysql -ps3cretpw")[1] == {"password_flag": 1}


def test_a_keyword_inside_a_variable_name_is_enough() -> None:
    out, found = stub_scrub("MYTOKEN=abcd1234 DBPASSWORD=hunter22 X_SECRET_KEY=s3cretvalue")
    assert (
        out == "MYTOKEN=<REDACTED:credential_assignment> DBPASSWORD=<REDACTED:credential_assignment> "
        "X_SECRET_KEY=<REDACTED:credential_assignment>"
    )
    assert found == {"credential_assignment": 3}


@pytest.mark.parametrize("text", ["mysql " * 20000, "token" * 40000, "a_" * 50000, "mysql -u a " * 10000])
def test_the_new_patterns_stay_linear_on_adversarial_input(text: str) -> None:
    started = time.monotonic()
    stub_scrub(text)
    assert time.monotonic() - started < 3


def test_redaction_is_idempotent() -> None:
    once, _ = stub_scrub("DB_PASSWORD=hunter2hunter2 MYTOKEN=abcd1234 mysql -ps3cretpw --password x1234 " + GH)
    assert stub_scrub(once) == (once, {})


def test_the_stub_kinds_are_real_scrubber_kinds_the_server_accepts() -> None:
    assert set(STUB_PATTERNS) <= REAL_KINDS
    from rogue_server import scrub as server_scrub

    if not server_scrub.REAL:
        assert set(STUB_PATTERNS) <= set(server_scrub.KINDS)


def test_server_and_sensor_redact_identically_and_the_server_schema_accepts_the_result() -> None:
    from rogue_server import scrub as server_scrub
    from rogue_server.api.ingest.schema import Batch

    sensor = scrub_load.load(allow_stub=True)
    if server_scrub.REAL or sensor.real:
        pytest.skip("rogue_data.scrub is installed: the stub is not in use")
    assert sensor.version == server_scrub.SCRUBBER_VERSION == scrub_stub.STUB_VERSION
    assert sensor.kinds == server_scrub.KINDS
    events = [ReplayEvent(seq=n, kind="typed_line", text=command) for n, (command, _) in enumerate(SECRETS)]
    host = str(uuid.UUID(int=7))
    builder = Builder(
        host_id=host, sensor_version="0.1.0", scrubber_version=sensor.version, scrub=sensor.scrub,
        hmac_key="k" * 40, limits=Limits(), now=datetime(2026, 10, 25, tzinfo=UTC), spacing=1.0,
    )  # fmt: skip
    [payload] = builder.batches([ReplaySession(key="s/1", events=events)])
    batch = Batch.model_validate_json(json.dumps(payload))  # every redaction kind is in the server's list
    for event, (command, secret) in zip(batch.sessions[0].events, SECRETS, strict=True):
        assert secret not in event.text
        assert server_scrub.scrub(event.text) == (event.text, {})  # the server's re-scrub finds nothing more
        assert server_scrub.scrub(command)[0] == event.text  # and it redacts the raw command the same way


def test_a_missing_real_scrubber_falls_back_to_the_stub_only_when_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "rogue_data.scrub", raising=False)
    real = importlib.util.find_spec("rogue_data.scrub")
    if real is not None:
        pytest.skip("rogue_data.scrub is installed")
    assert scrub_load.load(allow_stub=True).real is False
    with pytest.raises(scrub_load.ScrubberUnavailableError):
        scrub_load.load(allow_stub=False)


def test_a_broken_import_inside_the_real_scrubber_is_not_hidden_by_the_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(name: str) -> types.ModuleType:
        raise ModuleNotFoundError("No module named 'some_dependency'", name="some_dependency")

    monkeypatch.setattr(scrub_load.importlib, "import_module", broken)
    with pytest.raises(ModuleNotFoundError, match="some_dependency"):
        scrub_load.load(allow_stub=True)


def test_a_plain_import_error_of_the_real_scrubber_is_not_hidden_either(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(name: str) -> types.ModuleType:
        raise ImportError("cannot import name 'x'")

    monkeypatch.setattr(scrub_load.importlib, "import_module", broken)
    with pytest.raises(ImportError, match="cannot import"):
        scrub_load.load(allow_stub=True)


def test_only_the_scrubber_module_itself_missing_selects_the_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> types.ModuleType:
        raise ModuleNotFoundError("No module named 'rogue_data.scrub'", name="rogue_data.scrub")

    monkeypatch.setattr(scrub_load.importlib, "import_module", missing)
    assert scrub_load.load(allow_stub=True).real is False
    with pytest.raises(scrub_load.ScrubberUnavailableError):
        scrub_load.load(allow_stub=False)
