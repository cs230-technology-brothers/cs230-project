import sys

import pytest

from rogue_authorship import __main__ as cli
from rogue_authorship import release


@pytest.mark.parametrize(
    "error", [ValueError("not a pinned release"), FileNotFoundError("no data"), RuntimeError("gh")]
)
def test_expected_errors(monkeypatch, capsys, error):
    def ensure_run(tag):
        raise error

    monkeypatch.setattr(release, "ensure_run", ensure_run)
    monkeypatch.delenv("ROGUE_DEBUG", raising=False)
    monkeypatch.setattr(sys, "argv", ["rogue_authorship", "pull", "authorship-x"])
    with pytest.raises(SystemExit) as exit:
        cli.main()
    assert exit.value.code == f"error: {error} (traceback: --debug or ROGUE_DEBUG=1)"
    assert "Traceback" not in capsys.readouterr().err

    monkeypatch.setattr(sys, "argv", ["rogue_authorship", "pull", "--debug", "authorship-x"])
    with pytest.raises(type(error)):
        cli.main()
    monkeypatch.setattr(sys, "argv", ["rogue_authorship", "pull", "authorship-x"])
    monkeypatch.setenv("ROGUE_DEBUG", "1")
    with pytest.raises(type(error)):
        cli.main()


def test_broken_pipe_exits_quietly(monkeypatch, capsys, tmp_path):
    def ensure_run(tag):
        raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr(release, "ensure_run", ensure_run)
    monkeypatch.setattr(sys, "argv", ["rogue_authorship", "pull"])
    with open(tmp_path / "stdout", "w") as stdout:
        monkeypatch.setattr(sys, "stdout", stdout)
        with pytest.raises(SystemExit) as exit:
            cli.main()
    assert exit.value.code == 141
    assert capsys.readouterr().err == ""


def test_unexpected_errors_keep_traceback(monkeypatch):
    def ensure_run(tag):
        raise KeyError("bug")

    monkeypatch.setattr(release, "ensure_run", ensure_run)
    monkeypatch.setattr(sys, "argv", ["rogue_authorship", "pull"])
    with pytest.raises(KeyError):
        cli.main()
