"""The fake scorer must never be mistaken for a pinned release."""

import pytest

from rogue_authorship.release import DEFAULT_RELEASE
from rogue_server.settings import EX_CONFIG, Settings
from rogue_server.worker import __main__ as worker_main
from rogue_server.worker import scorer as scorer_module
from rogue_server.worker.scorer import FAKE_TAG, FakeScorer, RealScorerUnavailableError, build_scorer


def test_the_fake_scorer_records_its_own_tag_even_when_a_release_is_pinned() -> None:
    settings = Settings.model_construct(rogue_scorer="fake", rogue_model_release=DEFAULT_RELEASE)
    scorer = build_scorer(settings)
    assert isinstance(scorer, FakeScorer)
    assert scorer.tag == FAKE_TAG != DEFAULT_RELEASE


@pytest.mark.parametrize(
    "error", [KeyError("temperature"), RuntimeError("bad tensor"), ValueError("x"), OSError("disk")]
)
def test_any_model_load_failure_is_a_config_error(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    def fail(settings: Settings) -> None:
        raise error

    monkeypatch.setattr(scorer_module, "load_real_scorer", fail)
    settings = Settings.model_construct(rogue_scorer="real", rogue_model_release=DEFAULT_RELEASE)
    with pytest.raises(RealScorerUnavailableError, match=type(error).__name__):
        build_scorer(settings)


def test_the_worker_exits_78_on_a_model_load_failure(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr(
        worker_main,
        "load_settings",
        lambda name: Settings.model_construct(
            rogue_log_level="INFO", rogue_scorer="real", rogue_model_release=DEFAULT_RELEASE
        ),
    )
    monkeypatch.setattr(worker_main, "configure_logging", lambda level: None)
    monkeypatch.setattr(
        scorer_module, "load_real_scorer", lambda settings: (_ for _ in ()).throw(KeyError("temperature"))
    )
    with pytest.raises(SystemExit) as info:
        worker_main.main()
    assert info.value.code == EX_CONFIG
    assert "refusing to start: KeyError" in capsys.readouterr().err
