"""The real release through the server's loader: parity with `Predictor.predict()` and tamper refusal.

Opt-in (`uv run pytest -m model tests/server/test_model_release.py`): needs torch and the cached release tarball.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from rogue_authorship import release  # noqa: E402
from rogue_server import models  # noqa: E402
from rogue_server.worker.scorer import RealScorerUnavailableError, build_scorer, load_real_scorer  # noqa: E402

pytestmark = pytest.mark.model

CACHE = Path(__file__).parents[2] / "runs" / "releases"
COMMANDS = ["ls -la", "cd /testbed && make test", "git status", "find . -name '*.py' | xargs grep -n TODO", "pwd"]


@pytest.fixture
def runs_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    if not (CACHE / f"{release.DEFAULT_RELEASE}.tar.gz").is_file():
        pytest.skip(f"{release.DEFAULT_RELEASE} is not cached in {CACHE} (just models-pull)")
    monkeypatch.setattr(release, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(release, "CACHE_DIR", CACHE)
    return tmp_path


def settings() -> SimpleNamespace:
    return SimpleNamespace(
        rogue_model_release=release.DEFAULT_RELEASE, rogue_device="cpu", rogue_score_batch=4, rogue_scorer="real"
    )


def test_the_servers_scorer_matches_predict(runs_root: Path) -> None:
    from scipy.special import expit

    from rogue_authorship.predict import Predictor

    serving = models.prepare(release.DEFAULT_RELEASE)
    scorer = load_real_scorer(settings())  # ty: ignore[invalid-argument-type]
    assert scorer.runtime == "cpu-fp32"
    texts = [part.text for command in COMMANDS for part in scorer.prepare("typed_line", command) if part.text]
    assert len(texts) == len(COMMANDS)
    served = [expit(value) for value in scorer.logodds(texts)]
    reference = Predictor(serving, "cpu").predict("\n".join(COMMANDS))
    expected = reference.loc[reference["unit"] == "command", "P(AI)"].tolist()
    assert served == pytest.approx(expected, abs=1e-5)


def test_a_tampered_serving_file_is_refused(runs_root: Path) -> None:
    serving = models.prepare(release.DEFAULT_RELEASE)
    with (serving / "config.json").open("a") as handle:
        handle.write(" ")
    with pytest.raises(release.IntegrityError):
        models.prepare(release.DEFAULT_RELEASE)
    with pytest.raises(release.IntegrityError):
        load_real_scorer(settings())  # ty: ignore[invalid-argument-type]
    with pytest.raises(RealScorerUnavailableError, match="IntegrityError"):
        build_scorer(settings())  # ty: ignore[invalid-argument-type]


def test_a_regenerated_manifest_does_not_hide_tampering(runs_root: Path) -> None:
    serving = models.prepare(release.DEFAULT_RELEASE)
    with (serving / "config.json").open("a") as handle:
        handle.write(" ")
    release._write_manifest(serving, {n: release.sha256(serving / n) for n in release.read_manifest(serving)})
    release.verify_run(serving)  # the in-dir manifest agrees with the tampered file
    with pytest.raises(release.IntegrityError, match="SHA256 mismatch config.json"):
        models.prepare(release.DEFAULT_RELEASE)
    with pytest.raises(release.IntegrityError, match="SHA256 mismatch config.json"):
        load_real_scorer(settings())  # ty: ignore[invalid-argument-type]
