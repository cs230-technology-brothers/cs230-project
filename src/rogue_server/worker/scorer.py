"""Scorers. Phase 1 has only the fake one: a hash, so the stack runs and tests stay model-free (no torch)."""

import hashlib
import math
from typing import Protocol

from rogue_server.settings import Settings

FAKE_TAG = "fake-v0"
RUNTIME = "cpu-fp32"


class Scorer(Protocol):
    tag: str
    runtime: str

    def logodds(self, texts: list[str]) -> list[float]: ...


class FakeScorer:
    """A deterministic log-odds in [-6, 6] from the SHA-256 of the text. It says nothing about authorship."""

    runtime = RUNTIME
    tag = FAKE_TAG  # never a release tag: the real scorer would skip events that already have a score under its tag

    def logodds(self, texts: list[str]) -> list[float]:
        out = []
        for text in texts:
            p = (int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big") + 0.5) / 2**32
            out.append(max(-6.0, min(6.0, math.log(p / (1 - p)))))
        return out


class RealScorerUnavailableError(RuntimeError):
    pass


def build_scorer(settings: Settings) -> Scorer:
    if settings.rogue_scorer == "fake":
        return FakeScorer()
    # Phase 3: ensure_run(), manifest verification, Predictor(tfidf=False), the unwrap table and the calibration.
    raise RealScorerUnavailableError("the real scorer is not part of this build (ROGUE_SCORER=real)")
