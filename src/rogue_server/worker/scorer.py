"""Scorers (architecture.md section 5). The fake one is a hash, so tests and CI stay model-free (no torch); the real one
loads the pinned release, unwraps harness wrappers, then splits with `rogue_authorship.text.split_commands` and cleans
with `text.clean` and the release's config, as `Predictor.predict` does for pasted text (the training view of a typed
line is one command; the split exists for `sh -c` strings and pastes), and runs the commands model. A scorer turns an
event's text into pieces (`prepare`) and the model texts of those pieces into log-odds."""

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Protocol

from sqlalchemy import Engine, text

from rogue_server.aggregate import Params
from rogue_server.calibration import load_calibration
from rogue_server.settings import Settings
from rogue_server.unwrap import FAILED, MARKED, UnwrapTable, load_table

FAKE_TAG = "fake-v0"
RUNTIME = "cpu-fp32"
REGISTER_LOCK = 5_207_003


@dataclass(frozen=True)
class Prepared:
    """One `split_commands` piece of an event: `text` (what the model sees) only when status is `scored`."""

    part: int
    status: str  # scored, masked, skipped or failed
    text: str | None = None
    reason: str | None = None
    unwrap_rule: str | None = None


class Scorer(Protocol):
    tag: str
    runtime: str
    real: bool
    unwrap_version: str | None
    calibration: dict | None

    def prepare(self, kind: str, text: str) -> list[Prepared]: ...

    def logodds(self, texts: list[str]) -> list[float]: ...

    def register(self, engine: Engine) -> None: ...


class FakeScorer:
    """A deterministic log-odds in [-6, 6] from the SHA-256 of the text. It says nothing about authorship."""

    runtime = RUNTIME
    tag = FAKE_TAG  # never a release tag: the real scorer would skip events that already have a score under its tag
    real = False
    unwrap_version = None
    calibration = None

    def prepare(self, kind: str, text: str) -> list[Prepared]:
        return [Prepared(0, "scored", text)]

    def register(self, engine: Engine) -> None:
        return None

    def logodds(self, texts: list[str]) -> list[float]:
        out = []
        for command in texts:
            p = (int.from_bytes(hashlib.sha256(command.encode()).digest()[:4], "big") + 0.5) / 2**32
            out.append(max(-6.0, min(6.0, math.log(p / (1 - p)))))
        return out


class RealScorerUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class ReleaseRecord:
    """What `model_releases` holds for the tag (immutable there)."""

    sha256: str
    scrubber_version: str
    thresholds: dict[str, dict[str, float]]


class RealScorer:
    """`predictor` needs `config`, `thresholds` and `logodds(unit, texts, batch_size)`, like `Predictor`."""

    real = True

    def __init__(
        self,
        *,
        tag: str,
        runtime: str,
        predictor: Any,
        table: UnwrapTable,
        calibration: dict | None,
        record: ReleaseRecord,
        batch_size: int,
    ) -> None:
        self.tag = tag
        self.runtime = runtime
        self.predictor = predictor
        self.table = table
        self.unwrap_version: str | None = table.version
        self.calibration = calibration
        self.params = Params.from_calibration(calibration) if calibration else None
        self.record = record
        self.batch_size = batch_size

    def prepare(self, kind: str, text: str) -> list[Prepared]:
        from rogue_authorship.text import clean, split_commands

        rule = None
        if kind == "shell_c":  # never a typed line
            rule, inner, status = self.table.unwrap(text)
            if status in (FAILED, MARKED) or inner is None:
                return [Prepared(0, "skipped", None, status, rule)]
            text = inner
        pieces = split_commands(text)
        if not pieces:
            return [Prepared(0, "skipped", None, "empty", rule)]
        out = []
        for part, piece in enumerate(pieces):
            cleaned = clean(piece, self.predictor.config)
            out.append(
                Prepared(part, "scored", cleaned, None, rule)
                if cleaned is not None
                else Prepared(part, "masked", None, "mask", rule)
            )
        return out

    def logodds(self, texts: list[str]) -> list[float]:
        """Longest texts last, so a batch pads to similar lengths."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        values = self.predictor.logodds("commands", [texts[i] for i in order], batch_size=self.batch_size)
        out = [0.0] * len(texts)
        for position, i in enumerate(order):
            out[i] = float(values[position])
        return out

    def register(self, engine: Engine) -> None:
        """Record the release, its calibration and the active release; a mismatch with an existing row is fatal."""
        thresholds = json.dumps(self.record.thresholds)
        with engine.begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": REGISTER_LOCK})
            conn.execute(
                text(
                    "INSERT INTO model_releases (tag, sha256, scrubber_version, unwrap_version, thresholds)"
                    " VALUES (:tag, :sha, :scrubber, :unwrap, CAST(:thresholds AS jsonb)) ON CONFLICT DO NOTHING"
                ),
                {
                    "tag": self.tag,
                    "sha": self.record.sha256,
                    "scrubber": self.record.scrubber_version,
                    "unwrap": self.unwrap_version,
                    "thresholds": thresholds,
                },
            )
            stored = conn.execute(
                text(
                    "SELECT sha256, scrubber_version, unwrap_version, thresholds FROM model_releases WHERE tag = :tag"
                ),
                {"tag": self.tag},
            ).one()
            if (stored.sha256, stored.scrubber_version, stored.unwrap_version, stored.thresholds) != (
                self.record.sha256,
                self.record.scrubber_version,
                self.unwrap_version,
                json.loads(thresholds),
            ):
                raise RealScorerUnavailableError(
                    f"the registered release {self.tag} differs from the pinned one (hash, scrubber, unwrap table or"
                    " thresholds): a change needs a new tag"
                )
            calibration_hash = None
            if self.calibration is not None:
                calibration_hash = self.calibration["calibration_hash"]
                added = conn.execute(
                    text(
                        "INSERT INTO calibrations (calibration_hash, tag, calibration)"
                        " VALUES (:hash, :tag, CAST(:calibration AS jsonb)) ON CONFLICT DO NOTHING"
                    ),
                    {"hash": calibration_hash, "tag": self.tag, "calibration": json.dumps(self.calibration)},
                ).rowcount
                if added:
                    self._audit(conn, "calibration.registered", calibration_hash, {"tag": self.tag})
            previous = conn.execute(text("SELECT tag, runtime, calibration_hash FROM active_release")).one_or_none()
            now = (self.tag, self.runtime, calibration_hash)
            if previous is None or tuple(previous) != now:
                conn.execute(
                    text(
                        "INSERT INTO active_release (id, tag, runtime, calibration_hash, activated_at)"
                        " VALUES (1, :tag, :runtime, :hash, now()) ON CONFLICT (id) DO UPDATE"
                        " SET tag = :tag, runtime = :runtime, calibration_hash = :hash, activated_at = now()"
                    ),
                    {"tag": self.tag, "runtime": self.runtime, "hash": calibration_hash},
                )
                detail: dict[str, str | None] = {
                    "tag": self.tag,
                    "runtime": self.runtime,
                    "calibration": calibration_hash,
                }
                if previous is not None:
                    detail |= {"from_tag": previous.tag, "from_runtime": previous.runtime}
                    detail["from_calibration"] = previous.calibration_hash
                self._audit(conn, "release.activated", self.tag, detail)

    @staticmethod
    def _audit(conn: Any, action: str, target: str, detail: dict) -> None:
        conn.execute(
            text(
                "INSERT INTO audit_log (actor_type, action, target_type, target_id, detail)"
                " VALUES ('system', :action, 'model', :target, CAST(:detail AS jsonb))"
            ),
            {"action": action, "target": target, "detail": json.dumps(detail)},
        )


def load_real_scorer(settings: Settings) -> RealScorer:
    from rogue_authorship import UNITS, release
    from rogue_authorship.predict import Predictor
    from rogue_server.models import serving_dir

    tag = settings.rogue_model_release
    pinned = release.pinned(tag)
    scrubber = pinned["scrubber_version"]
    if not scrubber:
        raise ValueError(f"{tag} has no scrubber_version in RELEASES")
    run_dir = serving_dir(tag)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"{run_dir} is missing: the models service prepares it")
    release.verify_run_against_release(run_dir, tag)  # not the in-dir manifest: whoever writes the volume writes that
    table = load_table(tag)
    calibration = load_calibration(tag)
    device = None if settings.rogue_device == "auto" else settings.rogue_device
    predictor = Predictor(run_dir, device, tfidf=False, serving=True)
    if predictor.bf16:
        runtime = "cuda-bf16"
    elif predictor.device.type == "cpu":
        runtime = RUNTIME
    else:
        raise ValueError("this device has no bf16 support, and only cpu-fp32 and cuda-bf16 runtimes exist")
    thresholds = {unit: predictor.thresholds[unit, predictor.names[unit]] for unit in UNITS}
    return RealScorer(
        tag=tag,
        runtime=runtime,
        predictor=predictor,
        table=table,
        calibration=calibration,
        record=ReleaseRecord(pinned["sha256"], scrubber, thresholds),
        batch_size=settings.rogue_score_batch,
    )


def build_scorer(settings: Settings) -> Scorer:
    if settings.rogue_scorer == "fake":
        return FakeScorer()
    try:
        return load_real_scorer(settings)
    except Exception as exc:  # any load failure is a config error (exit 78), not a traceback
        raise RealScorerUnavailableError(f"{type(exc).__name__}: {exc}") from exc
