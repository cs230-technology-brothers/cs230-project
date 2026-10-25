"""The active release as the read API shows it: thresholds, calibration summary and the per-score verdict.

Before the worker has registered a release (`active_release` empty, as with the fake scorer), the tag and runtime its
heartbeat reports stand in, with no thresholds and no calibration.
"""

import math
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ValidationError
from sqlalchemy import Connection, text

from rogue_server.api.shared import ScoreVerdict
from rogue_server.worker.scorer import FAKE_TAG


class Thresholds(BaseModel):
    """P(AI) thresholds of one unit: `alert` and `balanced` (docs/model.md)."""

    alert: float
    balanced: float


class ReleaseThresholds(BaseModel):
    commands: Thresholds | None = None
    windows: Thresholds | None = None


class CalibrationSummary(BaseModel):
    """The numbers of a calibration (ADR 0006); every one is null when the stored JSON lacks it."""

    calibration_hash: str
    created_at: datetime
    k: int | None
    n_min: int | None
    clip: float | None
    kappa: float | None
    rolling_threshold: float | None
    cusum_threshold: float | None
    a_ref: float | None
    alpha: float | None
    fa_count: int | None
    fa_n: int | None
    fa_upper95: float | None
    provisional: bool


class ReleaseRef(BaseModel):
    tag: str
    runtime: str
    fake: bool
    registered: bool
    activated_at: datetime | None
    scrubber_version: str | None
    unwrap_version: str | None
    thresholds: ReleaseThresholds | None
    calibration: CalibrationSummary | None


DEFAULT_K = 10
DEFAULT_CLIP = 10.0


def _pick(raw: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in raw:
            return raw[name]
    return None


def _number(raw: dict[str, Any], *names: str) -> float | None:
    value = _pick(raw, *names)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def _count(raw: dict[str, Any], *names: str) -> int | None:
    value = _number(raw, *names)
    return int(value) if value is not None and value == int(value) else None


def calibration_summary(calibration_hash: str, created_at: datetime, raw: object) -> CalibrationSummary:
    data: dict[str, Any] = raw if isinstance(raw, dict) else {}
    provisional = _pick(data, "provisional")
    return CalibrationSummary(
        calibration_hash=calibration_hash,
        created_at=created_at,
        k=_count(data, "k"),
        n_min=_count(data, "n_min"),
        clip=_number(data, "L", "clip"),
        kappa=_number(data, "kappa", "κ"),
        rolling_threshold=_number(data, "T_R", "t_r", "rolling_threshold"),
        cusum_threshold=_number(data, "h", "cusum_threshold"),
        a_ref=_number(data, "A_ref", "a_ref"),
        alpha=_number(data, "alpha", "α"),
        fa_count=_count(data, "fa_count"),
        fa_n=_count(data, "fa_n"),
        fa_upper95=_number(data, "fa_upper95"),
        provisional=provisional if isinstance(provisional, bool) else True,
    )


def release_thresholds(raw: object) -> ReleaseThresholds | None:
    try:
        return ReleaseThresholds.model_validate(raw)
    except ValidationError:
        return None


ACTIVE_SQL = text(
    "SELECT a.tag, a.runtime, a.activated_at, a.calibration_hash, r.scrubber_version, r.unwrap_version, r.thresholds,"
    " c.calibration, c.created_at AS calibration_created_at"
    " FROM active_release a JOIN model_releases r ON r.tag = a.tag"
    " LEFT JOIN calibrations c ON c.calibration_hash = a.calibration_hash"
)
WORKER_SQL = text(
    "SELECT release_tag, runtime FROM worker_heartbeats WHERE release_tag IS NOT NULL AND runtime IS NOT NULL"
    " ORDER BY beat_at DESC LIMIT 1"
)


def load(conn: Connection) -> ReleaseRef | None:
    """The release every score on a page comes from, or None when nothing has registered or reported one."""
    row = conn.execute(ACTIVE_SQL).one_or_none()
    if row is not None:
        calibration = (
            calibration_summary(row.calibration_hash, row.calibration_created_at, row.calibration)
            if row.calibration_hash is not None and row.calibration_created_at is not None
            else None
        )
        return ReleaseRef(
            tag=row.tag,
            runtime=row.runtime,
            fake=row.tag == FAKE_TAG,
            registered=True,
            activated_at=row.activated_at,
            scrubber_version=row.scrubber_version,
            unwrap_version=row.unwrap_version,
            thresholds=release_thresholds(row.thresholds),
            calibration=calibration,
        )
    reported = conn.execute(WORKER_SQL).one_or_none()
    if reported is None:
        return None
    return ReleaseRef(
        tag=reported.release_tag,
        runtime=reported.runtime,
        fake=reported.release_tag == FAKE_TAG,
        registered=False,
        activated_at=None,
        scrubber_version=None,
        unwrap_version=None,
        thresholds=None,
        calibration=None,
    )


def p_ai(logodds: float) -> float:
    if logodds >= 0:
        return 1.0 / (1.0 + math.exp(-logodds))
    z = math.exp(logodds)
    return z / (1.0 + z)


def score_verdict(logodds: float, thresholds: Thresholds | None) -> ScoreVerdict | None:
    """The same rule as `rogue_authorship.verdict` (that package needs torch, the api image has none)."""
    if thresholds is None:
        return None
    p = p_ai(logodds)
    return "ai" if p >= thresholds.alert else "lean_ai" if p >= thresholds.balanced else "human"
