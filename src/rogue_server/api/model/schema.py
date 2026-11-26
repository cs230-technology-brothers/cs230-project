"""Model view schemas: the active release, the queue and the scoring worker."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from rogue_server.api.release import CalibrationSummary, ReleaseRef, ReleaseThresholds


class QueueStatus(BaseModel):
    queued: int
    running: int
    failed: int
    oldest_queued_age_s: float | None


class WorkerStatus(BaseModel):
    """`none` means no scoring worker has a live heartbeat row; `stale` that the newest beat is over a minute old."""

    status: Literal["ok", "stale", "none"]
    workers: int
    heartbeat_age_s: float | None
    release_tag: str | None
    runtime: str | None
    model_loaded: bool
    matches_release: bool | None


class ModelStatus(BaseModel):
    release: ReleaseRef | None
    alerts_enabled: bool
    queue: QueueStatus
    worker: WorkerStatus


class ReleaseEntry(BaseModel):
    tag: str
    sha256: str
    scrubber_version: str
    unwrap_version: str
    thresholds: ReleaseThresholds | None
    created_at: datetime
    active: bool
    active_calibration_hash: str | None
    calibrations: list[CalibrationSummary]


class ReleaseList(BaseModel):
    items: list[ReleaseEntry]
