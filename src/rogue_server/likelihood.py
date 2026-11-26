"""The session-level AI-likelihood bands, in one place (web/src/lib/likelihood.ts mirrors them; the Overview response
exposes the cut-offs so the UI can check it did not drift).

A session's band comes from its rolling-mean margin `(R_max - T_R) / (A_ref - T_R)`: from `VERY_LIKELY_MARGIN` very
likely, from `AI_LIKE_MARGIN` likely, above zero unclear; a CUSUM-only crossing is unclear; never reaching the alert
level is unlikely. Fewer than `n_min` scored commands has no band. Pure Python.
"""

from typing import Literal

from rogue_server.aggregate import margin

AI_LIKE_MARGIN = 0.25
VERY_LIKELY_MARGIN = 0.5

Band = Literal["very_likely", "likely", "unclear", "unlikely"]
# The Overview's four buckets: the two AI-like bands together, and every session without a band as `too_short`.
Bucket = Literal["ai_like", "unclear", "human_like", "too_short"]
BUCKETS: tuple[Bucket, ...] = ("ai_like", "unclear", "human_like", "too_short")


def band_of_margin(value: float) -> Band:
    return "very_likely" if value >= VERY_LIKELY_MARGIN else "likely" if value >= AI_LIKE_MARGIN else "unclear"


def session_band(
    *,
    n_kept: int | None,
    n_min: int | None,
    rolling_max: float | None,
    rolling_threshold: float | None,
    cusum_max: float | None,
    cusum_threshold: float | None,
    a_ref: float | None,
) -> Band | None:
    """The band of a session's latest score, or None when it has none (too few scored commands, not scored yet, or no
    calibration to judge against)."""
    if not n_kept or n_min is None or n_kept < n_min or rolling_threshold is None or rolling_max is None:
        return None
    if a_ref is None or a_ref <= rolling_threshold:
        return None
    if rolling_max >= rolling_threshold:
        return band_of_margin(margin(rolling_max, rolling_threshold, a_ref))
    if cusum_threshold is not None and cusum_max is not None and cusum_max >= cusum_threshold:
        return "unclear"
    return "unlikely"


def bucket_of(band: Band | None) -> Bucket:
    if band is None:
        return "too_short"
    return "ai_like" if band in ("very_likely", "likely") else "unclear" if band == "unclear" else "human_like"
