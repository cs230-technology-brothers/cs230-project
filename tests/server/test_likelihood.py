"""The session-level AI-likelihood bands: the cut-offs, the band and the Overview bucket."""

import re
from pathlib import Path

import pytest

from rogue_server import likelihood
from rogue_server.likelihood import bucket_of, session_band


def band(**over: float | int | None) -> likelihood.Band | None:
    base = {"n_kept": 10, "n_min": 3, "rolling_max": 0.0, "rolling_threshold": 2.0, "cusum_max": 0.0}
    base |= {"cusum_threshold": 6.0, "a_ref": 4.0}
    return session_band(**(base | over))  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("rolling_max", "expected"),
    [
        (4.0, "very_likely"),
        (3.0, "very_likely"),
        (2.99, "likely"),
        (2.5, "likely"),
        (2.49, "unclear"),
        (2.0, "unclear"),
    ],
)
def test_margin_cut_offs(rolling_max: float, expected: str) -> None:
    assert band(rolling_max=rolling_max) == expected


def test_never_reaching_the_alert_level_is_unlikely_and_a_cusum_crossing_alone_is_unclear() -> None:
    assert band(rolling_max=1.99) == "unlikely"
    assert band(rolling_max=1.0, cusum_max=5.9) == "unlikely"
    assert band(rolling_max=1.0, cusum_max=6.0) == "unclear"


@pytest.mark.parametrize(
    "over",
    [
        {"n_kept": 0},
        {"n_kept": None},
        {"n_kept": 2},  # under n_min
        {"n_min": None},
        {"rolling_max": None},
        {"rolling_threshold": None},
        {"a_ref": None},
        {"a_ref": 2.0},  # not above T_R
    ],
)
def test_no_band_without_enough_scored_commands_or_a_calibration(over: dict) -> None:
    assert band(**over) is None
    assert bucket_of(band(**over)) == "too_short"


def test_buckets() -> None:
    assert [bucket_of(b) for b in ("very_likely", "likely", "unclear", "unlikely", None)] == [
        "ai_like",
        "ai_like",
        "unclear",
        "human_like",
        "too_short",
    ]


def test_the_web_uses_the_same_cut_offs() -> None:
    """web/src/lib/likelihood.ts spells the cut-offs out; this fails when either side moves alone."""
    source = Path(__file__).parents[2] / "web/src/lib/likelihood.ts"
    if not source.exists():
        pytest.skip("web/ is not in this checkout")
    found = re.search(r"margin >= ([\d.]+) \? \"very_likely\" : margin >= ([\d.]+) \? \"likely\"", source.read_text())
    assert found, "bandOf() in likelihood.ts changed shape; update this test"
    assert (float(found.group(1)), float(found.group(2))) == (likelihood.VERY_LIKELY_MARGIN, likelihood.AI_LIKE_MARGIN)
