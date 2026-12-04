"""Detection policy validation, sealing and the sealed presets file (no database)."""

import json
import math
from pathlib import Path

import pytest

from rogue_authorship.release import DEFAULT_RELEASE
from rogue_server import policy
from rogue_server.aggregate import Policy
from rogue_server.calibration import load_calibration
from rogue_server.calibration import presets as presets_module

CAL = load_calibration(DEFAULT_RELEASE) or {}
BALANCED = policy.balanced_values(CAL)


def codes(values: dict, which: str = "warnings") -> set[str]:
    found = policy.validate(values, CAL)
    return {i.code for i in getattr(found, which)}


def with_(**changes: object) -> dict:
    return {**BALANCED, **changes}


def test_the_released_calibration_is_unchanged_by_the_presets_file() -> None:
    assert CAL["calibration_hash"].startswith("1dd108bf")  # load_calibration re-checked the hash


def test_balanced_is_the_calibration_byte_for_byte() -> None:
    loaded = presets_module.load_presets(DEFAULT_RELEASE, CAL)
    assert loaded is not None
    balanced = loaded["presets"]["balanced"]
    assert balanced["basis"] == "calibrated"
    assert balanced["values"] == BALANCED
    assert json.dumps(balanced["values"], sort_keys=True) == json.dumps(BALANCED, sort_keys=True)
    assert policy.policy_of(balanced["values"], CAL) == Policy.from_calibration(CAL)


def test_the_other_presets_are_estimated_and_valid() -> None:
    loaded = presets_module.load_presets(DEFAULT_RELEASE, CAL)
    assert loaded is not None
    for name in ("sensitive", "conservative"):
        entry = loaded["presets"][name]
        assert entry["basis"] == "estimated" and entry["one_liner"]
        assert bool(entry["metrics"]) == (DEFAULT_RELEASE == presets_module.METRICS_TAG)
        assert policy.validate(entry["values"], CAL).ok
        assert entry["values"]["kappa"] == CAL["kappa"]
    assert loaded["presets"]["conservative"]["values"]["T_R"] == 0.0  # clamped


def test_the_presets_file_is_what_the_recipe_writes() -> None:
    path = presets_module.path_of(DEFAULT_RELEASE)
    assert json.loads(path.read_text()) == presets_module.build(CAL)


def test_the_presets_file_is_sealed_and_bound_to_its_calibration(tmp_path: Path) -> None:
    data = presets_module.build(CAL)
    (tmp_path / f"{DEFAULT_RELEASE}.presets.json").write_text(json.dumps(data))
    assert presets_module.load_presets(DEFAULT_RELEASE, CAL, tmp_path) is not None
    data["presets"]["sensitive"]["values"]["n_min"] = 1
    (tmp_path / f"{DEFAULT_RELEASE}.presets.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="presets_hash"):
        presets_module.load_presets(DEFAULT_RELEASE, CAL, tmp_path)
    other = {**CAL, "calibration_hash": "0" * 64}
    (tmp_path / f"{DEFAULT_RELEASE}.presets.json").write_text(json.dumps(presets_module.build(CAL)))
    with pytest.raises(ValueError, match="another calibration"):
        presets_module.load_presets(DEFAULT_RELEASE, other, tmp_path)


def test_a_release_without_a_presets_file_has_none(tmp_path: Path) -> None:
    assert presets_module.load_presets(DEFAULT_RELEASE, CAL, tmp_path) is None


def test_the_released_values_pass_with_one_known_warning() -> None:
    found = policy.validate(BALANCED, CAL)
    assert found.ok and {w.code for w in found.warnings} == {"t_r_negative"}


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"k": 0}, "k_range"),
        ({"k": 51}, "k_range"),
        ({"k": 2.5}, "k_range"),
        ({"k": True}, "k_range"),
        ({"n_min": 0}, "n_min_range"),
        ({"n_min": 51}, "n_min_range"),
        ({"T_R": -10.0}, "t_r_range"),
        ({"T_R": 10.0}, "t_r_range"),
        ({"T_R": math.nan}, "t_r_range"),
        ({"T_R": math.inf}, "t_r_range"),
        ({"T_R": True}, "t_r_range"),
        ({"T_R": "1"}, "t_r_range"),
        ({"h": 0}, "h_range"),
        ({"h": 200.5}, "h_range"),
        ({"h": -math.inf}, "h_range"),
        ({"kappa": 10.0}, "kappa_range"),
        ({"kappa": -10.0}, "kappa_range"),
        ({"bands": [0.5, 0.25, 1.0]}, "bands_order"),
        ({"bands": [0.0, 0.5, 1.0]}, "bands_order"),
        ({"bands": [0.25, 0.5]}, "bands_order"),
        ({"bands": [0.25, 0.5, math.nan]}, "bands_order"),
        ({"cusum": 1}, "switch_type"),
        ({"rolling": None}, "switch_type"),
    ],
)
def test_hard_errors_block_saving(changes: dict, code: str) -> None:
    found = policy.validate(with_(**changes), CAL)
    assert not found.ok and code in {e.code for e in found.errors}


def test_a_candidate_needs_exactly_the_editable_fields() -> None:
    assert codes({k: v for k, v in BALANCED.items() if k != "h"}, "errors") == {"fields"}
    assert codes({**BALANCED, "clip": 5.0}, "errors") == {"fields"}  # clip and A_ref are not editable


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"k": 4}, "k_small"),
        ({"k": 31}, "k_large"),
        ({"n_min": 2}, "n_min_small"),
        ({"n_min": 11}, "n_min_large"),
        ({"T_R": -3.5}, "t_r_very_low"),
        ({"T_R": 5.5}, "t_r_high"),
        ({"h": 9.0}, "h_single_command"),
        ({"h": 61.0}, "h_large"),
        ({"kappa": 0.0}, "kappa_nonpositive"),
        ({"kappa": 1.0}, "kappa_changed"),
        ({"bands": [0.25, 0.5, 1.5]}, "high_unreachable"),
        ({"rolling": False}, "rolling_off"),
        ({"cusum": False}, "cusum_off"),
        ({"scrub_evasion": False}, "scrub_evasion_off"),
        ({"rolling": False, "cusum": False, "scrub_evasion": False}, "detection_off"),
        ({"T_R": -0.5, "n_min": 4}, "sensitive_combination"),
        ({"h": 12.0, "n_min": 4}, "two_commands_alert"),
    ],
)
def test_warnings_need_an_acknowledgement(changes: dict, code: str) -> None:
    found = policy.validate(with_(**changes), CAL)
    assert found.ok and code in {w.code for w in found.warnings}


def test_detection_off_is_a_single_warning_not_three() -> None:
    off = with_(rolling=False, cusum=False, scrub_evasion=False)
    assert {"rolling_off", "cusum_off", "scrub_evasion_off"}.isdisjoint(codes(off))


def test_messages_are_fixed_text() -> None:
    found = policy.validate(with_(k=999, T_R=123.456), CAL)
    assert found.errors and all("999" not in e.message and "123" not in e.message for e in found.errors)


def test_the_policy_hash_covers_every_defining_field() -> None:
    def h(
        calibration: str = "a" * 64,
        scope: str | None = None,
        version: int = 1,
        preset: str = "balanced",
        values: dict | None = None,
    ) -> str:
        return policy.policy_hash(
            base_calibration_hash=calibration,
            scope=scope,
            version=version,
            preset=preset,
            values=values or BALANCED,
        )

    ref = h()
    assert ref == h()
    others = [h(calibration="b" * 64), h(scope="group-1"), h(version=2), h(preset="advanced"), h(values=with_(k=11))]
    assert ref not in others and len(set(others)) == len(others)
