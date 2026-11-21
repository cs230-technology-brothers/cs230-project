import json
import math
import random
from fractions import Fraction

import pandas as pd
import pytest

from rogue_server.aggregate import Params, maxima
from rogue_server.calibration import (
    FILES,
    above,
    check,
    clopper_pearson_upper,
    hash_of,
    load_calibration,
    seal,
    upper_threshold,
)
from rogue_server.calibration.__main__ import assign_parts, calibrate, report

TAG = "authorship-20261024-131347"


def exact_cdf(k: int, n: int, p: float) -> float:
    q = Fraction(p)
    return float(sum(math.comb(n, i) * q**i * (1 - q) ** (n - i) for i in range(k + 1)))


# --- Clopper-Pearson


@pytest.mark.parametrize("n", [1, 12, 33, 149, 1000])
def test_cp_zero_events_is_closed_form(n):
    assert clopper_pearson_upper(0, n) == pytest.approx(1 - 0.05 ** (1 / n), abs=1e-12)


def test_cp_all_events_is_one():
    assert clopper_pearson_upper(7, 7) == 1.0


@pytest.mark.parametrize(("k", "n"), [(1, 10), (3, 40), (5, 100), (12, 300)])
def test_cp_upper_solves_the_binomial_tail(k, n):
    upper = clopper_pearson_upper(k, n)
    assert exact_cdf(k, n, upper) == pytest.approx(0.05, abs=1e-9)
    assert k / n < upper < 1


def test_cp_known_value():
    # scipy.stats.beta.ppf(0.95, 2, 9)
    assert clopper_pearson_upper(1, 10) == pytest.approx(0.394163, abs=1e-6)


def test_cp_matches_scipy():
    beta = pytest.importorskip("scipy.stats").beta
    for k, n in [(0, 5), (2, 50), (9, 200), (40, 2000)]:
        assert clopper_pearson_upper(k, n) == pytest.approx(beta.ppf(0.95, k + 1, n - k), abs=1e-9)


def test_cp_rejects_bad_counts():
    for k, n in [(0, 0), (-1, 5), (6, 5)]:
        with pytest.raises(ValueError):
            clopper_pearson_upper(k, n)


def test_cp_149_sessions_is_the_first_n_under_two_percent():
    assert clopper_pearson_upper(0, 148) > 0.02 >= clopper_pearson_upper(0, 149)


# --- threshold selection


def test_above_is_strictly_above_with_six_places():
    for value in [-0.8921915, 0.0, 1.0, 2.5000001, -3.0, 9.999999]:
        t = above(value)
        assert t > value and round(t, 6) == t and t - value <= 1e-6 + 1e-12


def test_small_sample_threshold_is_just_above_the_maximum():
    t, m = upper_threshold([0.1, -2.0, 0.3, 0.25], 0.005)
    assert m == 0 and 0.3 < t <= 0.300001


def test_large_sample_threshold_allows_floor_tail_n():
    values = [float(i) for i in range(1000)]
    t, m = upper_threshold(values, 0.005)
    assert m == 5 and sum(v >= t for v in values) == 5 and 994 < t < 995


def test_threshold_bounds_the_alert_rate_with_ties():
    rng = random.Random(0)
    for n in [50, 199, 200, 1000, 5000]:
        values = [round(rng.gauss(0, 1), 2) for _ in range(n)]
        t, m = upper_threshold(values, 0.005)
        assert sum(v >= t for v in values) <= m == math.floor(0.005 * n)


def test_threshold_rejects_empty_and_bad_tail():
    with pytest.raises(ValueError):
        upper_threshold([], 0.005)
    with pytest.raises(ValueError):
        upper_threshold([1.0], 0.0)


# --- the recipe on synthetic sessions


def synthetic(seed: int, ai_mean: float = 4.0) -> list[dict]:
    rng = random.Random(seed)
    sessions = []
    for i in range(400):
        label = int(i % 2)
        mean = ai_mean if label else -3.0
        n = rng.randint(3, 40)
        lo = [rng.gauss(mean, 2.0) for _ in range(n)]
        sessions.append(
            {"source": f"s{label}", "label": label, "part": ("calibrate", "report")[i % 4 // 2], "logodds": lo}
        )
    return sessions


def test_calibrate_on_synthetic_sessions():
    sessions = synthetic(0)
    fit = calibrate(sessions, k=10, n_min=5, clip=10.0, alpha=0.01)
    assert -3.0 < fit["kappa"] < 4.0
    assert fit["A_ref"] > fit["T_R"]
    cal_human = [s for s in sessions if s["part"] == "calibrate" and s["label"] == 0]
    stats = [m for s in cal_human if (m := maxima(s["logodds"], 10, 5, 10.0, fit["kappa"]))]
    assert len(stats) == fit["n_human"] < 200 and fit["sample_maximum"]
    assert all(r < fit["T_R"] and s < fit["h"] for r, s in stats)

    params = Params(10, 5, 10.0, fit["kappa"], fit["T_R"], fit["h"], fit["A_ref"])
    out = report(sessions, params)
    eligible = [s for s in sessions if s["part"] == "report" and len(s["logodds"]) >= 5]
    assert out["human"]["all"]["n"] + out["ai"]["all"]["n"] == len(eligible)
    assert out["ai"]["all"]["rate"] > 0.95 and out["human"]["all"]["rate"] < 0.2
    assert sum(cell["n"] for key, cell in out["human"].items() if key.startswith("length:")) == out["human"]["all"]["n"]


def test_calibrate_is_deterministic():
    assert calibrate(synthetic(1), 10, 5, 10.0, 0.01) == calibrate(synthetic(1), 10, 5, 10.0, 0.01)


def test_calibrate_rejects_a_ref_not_above_t_r():
    with pytest.raises(SystemExit, match="A_ref"):
        calibrate(synthetic(2, ai_mean=-3.0), 10, 5, 10.0, 0.01)


def test_assign_parts_keeps_components_whole_and_is_seeded():
    rows = pd.DataFrame(
        {
            "label": [0] * 6 + [1] * 6,
            "source": ["a"] * 6 + ["b"] * 6,
            "component": ["c1", "c1", "c2", "c3", "c3", "c4", "d1", "d2", "d2", "d3", "d4", "d5"],
            "split": "dev",
        }
    )
    parts = assign_parts(rows, "dev-half", seed=0)
    assert rows.assign(part=parts).groupby("component")["part"].nunique().max() == 1
    assert set(parts) == {"calibrate", "report"}
    assert parts.equals(assign_parts(rows, "dev-half", seed=0))
    test_parts = assign_parts(rows.assign(split=["dev", "test"] * 6), "test", seed=0)
    assert list(test_parts[:2]) == ["calibrate", "report"]


# --- loader


def sealed(**changes) -> dict:
    data = json.loads((FILES / f"{TAG}.json").read_text())
    data.pop("calibration_hash")
    return seal({**data, **changes})


def write(tmp_path, data: dict, tag: str = TAG):
    (tmp_path / f"{tag}.json").write_text(json.dumps(data))


def test_committed_calibration_loads_and_is_consistent():
    data = load_calibration(TAG)
    assert data is not None and data["calibration_hash"] == hash_of(data)
    assert data["k"] == 10 and data["n_min"] == 5 and data["clip"] == 10 and data["alpha"] == 0.01
    assert data["A_ref"] > data["T_R"]
    assert data["fa_upper95"] == round(clopper_pearson_upper(data["fa_count"], data["fa_n"]), 6)
    assert data["provisional"] == (data["fa_upper95"] > 0.02)
    params = Params.from_calibration(data)
    assert (params.T_R, params.h, params.kappa) == (data["T_R"], data["h"], data["kappa"])


def test_missing_calibration_is_none(tmp_path):
    assert load_calibration(TAG, tmp_path) is None


@pytest.mark.parametrize("tag", ["", "../etc/passwd", "a/b", ".hidden", "x y"])
def test_loader_rejects_bad_tags(tmp_path, tag):
    with pytest.raises(ValueError):
        load_calibration(tag, tmp_path)


def test_loader_rejects_an_edited_file(tmp_path):
    data = sealed()
    data["T_R"] += 1
    write(tmp_path, data)
    with pytest.raises(ValueError, match="calibration_hash"):
        load_calibration(TAG, tmp_path)


def test_loader_rejects_another_tag(tmp_path):
    write(tmp_path, sealed(tag="authorship-other"))
    with pytest.raises(ValueError, match="says it is for"):
        load_calibration(TAG, tmp_path)


@pytest.mark.parametrize(
    "changes",
    [{"A_ref": -5.0}, {"k": True}, {"k": 0}, {"alpha": 1.5}, {"fa_count": 99}, {"schema": 2}, {"provisional": 1}],
)
def test_check_rejects_invalid_content(changes):
    with pytest.raises(ValueError):
        check(sealed(**changes))


def test_check_rejects_missing_keys():
    data = sealed()
    del data["h"]
    with pytest.raises(ValueError, match="'h'"):
        check(seal({k: v for k, v in data.items() if k != "calibration_hash"}))


def test_hash_ignores_key_order():
    data = sealed()
    assert hash_of(dict(reversed(list(data.items())))) == data["calibration_hash"]
