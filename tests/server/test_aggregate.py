"""The session statistic shared by calibration and the worker."""

import math
from dataclasses import replace

import pytest

from rogue_server import aggregate
from rogue_server.aggregate import Params

PARAMS = Params(k=3, n_min=2, clip=10.0, kappa=1.0, T_R=4.0, h=6.0, A_ref=8.0)


def test_rolling_mean():
    assert aggregate.rolling_mean([1, 2, 3, 4, 5], 3) == [1, 1.5, 2, 3, 4]
    assert aggregate.rolling_mean([], 3) == []
    assert aggregate.rolling_mean([2.0, -2.0], 1) == [2.0, -2.0]


def test_rolling_mean_does_not_drift_after_a_large_value_leaves_the_window():
    """A running sum that adds and subtracts keeps the rounding error of the 1e16 that passed through it."""
    values = [1e16, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert aggregate.rolling_mean(values, 2)[-1] == 1.0
    assert aggregate.rolling_mean(values, 3) == [1e16, 5e15 + 0.5, pytest.approx(1e16 / 3, rel=1e-12), 1.0, 1.0, 1.0]


def test_cusum():
    assert aggregate.cusum([3, -5, 2, 2], 1) == [2, 0, 1, 2]
    assert aggregate.cusum([0.5, 0.5], 1) == [0, 0]


def test_clipping():
    assert aggregate.clipped([math.inf, -math.inf, 30, -0.5], 10) == [10, -10, 10, -0.5]
    with pytest.raises(ValueError, match="NaN"):
        aggregate.clipped([math.nan], 10)


def test_maxima_start_at_n_min():
    # R: 9, 9, 3, 0 and S: 9, 18, 9, 0; only n >= 3 counts
    assert aggregate.maxima([9, 9, -9, -9], k=10, n_min=3, clip=10, kappa=0) == (3.0, 9.0)
    assert aggregate.maxima([9, 9], k=10, n_min=3, clip=10, kappa=0) is None
    assert aggregate.maxima([50, 50, 50], k=2, n_min=1, clip=10, kappa=0) == (10.0, 30.0)


def test_no_alert_before_n_min():
    stat = aggregate.session_stat([9.0], PARAMS)
    assert stat.n == 1 and stat.R == 9.0 and stat.R_max is None and not stat.alerted
    assert aggregate.severity(stat, PARAMS) is None


def test_rolling_mean_alert():
    stat = aggregate.session_stat([-3, -3, 9, 9, 9, -9], PARAMS)
    # clipped R: -3, -3, 1, 5, 9, 3; S: 0, 0, 8 (alerts by CUSUM first, at index 2)
    assert stat.trigger == 2 and stat.by_rolling_mean and stat.R_max == 9.0
    assert stat.mean_logodds == pytest.approx(2.0)
    assert aggregate.severity(stat, PARAMS) == (pytest.approx(1.25), "high")


def test_cusum_only_alert_is_info():
    params = Params(k=10, n_min=2, clip=10.0, kappa=0.0, T_R=5.0, h=6.0, A_ref=8.0)
    stat = aggregate.session_stat([2, 2, 2, 2], params)
    assert stat.trigger == 2 and not stat.by_rolling_mean and stat.S_max == 8
    result = aggregate.severity(stat, params)
    assert result is not None
    margin, level = result
    assert margin < 0 and level == "info"


@pytest.mark.parametrize(("r_max", "level"), [(4.5, "info"), (5.0, "low"), (6.5, "medium"), (8.0, "high")])
def test_severity_levels(r_max, level):
    stat = aggregate.SessionStat(5, r_max, 0, r_max, 0, r_max, 4, True)
    result = aggregate.severity(stat, PARAMS)
    assert result is not None and result[1] == level


def test_severity_rejects_a_bad_reference():
    stat = aggregate.SessionStat(5, 5, 0, 5, 0, 5, 4, True)
    with pytest.raises(ValueError, match="A_ref"):
        aggregate.severity(stat, Params(k=3, n_min=2, clip=10, kappa=1, T_R=4, h=6, A_ref=4))


def test_order_matters_and_recomputing_is_stable():
    human_then_agent = [-5.0] * 10 + [9.0] * 10
    stat = aggregate.session_stat(human_then_agent, PARAMS)
    assert stat.trigger is not None and stat.trigger >= 10
    assert aggregate.session_stat(human_then_agent, PARAMS) == stat
    assert aggregate.session_stat([], PARAMS) == aggregate.SessionStat(0, None, None, None, None, None, None, False)


def test_margin_is_the_distance_past_the_alert_level_in_units_of_the_reference_span():
    assert aggregate.margin(6.0, 4.0, 8.0) == 0.5
    assert aggregate.margin(2.0, 4.0, 8.0) == -0.5
    with pytest.raises(ValueError, match="A_ref"):
        aggregate.margin(5.0, 4.0, 4.0)


def trigger_of(logodds, params):
    trigger = aggregate.session_stat(logodds, params).trigger
    assert trigger is not None
    return trigger


def test_driving_of_a_rolling_alert_is_the_window_ending_at_the_trigger():
    logodds = [2, 2, 2, 9, 9]  # R: 2, 2, 2, 4.33, 6.67
    trigger = trigger_of(logodds, PARAMS)
    assert aggregate.driving(logodds, PARAMS, trigger) == aggregate.Driving(onset=3, start=1, trigger=3, by="rolling")


def test_the_driving_pieces_are_the_positive_ones_of_the_window():
    params = Params(k=4, n_min=2, clip=10.0, kappa=0.0, T_R=1.0, h=600.0, A_ref=8.0)
    logodds = [-9, 6, -2, 0, 6, 6]  # the window ending at the trigger holds a negative and a zero piece
    trigger = trigger_of(logodds, params)
    found = aggregate.driving(logodds, params, trigger)
    window = range(found.start, found.trigger + 1)
    assert aggregate.driving_pieces(logodds, found) == [i for i in window if logodds[i] > 0]
    assert all(logodds[i] > 0 for i in aggregate.driving_pieces(logodds, found))
    assert any(logodds[i] <= 0 for i in window)  # the window is wider than the pieces that drove it


def test_driving_of_a_cusum_alert_is_the_run_that_crossed_h():
    params = Params(k=10, n_min=2, clip=10.0, kappa=0.0, T_R=5.0, h=6.0, A_ref=8.0)
    logodds = [-9, 2, 2, 2, 2]  # S: 0, 2, 4, 6, 8; R never reaches 5
    trigger = trigger_of(logodds, params)
    assert aggregate.driving(logodds, params, trigger) == aggregate.Driving(onset=3, start=1, trigger=3, by="cusum")
    cusum_first = [-3, -3, 9, 9, 9, -9]  # S: 0, 0, 8: the run starts at the trigger itself
    assert aggregate.driving(cusum_first, PARAMS, 2) == aggregate.Driving(onset=2, start=2, trigger=2, by="cusum")


def test_the_onset_can_precede_the_first_piece_that_may_alert():
    params = Params(k=3, n_min=4, clip=10.0, kappa=1.0, T_R=4.0, h=60.0, A_ref=8.0)
    logodds = [9, 9, 9, 9, 9]  # flagged from the first piece, but alerts only from the fourth
    trigger = trigger_of(logodds, params)
    found = aggregate.driving(logodds, params, trigger)
    assert (found.onset, found.trigger, found.by) == (0, 3, "rolling")


def test_a_flag_that_lapsed_does_not_move_the_onset_back():
    logodds = [9, -9, -9, -9, 9, 9, 9, 9]  # R: 9, 0, -3, -3, -3, 3, 3, 3...: flagged only where it holds
    params = Params(k=3, n_min=2, clip=10.0, kappa=20.0, T_R=2.0, h=600.0, A_ref=8.0)
    trigger = trigger_of(logodds, params)
    found = aggregate.driving(logodds, params, trigger)
    assert found.onset > 0 and found.onset <= found.trigger


def test_params_from_calibration():
    calibration = {"k": 10, "n_min": 5, "clip": 10.0, "kappa": 1.5, "T_R": 3.0, "h": 20.0, "A_ref": 8.0, "alpha": 0.01}
    assert Params.from_calibration(calibration) == Params(10, 5, 10.0, 1.5, 3.0, 20.0, 8.0)


# --- apply_policy


def legacy_decision(logodds, params, quarantined):
    """The rule as the worker computed it before policies (frozen copy): (severity, trigger, trigger index, margin)."""
    values = aggregate.clipped(logodds, params.clip)
    rolling, sums = aggregate.rolling_mean(values, params.k), aggregate.cusum(values, params.kappa)
    index = next(
        (i for i in range(params.n_min - 1, len(values)) if rolling[i] >= params.T_R or sums[i] >= params.h), None
    )
    eligible = len(values) >= params.n_min
    r_max = max(rolling[params.n_min - 1 :]) if eligible else None
    level, trigger, at = None, None, None
    if index is not None and r_max is not None:
        value = (r_max - params.T_R) / (params.A_ref - params.T_R)
        if r_max < params.T_R or value < 0.25:
            level = (value, "info")
        else:
            level = (value, "low" if value < 0.5 else "medium" if value < 1 else "high")
        trigger, at = ("rolling" if rolling[index] >= params.T_R else "cusum"), index
    name = level[1] if level else None
    if quarantined > 0:
        name = name if name and aggregate.RANK[name] >= aggregate.RANK["medium"] else "medium"
        trigger = trigger or "scrub_evasion"
    if name is None or trigger is None:
        return None
    return name, trigger, at, level[0] if level else None


def random_sessions(seed: int, count: int):
    import random

    rng = random.Random(seed)
    for _ in range(count):
        n = rng.choice([0, 1, 2, 3, 5, 6, 12, 40, 120])
        mode = rng.choice(["human", "agent", "mixed", "wild"])
        low, high = {"human": (-12, 0.5), "agent": (-1, 12), "mixed": (-9, 9), "wild": (-30, 30)}[mode]
        yield [rng.uniform(low, high) for _ in range(n)], rng.choice([0, 0, 0, 1, 3])


RELEASED = Params(k=10, n_min=5, clip=10.0, kappa=0.828125, T_R=-0.892191, h=20.203121, A_ref=10.0)


@pytest.mark.parametrize("params", [RELEASED, PARAMS, Params(3, 2, 10.0, 0.0, 0.0, 6.0, 8.0)])
def test_apply_policy_with_the_default_switches_is_the_pre_policy_rule(params):
    for logodds, quarantined in random_sessions(7, 600):
        got = aggregate.apply_policy(logodds, params, quarantined)
        want = legacy_decision(logodds, params, quarantined)
        if want is None:
            assert got.severity is None and got.trigger is None
        else:
            assert (got.severity, got.trigger, got.trigger_index, got.margin) == want  # exact, no approx


def test_apply_policy_names_the_trigger_and_keeps_the_scrub_floor():
    quiet = [-8.0] * 6
    found = aggregate.apply_policy(quiet, RELEASED, scrub_quarantined=2)
    assert (found.severity, found.trigger, found.trigger_index) == ("medium", "scrub_evasion", None)
    loud = aggregate.apply_policy([10.0] * 6, RELEASED, scrub_quarantined=2)
    assert (loud.severity, loud.trigger, loud.trigger_index) == ("high", "rolling", 4)
    assert aggregate.apply_policy([-8.0] * 12, RELEASED).severity is None


def test_the_switches_turn_triggers_off():
    agent = [10.0] * 6
    no_rolling = aggregate.apply_policy(agent, replace(RELEASED, rolling=False))
    assert (no_rolling.trigger, no_rolling.severity) == ("cusum", "info")  # severity comes from the rolling margin
    no_cusum = aggregate.apply_policy(agent, replace(RELEASED, cusum=False))
    assert (no_cusum.trigger, no_cusum.severity) == ("rolling", "high")
    off = replace(RELEASED, rolling=False, cusum=False, scrub_evasion=False)
    assert aggregate.apply_policy(agent, off, scrub_quarantined=3).severity is None
    quiet_scrub = replace(RELEASED, scrub_evasion=False)
    assert aggregate.apply_policy([-8.0] * 6, quiet_scrub, scrub_quarantined=3).severity is None


def test_bands_move_the_severity_levels():
    stat = aggregate.SessionStat(5, 5.0, 0, 5.0, 0, 5.0, 4, True)
    narrow = Params(3, 2, 10.0, 1.0, 4.0, 6.0, 8.0, bands=(0.1, 0.2, 0.3))
    assert aggregate.severity(stat, PARAMS) == (pytest.approx(0.25), "low")
    assert aggregate.severity(stat, narrow) == (pytest.approx(0.25), "medium")
