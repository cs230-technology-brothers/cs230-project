"""The session statistic and alert rule (architecture.md section 5, ADR 0006), shared by the offline calibration and
the worker, so both compute exactly the same numbers. Pure Python.

Input is the log-odds of a session's kept pieces in `(seq, part)` order: masked, nested, unscored, failed and
quarantined pieces are left out by the caller. Each log-odds is clipped to +-`clip`, then

- rolling mean `R_n` = mean of the last `k` clipped log-odds (of all of them while n < k);
- CUSUM `S_n = max(0, S_{n-1} + l_n - kappa)`, `S_0 = 0`.

A session alerts at the first n >= n_min with `R_n >= T_R` or `S_n >= h`. `Policy` holds the constants and the
switches of that rule, and `apply_policy` turns a session's log-odds into an alert decision (the worker and the policy
preview both call it).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

SEVERITIES = ("info", "low", "medium", "high")
RANK = {name: i for i, name in enumerate(SEVERITIES)}
SCRUB_EVASION_FLOOR = "medium"
DEFAULT_BANDS = (0.25, 0.5, 1.0)
CALIBRATED = ("k", "n_min", "clip", "kappa", "T_R", "h", "A_ref")


@dataclass(frozen=True)
class Policy:
    """The constants and switches of the rule. The first seven are the calibration file's fields of the same names;
    `clip` and `A_ref` come from the calibration and are never edited. The defaults are the released rule."""

    k: int
    n_min: int
    clip: float
    kappa: float
    T_R: float  # noqa: N815 (the design's name)
    h: float
    A_ref: float  # noqa: N815
    bands: tuple[float, float, float] = DEFAULT_BANDS  # margin cut-offs of low, medium and high
    rolling: bool = True
    cusum: bool = True
    scrub_evasion: bool = True

    @classmethod
    def from_calibration(cls, calibration: dict) -> "Policy":
        return cls(**{name: calibration[name] for name in CALIBRATED})


Params = Policy


@dataclass(frozen=True)
class SessionStat:
    """The statistic of one session. Maxima and the trigger only count pieces n >= n_min (None before)."""

    n: int  # kept pieces
    R: float | None  # noqa: N815 (latest R_n)
    S: float | None  # noqa: N815 (latest S_n)
    R_max: float | None  # noqa: N815
    S_max: float | None  # noqa: N815
    mean_logodds: float | None  # the classic session row (unclipped mean), stored for comparison, never alerts
    trigger: int | None  # 0-based index of the piece where the session first alerts
    by_rolling_mean: bool  # R reached T_R at some n >= n_min (False: a CUSUM-only alert, or none)

    @property
    def alerted(self) -> bool:
        return self.trigger is not None


def clipped(logodds: Sequence[float], clip: float) -> list[float]:
    if any(math.isnan(x) for x in logodds):
        raise ValueError("a log-odds is NaN")
    return [max(-clip, min(clip, float(x))) for x in logodds]


def rolling_mean(values: Sequence[float], k: int) -> list[float]:
    """R_n for n = 1..len(values): the mean of the last min(n, k) values. Each window is summed exactly (`fsum`): a
    running sum that adds and subtracts drifts, so a long session's mean would depend on what came before."""
    return [math.fsum(values[max(0, n - k + 1) : n + 1]) / min(n + 1, k) for n in range(len(values))]


def cusum(values: Sequence[float], kappa: float) -> list[float]:
    """S_n = max(0, S_{n-1} + value_n - kappa), S_0 = 0."""
    out, s = [], 0.0
    for value in values:
        s = max(0.0, s + value - kappa)
        out.append(s)
    return out


def maxima(logodds: Sequence[float], k: int, n_min: int, clip: float, kappa: float) -> tuple[float, float] | None:
    """(max R_n, max S_n) over n >= n_min, the calibration's M_R and M_S; None for fewer than n_min pieces."""
    if len(logodds) < n_min:
        return None
    values = clipped(logodds, clip)
    return max(rolling_mean(values, k)[n_min - 1 :]), max(cusum(values, kappa)[n_min - 1 :])


def session_stat(logodds: Sequence[float], params: Policy) -> SessionStat:
    """Recompute a session's statistic from all its kept log-odds (cheap, so the worker redoes it on every pass)."""
    values = clipped(logodds, params.clip)
    rolling, sums = rolling_mean(values, params.k), cusum(values, params.kappa)
    trigger = next(
        (
            i
            for i in range(params.n_min - 1, len(values))
            if (params.rolling and rolling[i] >= params.T_R) or (params.cusum and sums[i] >= params.h)
        ),
        None,
    )
    eligible = len(values) >= params.n_min
    return SessionStat(
        n=len(values),
        R=rolling[-1] if values else None,
        S=sums[-1] if values else None,
        R_max=max(rolling[params.n_min - 1 :]) if eligible else None,
        S_max=max(sums[params.n_min - 1 :]) if eligible else None,
        mean_logodds=math.fsum(logodds) / len(logodds) if logodds else None,
        trigger=trigger,
        by_rolling_mean=eligible and params.rolling and max(rolling[params.n_min - 1 :]) >= params.T_R,
    )


def severity(stat: SessionStat, params: Policy) -> tuple[float, str] | None:
    """(margin, level) of an alerting session; None if it does not alert.

    margin = (R_max - T_R) / (A_ref - T_R). Level (cut-offs `params.bands`, 0.25 / 0.5 / 1 by default): info below the
    first or for a CUSUM-only alert, low below the second, medium below the third, high from there. The worker keeps
    the highest level while an alert is open.
    """
    if not stat.alerted or stat.R_max is None:
        return None
    value = margin(stat.R_max, params.T_R, params.A_ref)
    low, medium, high = params.bands
    if not stat.by_rolling_mean or value < low:
        return value, "info"
    return value, "low" if value < medium else "medium" if value < high else "high"


def max_severity(a: str, b: str) -> str:
    return a if RANK[a] >= RANK[b] else b


@dataclass(frozen=True)
class Decision:
    """What a policy says about a session: no alert (severity None) or a severity, its trigger and the statistic."""

    severity: str | None
    trigger: Literal["rolling", "cusum", "scrub_evasion"] | None
    trigger_index: int | None  # 0-based index into the kept pieces; None for scrub evasion and for no alert
    margin: float | None
    stat: SessionStat


def apply_policy(logodds: Sequence[float], policy: Policy, scrub_quarantined: int = 0) -> Decision:
    """The alert a session's kept log-odds and its count of quarantined events call for under `policy`.

    A scrub-evasion session (any quarantined event, switch on) alerts at least `medium` whatever the model says.
    """
    stat = session_stat(logodds, policy)
    level = severity(stat, policy)
    trigger: Literal["rolling", "cusum", "scrub_evasion"] | None = None
    index = None
    if level is not None and stat.trigger is not None:
        at_trigger = rolling_mean(clipped(logodds, policy.clip), policy.k)[stat.trigger]
        trigger, index = ("rolling" if policy.rolling and at_trigger >= policy.T_R else "cusum"), stat.trigger
    name = level[1] if level else None
    if policy.scrub_evasion and scrub_quarantined > 0:
        name = max_severity(name, SCRUB_EVASION_FLOOR) if name else SCRUB_EVASION_FLOOR
        trigger = trigger or "scrub_evasion"
    if name is None or trigger is None:
        return Decision(None, None, None, level[0] if level else None, stat)
    return Decision(name, trigger, index, level[0] if level else None, stat)


def margin(r_max: float, t_r: float, a_ref: float) -> float:
    """(R_max - T_R) / (A_ref - T_R): how far past the alert level the rolling mean got (negative: never reached it)."""
    if a_ref <= t_r:
        raise ValueError("A_ref must be above T_R (such a calibration is rejected)")
    return (r_max - t_r) / (a_ref - t_r)


@dataclass(frozen=True)
class Driving:
    """The pieces behind an alert, as 0-based indexes into the kept pieces: `start..trigger` drove it."""

    onset: int  # first piece of the flagged stretch that holds the trigger (n_min not applied)
    start: int  # first driving piece: the rolling window's start, or the start of the CUSUM run that crossed h
    trigger: int
    by: Literal["rolling", "cusum"]


def driving_pieces(logodds: Sequence[float], found: Driving) -> list[int]:
    """The pieces of `start..trigger` that pushed the statistic up (log-odds above 0), as 0-based indexes.

    The rolling window or CUSUM run also holds human-like pieces; marking those as "what drove the alert" would blame
    commands the model rated Unlikely.
    """
    return [i for i in range(found.start, found.trigger + 1) if logodds[i] > 0]


def driving(logodds: Sequence[float], params: Policy, trigger: int) -> Driving:
    """What drove the alert that fired at piece `trigger` (`SessionStat.trigger`).

    `by` follows the worker's rule (rolling mean when it is at its level, else CUSUM). The onset is where the
    contiguous stretch with R >= T_R or S >= h that reaches the trigger began, so it can precede the first piece
    that may alert (n_min).
    """
    values = clipped(logodds, params.clip)
    rolling, sums = rolling_mean(values, params.k), cusum(values, params.kappa)
    onset = trigger
    while onset > 0 and (
        (params.rolling and rolling[onset - 1] >= params.T_R) or (params.cusum and sums[onset - 1] >= params.h)
    ):
        onset -= 1
    if params.rolling and rolling[trigger] >= params.T_R:
        return Driving(onset, max(0, trigger - params.k + 1), trigger, "rolling")
    start = trigger
    while start > 0 and sums[start - 1] > 0:
        start -= 1
    return Driving(onset, start, trigger, "cusum")
