"""Detection policies (architecture.md, "Detection policies"): the editable settings of the alert rule, their
validation and their sealing. Pure Python, no database.

A policy is a set of `VALUES` on top of a calibration (which fixes `clip`, `A_ref`, the model release and the scrubber).
`validate` returns hard errors (the policy cannot be saved) and warnings (it can, once the caller acknowledges their
codes). Messages are fixed text; they never echo input.
"""

import hashlib
import math
from dataclasses import dataclass
from typing import Any

from rogue_server.aggregate import DEFAULT_BANDS, Policy
from rogue_server.calibration import canonical

PRESETS = ("sensitive", "balanced", "conservative")
KINDS = (*PRESETS, "advanced")
VALUE_FIELDS = ("k", "n_min", "T_R", "h", "kappa", "bands", "rolling", "cusum", "scrub_evasion")
SWITCHES = ("rolling", "cusum", "scrub_evasion")
CONFIRM_DETECTION_OFF = "turn off detection"
NOTE_MAX = 500

K_RANGE = (1, 50)
N_MIN_RANGE = (1, 50)
H_MAX = 200.0


@dataclass(frozen=True)
class Issue:
    field: str
    code: str
    message: str


@dataclass(frozen=True)
class Validation:
    errors: list[Issue]
    warnings: list[Issue]

    @property
    def ok(self) -> bool:
        return not self.errors


def values_of(policy: Policy) -> dict[str, Any]:
    """The editable values of a policy as the JSON object that is stored and sealed."""
    return {
        "k": policy.k,
        "n_min": policy.n_min,
        "T_R": policy.T_R,
        "h": policy.h,
        "kappa": policy.kappa,
        "bands": list(policy.bands),
        "rolling": policy.rolling,
        "cusum": policy.cusum,
        "scrub_evasion": policy.scrub_evasion,
    }


def balanced_values(calibration: dict) -> dict[str, Any]:
    """The released calibration as policy values (what `balanced` is, byte for byte)."""
    base = {name: calibration[name] for name in ("k", "n_min", "T_R", "h", "kappa")}
    return {**base, "bands": list(DEFAULT_BANDS), "rolling": True, "cusum": True, "scrub_evasion": True}


def policy_of(values: dict[str, Any], calibration: dict) -> Policy:
    """The rule a stored (and validated) `values` object stands for, with `clip` and `A_ref` from the calibration."""
    bands = values["bands"]
    return Policy(
        k=values["k"],
        n_min=values["n_min"],
        clip=calibration["clip"],
        kappa=values["kappa"],
        T_R=values["T_R"],
        h=values["h"],
        A_ref=calibration["A_ref"],
        bands=(bands[0], bands[1], bands[2]),
        rolling=values["rolling"],
        cusum=values["cusum"],
        scrub_evasion=values["scrub_evasion"],
    )


def policy_hash(
    *, base_calibration_hash: str, scope: str | None, version: int, preset: str, values: dict[str, Any]
) -> str:
    """SHA256 (hex) of the canonical JSON of everything that defines a policy version."""
    body = {
        "base_calibration_hash": base_calibration_hash,
        "scope": scope,
        "version": version,
        "preset": preset,
        "values": values,
    }
    return hashlib.sha256(canonical(body).encode()).hexdigest()


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def validate(values: dict[str, Any], calibration: dict) -> Validation:
    """Errors and warnings for a candidate against its calibration (the table of the P6 design)."""
    errors: list[Issue] = []
    warnings: list[Issue] = []
    clip, a_ref, kappa_cal = calibration["clip"], calibration["A_ref"], calibration["kappa"]

    def error(field: str, code: str, message: str) -> None:
        errors.append(Issue(field, code, message))

    def warn(field: str, code: str, message: str) -> None:
        warnings.append(Issue(field, code, message))

    unknown = set(values) - set(VALUE_FIELDS)
    missing = set(VALUE_FIELDS) - set(values)
    if unknown or missing:
        error("values", "fields", "The policy needs exactly the editable fields.")
        return Validation(errors, warnings)

    k, n_min, t_r, h, kappa, bands = (values[f] for f in ("k", "n_min", "T_R", "h", "kappa", "bands"))
    k_ok = _is_int(k) and K_RANGE[0] <= k <= K_RANGE[1]
    n_ok = _is_int(n_min) and N_MIN_RANGE[0] <= n_min <= N_MIN_RANGE[1]
    if not k_ok:
        error("k", "k_range", "The rolling window must be a whole number from 1 to 50 commands.")
    if not n_ok:
        error("n_min", "n_min_range", "The minimum must be a whole number from 1 to 50 commands.")
    t_ok = _is_number(t_r) and -clip < t_r < a_ref
    if not t_ok:
        error("T_R", "t_r_range", "The rolling level must be a number above -10 and below the reference level.")
    h_ok = _is_number(h) and 0 < h <= H_MAX
    if not h_ok:
        error("h", "h_range", "The streak level must be a number above 0 and at most 200.")
    kappa_ok = _is_number(kappa) and -clip < kappa < clip
    if not kappa_ok:
        error("kappa", "kappa_range", "The streak allowance must be a number between -10 and 10.")
    bands_ok = (
        isinstance(bands, list)
        and len(bands) == 3
        and all(_is_number(b) for b in bands)
        and 0 < bands[0] < bands[1] < bands[2]
    )
    if not bands_ok:
        error("bands", "bands_order", "The severity cut-offs must be three increasing numbers above 0.")
    switches_ok = all(isinstance(values[s], bool) for s in SWITCHES)
    if not switches_ok:
        error("switches", "switch_type", "Each trigger switch must be true or false.")
    if errors:
        return Validation(errors, warnings)

    if k < 5:
        warn("k", "k_small", "A window under 5 commands is noisy.")
    if k > 30:
        warn("k", "k_large", "A window over 30 commands is slow and relies on the streak trigger for handoffs.")
    if n_min < 3:
        warn("n_min", "n_min_small", "One or two commands can raise an alert.")
    if n_min > 10:
        warn("n_min", "n_min_large", "Sessions shorter than this never alert.")
    if t_r < 0:
        warn("T_R", "t_r_negative", "Alerts can fire while the net evidence still points to a human.")
    if t_r < -3:
        warn("T_R", "t_r_very_low", "Human sessions from the exercise data start alerting below -3.")
    if t_r > 5:
        warn("T_R", "t_r_high", "Agents that mix in many human-looking commands will be missed.")
    if h < clip - kappa:
        warn("h", "h_single_command", "A single AI-looking command can raise an alert through the streak trigger.")
    if h > 60:
        warn("h", "h_large", "The streak trigger needs about seven or more AI-looking commands in a row.")
    if kappa <= 0:
        warn(
            "kappa", "kappa_nonpositive", "The streak sum grows on neutral commands, so long sessions eventually alert."
        )
    if kappa != kappa_cal:
        warn(
            "kappa",
            "kappa_changed",
            "The allowance is fitted from data; changing it changes what the streak level means.",
        )
    if bands[2] > (clip - t_r) / (a_ref - t_r):
        warn("bands", "high_unreachable", "The high severity can never be reached with these cut-offs.")
    rolling, cusum, scrub = (values[s] for s in SWITCHES)
    if not (rolling or cusum or scrub):
        warn("switches", "detection_off", "Every trigger is off: nothing will alert.")
    else:
        if not rolling:
            warn("rolling", "rolling_off", "With the rolling trigger off, every model alert is shown as info.")
        if not cusum:
            warn("cusum", "cusum_off", "With the streak trigger off, a handoff from human to agent is noticed later.")
        if not scrub:
            warn(
                "scrub_evasion",
                "scrub_evasion_off",
                "Sessions that evade redaction will no longer alert (security control).",
            )
    if t_r < 0 and n_min < 5:
        warn(
            "T_R",
            "sensitive_combination",
            "Alerting below 0 after fewer than 5 commands raised false alarms on test sessions.",
        )
    if h < 2 * (clip - kappa) and n_min < 5:
        warn("h", "two_commands_alert", "Two AI-looking commands in a row can raise an alert.")
    return Validation(errors, warnings)
