"""Session alert calibration (architecture.md section 5, ADR 0006): the reviewed file `<tag>.json` in this directory
per model release, its loader and the recipe's math. Pure Python; the recipe itself is `python -m
rogue_server.calibration` (`just server-calibrate`).

A calibration file is a JSON object with at least the keys of REQUIRED. `calibration_hash` is the SHA256 (hex) of the
canonical JSON (sorted keys, no whitespace) of every other key, so the file cannot be edited without the hash, and
the worker stores it on every session score and alert.
"""

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path

FILES = Path(__file__).parent
SCHEMA = 1
REQUIRED: dict[str, type | tuple[type, ...]] = {
    "schema": int,
    "tag": str,
    "k": int,
    "n_min": int,
    "clip": (int, float),
    "alpha": (int, float),
    "kappa": (int, float),
    "T_R": (int, float),
    "h": (int, float),
    "A_ref": (int, float),
    "fa_count": int,
    "fa_n": int,
    "fa_upper95": (int, float),
    "provisional": bool,
    "seed": int,
    "calibration_hash": str,
}


def canonical(data: dict) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def hash_of(data: dict) -> str:
    """The calibration hash: SHA256 of the canonical JSON of every key but `calibration_hash`."""
    body = {key: value for key, value in data.items() if key != "calibration_hash"}
    return hashlib.sha256(canonical(body).encode()).hexdigest()


def check(data: dict, tag: str | None = None) -> dict:
    """Validate a calibration (ValueError): keys and types, tag, hash, and the rule's constraints."""
    for key, kind in REQUIRED.items():
        value = data.get(key)
        # bool is an int: reject it where a number is expected
        if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):
            raise ValueError(f"calibration key {key!r} is missing or not {kind}")
    if data["schema"] != SCHEMA:
        raise ValueError(f"calibration schema {data['schema']} is not {SCHEMA}")
    if tag is not None and data["tag"] != tag:
        raise ValueError(f"the calibration for {tag} says it is for {data['tag']}")
    if hash_of(data) != data["calibration_hash"]:
        raise ValueError("calibration_hash does not match the file's content (edited without re-running the recipe?)")
    if data["k"] < 1 or data["n_min"] < 1 or not 0 < data["alpha"] < 1 or data["clip"] <= 0:
        raise ValueError("calibration needs k >= 1, n_min >= 1, 0 < alpha < 1 and clip > 0")
    if not all(math.isfinite(data[key]) for key in ("kappa", "T_R", "h", "A_ref")):
        raise ValueError("calibration thresholds must be finite")
    if data["A_ref"] <= data["T_R"]:
        raise ValueError("calibration rejected: A_ref <= T_R")
    if not 0 <= data["fa_count"] <= data["fa_n"]:
        raise ValueError("calibration needs 0 <= fa_count <= fa_n")
    return data


def load_calibration(tag: str, directory: Path = FILES) -> dict | None:
    """The checked calibration of release `tag`, or None if it has no file (the worker then scores but opens no
    alerts). ValueError if the file is invalid or its hash does not match."""
    if not tag or not all(c.isalnum() or c in "._-" for c in tag) or not tag[0].isalnum():
        raise ValueError(f"not a release tag: {tag!r}")
    path = Path(directory) / f"{tag}.json"
    if not path.is_file():
        return None
    return check(json.loads(path.read_text()), tag)


def seal(data: dict) -> dict:
    """`data` with its calibration_hash set."""
    return {**data, "calibration_hash": hash_of(data)}


def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space."""
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    lgn = math.lgamma(n + 1)
    terms = [lgn - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q for i in range(k + 1)]
    top = max(terms)
    return min(1.0, math.exp(top) * math.fsum(math.exp(t - top) for t in terms))


def clopper_pearson_upper(k: int, n: int, confidence: float = 0.95) -> float:
    """One-sided exact (Clopper-Pearson) upper confidence bound on a binomial rate from k events in n trials: the p
    with P(X <= k | n, p) = 1 - confidence (1.0 when k == n)."""
    if n < 1 or not 0 <= k <= n:
        raise ValueError("need n >= 1 and 0 <= k <= n")
    if k == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if _binom_cdf(k, n, mid) > 1 - confidence:
            lo = mid
        else:
            hi = mid
    return hi


def above(value: float, places: int = 6) -> float:
    """The smallest number with `places` decimals strictly above `value`."""
    scale = 10**places
    out = round(math.floor(value * scale) / scale + 1 / scale, places)
    while out <= value:
        out = round(out + 1 / scale, places)
    return out


def upper_threshold(values: Sequence[float], tail: float) -> tuple[float, int]:
    """(t, m): a threshold t, rounded up to 6 decimals, such that at most m = floor(tail * n) of `values` are >= t,
    with t just above the (n - m)-th smallest value. With n < 1 / tail, m = 0 and t is just above the sample
    maximum."""
    if not values:
        raise ValueError("no values to calibrate on")
    if not 0 < tail < 1:
        raise ValueError("tail must be in (0, 1)")
    ordered = sorted(values)
    m = math.floor(tail * len(ordered))
    return above(ordered[len(ordered) - 1 - m]), m
