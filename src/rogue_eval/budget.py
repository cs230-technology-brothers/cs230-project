"""The spend ledger, results/ledger.csv, and the guard that refuses a launch that would take spend past the limit.

The ledger is committed and only appended to: one row per paid run (ts, exp_id, host, gpu_h, usd, note).
"""

import csv
from pathlib import Path

import pandas as pd

from rogue_eval import results_dir
from rogue_eval.experiments import now

LEDGER_COLUMNS = ("ts", "exp_id", "host", "gpu_h", "usd", "note")
PRICES = {"a10g-spot": 0.475, "a10g-on-demand": 1.006, "l4-spot": 0.616}  # $ per GPU-hour
LIMIT = 22.0  # decisions/gates.toml D12 carries the same number; a test keeps them equal


def ledger_path() -> Path:
    return results_dir() / "ledger.csv"


def ledger() -> pd.DataFrame:
    path = ledger_path()
    if not path.exists():
        return pd.DataFrame(columns=list(LEDGER_COLUMNS))
    return pd.read_csv(path, dtype={"ts": "str", "exp_id": "str", "host": "str", "note": "str"})


def spent() -> float:
    return float(pd.to_numeric(ledger()["usd"]).sum())


def cost(gpu_h: float, instance: str = "a10g-spot") -> float:
    if instance not in PRICES:
        raise ValueError(f"no price for {instance}; known: {', '.join(PRICES)}")
    return gpu_h * PRICES[instance]


def record(exp_id: str, host: str, gpu_h: float, usd: float, note: str = "") -> None:
    """Append one paid run to the ledger, writing the header first if the file is new."""
    path = ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(LEDGER_COLUMNS)
        writer.writerow([now(), exp_id, host, gpu_h, usd, note])


def guard(planned_usd: float, limit: float = LIMIT) -> tuple[bool, str]:
    """Whether ledger spend plus the planned spend stays within the limit, and the sum that says so."""
    so_far = spent()
    total = so_far + planned_usd
    ok = total <= limit
    verdict = "within" if ok else "over"
    return ok, f"ledger ${so_far:.2f} + planned ${planned_usd:.2f} = ${total:.2f}, {verdict} the ${limit:.2f} guard"
