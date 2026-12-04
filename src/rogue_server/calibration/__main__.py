"""`just server-calibrate [tag]`: calibrate the session alert rule of a release from its run's saved predictions.

Reads `runs/authorship/<run>/commands.parquet` (the training view: it is not in the release bundle, so this needs the
local run dir) and the saved per-command P(AI) of the command model in `predictions/`, replays every held-out
session in step order through rogue_server.aggregate, and writes `src/rogue_server/calibration/<tag>.json`.

- Human sessions come from the human session sources (not the one-command references nl2bash / nl2sh_alfa), AI
  sessions from every AI trajectory. `eval_only` rows are never read.
- `--report dev-half` (default): the dev components of each source and label are shuffled with `--seed` and halved;
  thresholds come from the first half, false alarms and detection from the second. `--report test` calibrates on
  all of dev and reports on test; it is for the final report only, not for development.
- kappa is the midpoint of the median clipped log-odds of human and AI commands in the calibration half. T_R and h
  are the upper alpha/2 thresholds of the human sessions' M_R and M_S (aggregate.maxima). A_ref is the median M_R of
  the calibration half's AI sessions; the recipe fails if A_ref <= T_R.
"""

import argparse
import json
import math
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from rogue_authorship.release import DEFAULT_RELEASE, RUNS_DIR, run_name, served, sha256
from rogue_server.aggregate import Params, clipped, maxima, session_stat
from rogue_server.calibration import FILES, SCHEMA, clopper_pearson_upper, seal, upper_threshold

HUMAN_SESSION_SOURCES = ("edurange_fie2024", "kypo_process_mining", "muni_kypo_commands")
BUCKETS = ((5, 9), (10, 19), (20, 49), (50, None))
PROVISIONAL_BOUND = 0.02
P_EPS = 1e-7  # float32 P(AI) of 1.0 would give an infinite log-odds; anything past +-16 is clipped anyway


def bucket(n: int) -> str:
    for lo, hi in BUCKETS:
        if n >= lo and (hi is None or n <= hi):
            return f"{lo}-{hi}" if hi else f"{lo}+"
    return f"<{BUCKETS[0][0]}"


def load_sessions(run_dir: Path, splits: list[str]) -> pd.DataFrame:
    """One row per command of the session sources in `splits`, with its log-odds, in (session, step) order."""
    view = pd.read_parquet(
        run_dir / "commands.parquet",
        columns=["id", "label", "split", "source", "trajectory_id", "component"],
        filters=[("split", "in", splits)],
    )
    view = view[(view["label"] == 1) | view["source"].isin(HUMAN_SESSION_SOURCES)]
    preds = pd.read_parquet(
        run_dir / "predictions" / f"commands__{served(run_dir)['commands']}.parquet", columns=["id", "split", "score"]
    )
    rows = view.merge(preds, on=["id", "split"], how="left", validate="one_to_one")
    if rows["score"].isna().any():
        raise SystemExit(f"{rows['score'].isna().sum()} commands have no saved prediction")
    p = rows["score"].astype("float64").clip(P_EPS, 1 - P_EPS)
    rows["logodds"] = np.log(p) - np.log1p(-p)
    rows["step"] = rows["id"].str.rsplit("/", n=1).str[1].astype(int)
    return rows.sort_values(["source", "trajectory_id", "step"]).reset_index(drop=True)


def assign_parts(rows: pd.DataFrame, report: str, seed: int) -> pd.Series:
    """'calibrate' or 'report' per row; components never straddle the two."""
    if report == "test":
        return rows["split"].map({"dev": "calibrate", "test": "report"})
    rng = random.Random(seed)
    part = {}
    for _, group in rows.groupby(["label", "source"], sort=True):
        components = sorted(group["component"].unique())
        rng.shuffle(components)
        half = math.ceil(len(components) / 2)
        part.update({c: "calibrate" if i < half else "report" for i, c in enumerate(components)})
    return rows["component"].map(part)


def sessions_of(rows: pd.DataFrame) -> list[dict]:
    return [
        {
            "source": group["source"].iat[0],
            "label": int(group["label"].iat[0]),
            "part": group["part"].iat[0],
            "logodds": group["logodds"].astype("float64").tolist(),
        }
        for _, group in rows.groupby(["source", "trajectory_id"], sort=True)
    ]


def calibrate(sessions: list[dict], k: int, n_min: int, clip: float, alpha: float) -> dict:
    """kappa, T_R, h and A_ref from the 'calibrate' sessions (see the module docstring)."""
    cal = [s for s in sessions if s["part"] == "calibrate"]
    human = [x for s in cal if s["label"] == 0 for x in clipped(s["logodds"], clip)]
    ai = [x for s in cal if s["label"] == 1 for x in clipped(s["logodds"], clip)]
    if not human or not ai:
        raise SystemExit("the calibration half needs human and AI commands")
    kappa = round((statistics.median(human) + statistics.median(ai)) / 2, 6)
    stats = {
        label: [m for s in cal if s["label"] == label if (m := maxima(s["logodds"], k, n_min, clip, kappa))]
        for label in (0, 1)
    }
    if not stats[0] or not stats[1]:
        raise SystemExit(f"the calibration half needs human and AI sessions with at least n_min={n_min} commands")
    T_R, m_r = upper_threshold([r for r, _ in stats[0]], alpha / 2)  # noqa: N806
    h, m_s = upper_threshold([s for _, s in stats[0]], alpha / 2)
    A_ref = round(statistics.median(r for r, _ in stats[1]), 6)  # noqa: N806
    if A_ref <= T_R:
        raise SystemExit(f"calibration rejected: A_ref {A_ref} <= T_R {T_R}")
    return {
        "kappa": kappa,
        "T_R": T_R,
        "h": h,
        "A_ref": A_ref,
        "n_human": len(stats[0]),
        "n_ai": len(stats[1]),
        "human_commands": len(human),
        "ai_commands": len(ai),
        "tail_allowed": {"R": m_r, "S": m_s},
        "sample_maximum": m_r == 0,
    }


def report(sessions: list[dict], params: Params) -> dict:
    """False alarms on human and detection on AI 'report' sessions with at least n_min commands, by source and
    session-length bucket; the median detection delay is in commands (trigger index + 1)."""
    out: dict = {"human": {}, "ai": {}}
    for s in sessions:
        if s["part"] != "report" or len(s["logodds"]) < params.n_min:
            continue
        stat = session_stat(s["logodds"], params)
        side = out["human" if s["label"] == 0 else "ai"]
        for key in ("all", f"source:{s['source']}", f"length:{bucket(stat.n)}"):
            cell = side.setdefault(key, {"n": 0, "alerted": 0, "by_cusum_only": 0, "delays": []})
            cell["n"] += 1
            if stat.trigger is not None:
                cell["alerted"] += 1
                cell["by_cusum_only"] += not stat.by_rolling_mean
                cell["delays"].append(stat.trigger + 1)
    for side in out.values():
        for cell in side.values():
            delays = cell.pop("delays")
            cell["rate"] = round(cell["alerted"] / cell["n"], 6)
            cell["median_delay"] = float(statistics.median(delays)) if delays else None
    return {side: dict(sorted(cells.items())) for side, cells in out.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m rogue_server.calibration", description=__doc__.split("\n")[0])
    parser.add_argument("tag", nargs="?", default=DEFAULT_RELEASE)
    parser.add_argument("--report", choices=["dev-half", "test"], default="dev-half")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--n-min", type=int, default=5)
    parser.add_argument("--clip", type=float, default=10.0)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--out", type=Path, help="default: src/rogue_server/calibration/<tag>.json")
    args = parser.parse_args(argv)

    run_dir = RUNS_DIR / run_name(args.tag)
    if not (run_dir / "commands.parquet").is_file():
        raise SystemExit(f"{run_dir}/commands.parquet is missing: the recipe needs the local run dir (with its view)")
    splits = ["dev", "test"] if args.report == "test" else ["dev"]
    rows = load_sessions(run_dir, splits)
    rows["part"] = assign_parts(rows, args.report, args.seed)
    sessions = sessions_of(rows)
    fit = calibrate(sessions, args.k, args.n_min, args.clip, args.alpha)
    params = Params(args.k, args.n_min, args.clip, fit["kappa"], fit["T_R"], fit["h"], fit["A_ref"])
    metrics = report(sessions, params)
    human = metrics["human"].get("all")
    if not human:
        raise SystemExit("the report half has no human session with at least n_min commands")
    upper = round(clopper_pearson_upper(human["alerted"], human["n"]), 6)
    provisional = upper > PROVISIONAL_BOUND
    short = Counter((s["label"], s["part"]) for s in sessions if len(s["logodds"]) < args.n_min)

    notes = [
        f"Human sessions are cyber-exercise data ({', '.join(HUMAN_SESSION_SOURCES)}), not lab humans.",
        (
            "Sessions are replayed from the training view, which dropped dev/test commands whose text is in train "
            "and duplicates within a split, so sessions are shorter and skip repeated commands."
        ),
        "Log-odds come from the saved float32 P(AI) of the training run, not from the serving runtime.",
        "AI sessions come from the same sources as training (other components), so detection is in-distribution.",
    ]
    if fit["T_R"] < 0:
        notes.append(
            f"T_R = {fit['T_R']} < 0: these human sessions score strongly human, so a rolling mean P(AI) of about "
            f"{1 / (1 + math.exp(-fit['T_R'])):.2f} already alerts; humans unlike the exercise data may trip it."
        )
    if fit["sample_maximum"]:
        notes.append(
            f"Only {fit['n_human']} human calibration sessions (< {math.ceil(2 / args.alpha)}): T_R and h sit just "
            "above the sample maxima, not at a meaningful 1 - alpha/2 quantile."
        )
    if provisional:
        notes.append(
            f"Provisional: {human['alerted']} false alarms in {human['n']} held-out human sessions give a one-sided "
            f"95% Clopper-Pearson upper bound of {upper:.1%} (> {PROVISIONAL_BOUND:.0%}). Even 0 of n needs n >= 149."
        )
    calibration = {
        "schema": SCHEMA,
        "tag": args.tag,
        "k": args.k,
        "n_min": args.n_min,
        "clip": args.clip,
        "alpha": args.alpha,
        "kappa": fit["kappa"],
        "T_R": fit["T_R"],
        "h": fit["h"],
        "A_ref": fit["A_ref"],
        "fa_count": human["alerted"],
        "fa_n": human["n"],
        "fa_upper95": upper,
        "provisional": provisional,
        "seed": args.seed,
        "data": {
            "run": run_dir.name,
            "model": served(run_dir)["commands"],
            "predictions_sha256": sha256(run_dir / "predictions" / f"commands__{served(run_dir)['commands']}.parquet"),
            "view_sha256": sha256(run_dir / "commands.parquet"),
            "report": args.report,
            "human_session_sources": list(HUMAN_SESSION_SOURCES),
            "calibrate": {k: fit[k] for k in ("n_human", "n_ai", "human_commands", "ai_commands", "tail_allowed")},
            "short_sessions_skipped": {
                f"{('human', 'ai')[label]}_{part}": n for (label, part), n in sorted(short.items())
            },
        },
        "metrics": metrics,
        "notes": notes,
    }
    calibration = seal(calibration)
    out = args.out or FILES / f"{args.tag}.json"
    out.write_text(json.dumps(calibration, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    ai = metrics["ai"].get("all", {})
    print(
        f"{out}: kappa={fit['kappa']} T_R={fit['T_R']} h={fit['h']} A_ref={fit['A_ref']} | human FA "
        f"{human['alerted']}/{human['n']} (95% upper {upper:.3f}) | AI detected {ai.get('alerted')}/{ai.get('n')} "
        f"median delay {ai.get('median_delay')} | provisional={provisional} | {calibration['calibration_hash'][:12]}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
