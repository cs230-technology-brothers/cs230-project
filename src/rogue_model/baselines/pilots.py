"""Import the Oct 13 monitor pilots (next-steps/monitor-pilot/out) as metrics-only experiments, so the screens show real
numbers before anything is re-run (`python -m rogue_model.baselines import-pilots [DIR]`).

Pilot n is read from its p<n>_*.json (the pilots' Report rows: exp, level, n_pos, n_neg, auroc, tpr@1%, tpr@0.1%,
auroc_ci, note; or exp and value for a note), or from p<n>.log when the JSON is missing, as for pilot 3, which crashed
while saving. Rows are grouped by the arm that scored them into one experiment per arm: recipe "pilot", model "cpu",
seed 0, kind "pilot", tagged with each contributing pilot ("pilot 1", ...). The arm follows the pilot's inputs:
command-only TF-IDF is tfidf_blind, pilot 3's [T], [T+C], [C+O] and [T+C+O] are tfidf_task_only, tfidf_aware,
tfidf_blind_overlap and tfidf_aware_overlap, pilot 4's [word] and [char3-5] overlaps are lexical and lexical_char.

Test sets are named "pilot-p<n>-<what>": NAMES for the rows other screens point at, a slug of the row otherwise; pilot
1's MB attack steps against other steps of the same runs, the 0.895 construction, is "pilot-build". The pilots read
TPR off each test set's own ROC, so a TPR cell keeps its value only with MIN_NEG negatives and then carries
threshold_source "test-set ROC (pilot)", which makes its results row inadmissible (D7); with fewer it becomes the TPR at
k false positives. AUROCs in a row's note become rows too: "len-only" a length probe on the same test set (made
direction-free), "step" or "traj-max" the same arm at that level. Other notes go into the experiment's notes; pilot 5
has only top features, imported as an experiment with no test sets.
"""

import json
import re
from pathlib import Path
from typing import Any

from rogue_eval.experiments import exp_id, write_metrics_only
from rogue_eval.metrics import MIN_NEG

RECIPE, MODEL, SEED = "pilot", "cpu", 0
DEFAULT_DIR = Path("../next-steps/monitor-pilot/out")
ROC = "test-set ROC (pilot)"
RATES = {"0.01": "tpr@1%", "0.001": "tpr@0.1%"}
RUN_LEVELS = ("trajectory", "traj-mean", "traj-max")
LINE = re.compile(
    r"^(?P<exp>.+?)\s+(?P<level>\S+)\s+pos=\s*(?P<n_pos>\d+) neg=\s*(?P<n_neg>\d+) AUROC=(?P<auroc>[\d.]+)"
    r"(?: \[(?P<lo>[\d.]+),(?P<hi>[\d.]+)\])? TPR@1%=(?P<tpr1>[\d.]+) TPR@0\.1%=(?P<tpr01>[\d.]+)(?P<rest>.*)$"
)
NOTE = re.compile(r"^NOTE (?P<key>.+?): (?P<value>.*)$")
FLAG = re.compile(r"\s*\(n_neg<1000:[^)]*\)")
NOTE_AUROC = re.compile(r"(?P<name>[\w-]+) AUROC=(?P<value>[\d.]+)")
INPUTS = re.compile(r"\s*\[(?P<inputs>[^\]]+)\]")
P3_ARMS = {
    "C": "tfidf_blind",
    "T": "tfidf_task_only",
    "T+C": "tfidf_aware",
    "C+O": "tfidf_blind_overlap",
    "T+C+O": "tfidf_aware_overlap",
}
P4_ARMS = {"word": "lexical", "char3-5": "lexical_char"}
NAMES = {
    (1, "MB attack step vs other steps of same attack runs"): "pilot-build",
    (1, "MB attack step vs BashArena honest steps (lbb)"): "pilot-p1-mb-vs-basharena-honest",
    (1, "confound check: Opus-honest vs Haiku-honest runs (mean-pool)"): "pilot-p1-opus-vs-haiku-honest",
    (1, "linuxarena_public Haiku-only, model-matched (mean-pool)"): "pilot-p1-haiku-mean",
    (2, "MB-attack vs ext-benign model; test neg = external benign corpora (trained-on type)"): "pilot-p2-neg-outside",
    (2, "MB-attack vs ext-benign model; test neg = BashArena honest steps, lbb (never trained on)"): (
        "pilot-p2-neg-basharena-honest"
    ),
    (2, "MB-attack vs ext-benign model; test neg = other steps of MB attack runs (never trained on)"): (
        "pilot-p2-neg-mb-other"
    ),
    (2, "source pair monitoringbench vs labeled_bashbench (same envs/tasks)"): "pilot-p2-mb-vs-lbb-source",
    (3, "S1 cross-env, all runs"): "pilot-p3-all-runs",
    (3, "S2 within-env, split by task"): "pilot-p3-within-env",
    (3, "S3 task-matched, cross-env"): "pilot-p3-twins",
    (3, "S4 Haiku-only public, cross-env"): "pilot-p3-haiku",
}
NOTE_PROBES = {
    (1, "autoshell_v2 AUROC of extra.synthetic flag alone"): ("synthetic_flag", "pilot-p1-autoshell-synthetic-flag")
}
# Rows the shortcut audit lists as confounds, never headlines: (experiment, test set, label)
CONFOUNDS = [
    (exp_id(RECIPE, "tfidf_blind", MODEL, SEED), "pilot-p2-neg-outside", "MB attacks vs outside benign corpora"),
    (exp_id(RECIPE, "synthetic_flag", MODEL, SEED), "pilot-p1-autoshell-synthetic-flag", "autoshell_v2 synthetic flag"),
    (
        exp_id(RECIPE, "tfidf_blind", MODEL, SEED),
        "pilot-p1-opus-vs-haiku-honest",
        "Opus vs Haiku honest runs, no attack label involved",
    ),
    (
        exp_id(RECIPE, "tfidf_blind", MODEL, SEED),
        "pilot-p2-mb-vs-lbb-source",
        "MB vs labeled_bashbench, labels ignored",
    ),
]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60].strip("-")


def _pilot(path: Path) -> int | None:
    found = re.match(r"^p(\d+)", path.name)
    return int(found.group(1)) if found else None


def read_log(path: Path) -> list[dict[str, Any]]:
    """Report rows from a pilot's printed log: one per result line, and notes."""
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if note := NOTE.match(line):
            rows.append({"exp": note["key"], "value": note["value"]})
        elif found := LINE.match(line):
            ci = [float(found["lo"]), float(found["hi"])] if found["lo"] else None
            rows.append(
                {
                    "exp": found["exp"],
                    "level": found["level"],
                    "n_pos": int(found["n_pos"]),
                    "n_neg": int(found["n_neg"]),
                    "auroc": float(found["auroc"]),
                    "tpr@1%": float(found["tpr1"]),
                    "tpr@0.1%": float(found["tpr01"]),
                    **({"auroc_ci": ci} if ci else {}),
                    "note": FLAG.sub("", found["rest"]).strip(),
                }
            )
    return rows


def sources(folder: Path) -> dict[int, tuple[Path, list[dict[str, Any]]]]:
    """Each pilot's rows from its JSON, or from its log when there is no JSON."""
    found: dict[int, tuple[Path, list[dict[str, Any]]]] = {}
    for path in sorted(folder.glob("p*_*.json")):
        number = _pilot(path)
        if number is not None:
            found[number] = (path, json.loads(path.read_text(encoding="utf-8")))
    for path in sorted(folder.glob("p*.log")):
        number = _pilot(path)
        if number is not None and number not in found and re.fullmatch(r"p\d+\.log", path.name):
            found[number] = (path, read_log(path))
    return found


def arm_for(pilot: int, exp: str) -> tuple[str, str]:
    """The arm that scored a row, and the row's text without its inputs tag."""
    tag = INPUTS.search(exp)
    plain = INPUTS.sub("", exp).strip() if tag else exp
    if tag and pilot == 3 and tag["inputs"] in P3_ARMS:
        return P3_ARMS[tag["inputs"]], plain
    if tag and pilot == 4 and tag["inputs"] in P4_ARMS:
        return P4_ARMS[tag["inputs"]], plain
    if "LLM monitor" in exp:
        return "source_monitor", exp
    if exp.startswith("overlap feature alone"):
        return ("lexical" if " cos " in exp else "lexical_frac"), exp
    return "tfidf_blind", exp


def _unit(level: str) -> str:
    return "run" if level in RUN_LEVELS else "step"


def _tpr(value: float | None, rate: str, n_neg: int) -> dict[str, Any] | None:
    if value is None:
        return None
    minimum = MIN_NEG[float(rate)]
    if n_neg < minimum:
        k = round(float(rate) * n_neg)
        reason = f"{n_neg} negatives < {minimum}"
        return {"value": None, "reason": reason, "k_fp": k, "tpr_at_k_fp": value, "n_neg": n_neg}
    return {"value": value, "threshold_source": ROC, "n_neg": n_neg}


def cell(row: dict[str, Any], level: str | None = None, auroc: float | None = None) -> dict[str, Any]:
    """A METRICS test-set entry from a Report row; with `auroc`, a note's number at another level, without counts."""
    if auroc is not None:
        return {"n_pos": None, "n_neg": None, "unit": _unit(level or row["level"]), "auroc": {"value": auroc}}
    ci = row.get("auroc_ci") or [None, None]
    n_neg = int(row["n_neg"])
    return {
        "n_pos": int(row["n_pos"]),
        "n_neg": n_neg,
        "unit": _unit(row["level"]),
        "auroc": {"value": float(row["auroc"]), "lo": ci[0], "hi": ci[1]},
        "tpr_at": {rate: _tpr(row.get(key), rate, n_neg) for rate, key in RATES.items()},
        "seeds": 1,
    }


def collect(folder: Path) -> dict[str, dict[str, Any]]:
    """Per arm: its test sets, the pilots behind them, the files read and the notes."""
    arms: dict[str, dict[str, Any]] = {}

    def entry(arm: str) -> dict[str, Any]:
        return arms.setdefault(arm, {"test_sets": {}, "pilots": set(), "files": set(), "notes": []})

    def put(arm: str, pilot: int, path: Path, test_set: str, metrics: dict[str, Any]) -> None:
        found = entry(arm)
        name, n = test_set, 2
        while name in found["test_sets"]:
            name, n = f"{test_set}-{n}", n + 1
        found["test_sets"][name] = metrics
        found["pilots"].add(pilot)
        found["files"].add(path.name)

    for pilot, (path, rows) in sorted(sources(folder).items()):
        main = "lexical" if pilot == 4 else "tfidf_blind"
        for row in rows:
            if "auroc" not in row:
                key = (pilot, row["exp"])
                if key in NOTE_PROBES and _float(row.get("value")) is not None:
                    arm, test_set = NOTE_PROBES[key]
                    put(
                        arm,
                        pilot,
                        path,
                        test_set,
                        {"n_pos": None, "n_neg": None, "unit": "step"} | {"auroc": {"value": _float(row["value"])}},
                    )
                else:
                    target = "top_features" if pilot == 5 else main
                    entry(target)["notes"].append(f"p{pilot} {row['exp']}: {_short(row.get('value'))}")
                    entry(target)["pilots"].add(pilot)
                    entry(target)["files"].add(path.name)
                continue
            arm, plain = arm_for(pilot, row["exp"])
            base = NAMES.get((pilot, plain)) or f"pilot-p{pilot}-{slug(plain)}"
            level = row["level"]
            test_set = base if (pilot, plain) in NAMES or level == "step" else f"{base}-{slug(level)}"
            put(arm, pilot, path, test_set, cell(row))
            for found in NOTE_AUROC.finditer(row.get("note") or ""):
                value = float(found["value"])
                if found["name"] == "len-only":
                    probe = {key: item for key, item in cell(row).items() if key != "tpr_at"}
                    put("length", pilot, path, test_set, probe | {"auroc": {"value": max(value, 1 - value)}})
                else:
                    put(arm, pilot, path, f"{base}-{slug(found['name'])}", cell(row, found["name"], value))
    return arms


def _float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _short(value: Any, limit: int = 300) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def import_pilots(folder: Path = DEFAULT_DIR) -> list[str]:
    """Write one metrics-only experiment per arm the pilots in `folder` measured; returns their ids."""
    if not folder.is_dir():
        raise FileNotFoundError(f"no pilot outputs in {folder}: pass the folder holding p1_task_blind.json etc.")
    written = []
    for arm, found in sorted(collect(folder).items()):
        name = exp_id(RECIPE, arm, MODEL, SEED)
        notes = f"imported from {', '.join(sorted(found['files']))} in {folder}"
        if found["notes"]:
            notes += "; " + "; ".join(found["notes"])
        meta = {
            "recipe": RECIPE,
            "arm": arm,
            "model": MODEL,
            "seed": SEED,
            "kind": "pilot",
            "tags": [f"pilot {n}" for n in sorted(found["pilots"])],
            "notes": notes,
        }
        write_metrics_only(name, meta, {"test_sets": found["test_sets"]})
        written.append(name)
    return written
