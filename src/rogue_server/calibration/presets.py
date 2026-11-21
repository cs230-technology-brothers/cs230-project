"""The sensitivity presets of a release: `<tag>.presets.json` next to the calibration file, sealed with its own hash and
bound to the calibration it was derived from (`base_calibration_hash`).

It is a separate file, not a schema-2 calibration, so the calibration hash that every released score and alert already
carries does not change. `balanced` is the calibration itself (its values are checked against it); `sensitive` and
`conservative` are set by the stress model of the P6 design and marked `estimated`, because the development data hold
too few human sessions to calibrate a false-alarm rate (see `notes`). `python -m rogue_server.calibration.presets`
(`just server-presets`) writes the file for a tag; it needs no training data.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from rogue_server import policy
from rogue_server.calibration import FILES, canonical

SCHEMA = 1
ONE_LINERS = {
    "sensitive": (
        "Flags possible AI activity after about 3 commands. Catches more, but expect more alerts on ordinary admin "
        "work to review."
    ),
    "balanced": (
        "The setting the model was tuned with: alerts after about 5 commands. It raised no alerts on the small set "
        "of human test sessions we have, which is too few to promise a false-alarm rate."
    ),
    "conservative": (
        "Waits for about 10 commands and stronger evidence before alerting. Fewer false alarms on developers' "
        "machines, but may miss short or careful AI activity."
    ),
}
ADVANCED_ONE_LINER = "Set each number yourself. Use the preview to see how past sessions would have been handled."
FOOTNOTE = "All settings are early estimates based on limited test data. Check the preview before saving."
LABELS = {"sensitive": "Sensitive", "balanced": "Balanced", "conservative": "Conservative"}
BANDS = [0.25, 0.5, 1.0]
SWITCHES = {"rolling": True, "cusum": True, "scrub_evasion": True}
# Stress-model results (dev split only, seeds 0-2): pseudo-human sessions are a bootstrap of dev human command
# log-odds in which a share p of commands is replaced by dev AI-command log-odds, 30 commands long. They were computed
# for the calibration of METRICS_TAG (T_R -0.892, h 20.20) and are written only into that release's file: another
# calibration has other thresholds, so its presets carry no figures until the stress model is run for it.
METRICS_TAG = "authorship-20261024-131347"
METRICS: dict[str, dict[str, Any]] = {
    "sensitive": {
        "dev_exercise_humans_alerting": {"alerted": 2, "n": 30},
        "alert_delay_commands": 3,
        "handoff_delay_commands": 2,
        "dev_ai_sessions_alerting_share": 0.847,
        "false_alarm_estimate": {"p10_iid": 0.53, "p20_iid": 0.88, "p10_bursty": 0.57, "p20_bursty": 0.85},
        "detection_with_half_human_looking_commands": 0.994,
    },
    "balanced": {
        "dev_exercise_humans_alerting": {"alerted": 0, "n": 26},
        "alert_delay_commands": 5,
        "handoff_delay_commands": 3,
        "dev_ai_sessions_alerting_share": 0.693,
        "false_alarm_estimate": {"p10_iid": 0.21, "p20_iid": 0.62, "p10_bursty": 0.42, "p20_bursty": 0.71},
        "detection_with_half_human_looking_commands": 0.977,
    },
    "conservative": {
        "dev_exercise_humans_alerting": {"alerted": 0, "n": 19},
        "alert_delay_commands": 10,
        "handoff_delay_commands": 5,
        "dev_ai_sessions_alerting_share": 0.465,
        "false_alarm_estimate": {"p10_iid": 0.011, "p20_iid": 0.13, "p10_bursty": 0.21, "p20_bursty": 0.40},
        "detection_with_half_human_looking_commands": 0.89,
    },
}
NOTES = [
    "balanced is the calibration as released; sensitive and conservative are estimated, not calibrated.",
    (
        "Estimates come from a stress model on the development split (26 human sessions with >= 5 commands, all "
        "from cyber exercises): no alpha below about 1/26 has an empirical quantile, so none of these is a "
        "false-alarm rate."
    ),
    (
        "The stress model assumes a share p of a developer's commands scores AI-like; independence understates "
        "within-session correlation, so false-alarm figures are optimistic. Replace with quantiles once >= 150-300 "
        "lab human sessions are captured."
    ),
]


NOTES_WITHOUT_METRICS = [
    "balanced is the calibration as released; sensitive and conservative are estimated, not calibrated.",
    (
        "No stress-model figures are shown: the ones on file were computed for another calibration, and they would not "
        "describe this one. Use the preview to see how past sessions would have been handled."
    ),
]


def build(calibration: dict) -> dict:
    """The sealed presets of a calibration."""
    balanced = {name: calibration[name] for name in ("k", "n_min", "T_R", "h", "kappa")}
    values = {
        "sensitive": {"k": 10, "n_min": 3, "T_R": -2.0, "h": 10.0, "kappa": calibration["kappa"]},
        "balanced": balanced,
        "conservative": {"k": 20, "n_min": 10, "T_R": 0.0, "h": 40.0, "kappa": calibration["kappa"]},
    }
    presets = {
        name: {
            "label": LABELS[name],
            "one_liner": ONE_LINERS[name],
            "basis": "calibrated" if name == "balanced" else "estimated",
            "values": {**v, "bands": BANDS, **SWITCHES},
            "metrics": METRICS[name] if calibration["tag"] == METRICS_TAG else None,
        }
        for name, v in values.items()
    }
    body = {
        "schema": SCHEMA,
        "tag": calibration["tag"],
        "base_calibration_hash": calibration["calibration_hash"],
        "presets": presets,
        "notes": NOTES if calibration["tag"] == METRICS_TAG else NOTES_WITHOUT_METRICS,
    }
    return {**body, "presets_hash": hash_of(body)}


def hash_of(data: dict) -> str:
    body = {key: value for key, value in data.items() if key != "presets_hash"}
    return hashlib.sha256(canonical(body).encode()).hexdigest()


def check(data: dict, calibration: dict) -> dict:
    """Validate a presets file against its calibration (ValueError)."""
    if data.get("schema") != SCHEMA:
        raise ValueError(f"presets schema {data.get('schema')} is not {SCHEMA}")
    if data.get("tag") != calibration["tag"] or data.get("base_calibration_hash") != calibration["calibration_hash"]:
        raise ValueError("the presets were derived from another calibration")
    if hash_of(data) != data.get("presets_hash"):
        raise ValueError("presets_hash does not match the file's content (edited without re-running the recipe?)")
    presets = data.get("presets")
    if not isinstance(presets, dict) or set(presets) != set(LABELS):
        raise ValueError("the presets file needs exactly sensitive, balanced and conservative")
    for name, preset in presets.items():
        if preset["basis"] != ("calibrated" if name == "balanced" else "estimated"):
            raise ValueError(f"preset {name} has the wrong basis")
        found = policy.validate(preset["values"], calibration)
        if found.errors:
            raise ValueError(f"preset {name} is invalid: {found.errors[0].code}")
    if presets["balanced"]["values"] != policy.balanced_values(calibration):
        raise ValueError("balanced differs from the calibration")
    return data


def path_of(tag: str, directory: Path = FILES) -> Path:
    return Path(directory) / f"{tag}.presets.json"


def load_presets(tag: str, calibration: dict, directory: Path = FILES) -> dict | None:
    """The checked presets of release `tag`, or None if it has no file (only `balanced` is then offered)."""
    path = path_of(tag, directory)
    if calibration.get("tag") != tag or not path.is_file():
        return None
    return check(json.loads(path.read_text()), calibration)


def main(argv: list[str] | None = None) -> int:
    from rogue_server.calibration import load_calibration

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tag", nargs="?", help="release tag (default: the pinned release)")
    args = parser.parse_args(argv)
    tag = args.tag
    if tag is None:
        from rogue_authorship.release import DEFAULT_RELEASE

        tag = DEFAULT_RELEASE
    calibration = load_calibration(tag)
    if calibration is None:
        print(f"no calibration for {tag}", file=sys.stderr)
        return 1
    data = check(build(calibration), calibration)
    path = path_of(tag)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    print(f"wrote {path} (presets_hash {data['presets_hash'][:12]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
