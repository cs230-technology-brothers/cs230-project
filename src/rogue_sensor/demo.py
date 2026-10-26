"""Build the demo replay file: held-out human and AI sessions from a training view, shuffled and label-blind.

    python -m rogue_sensor.demo runs/authorship/<run>/commands.parquet data/local/demo_sessions.jsonl

Only the test split of the view is read, and each `trajectory_id` is one session (trajectories sharing a `group` stay
separate sessions), so nothing the model trained on is replayed. Sessions get opaque ids in random order (the id, the
order and the file never say which are AI). The answer key (session id -> label, source) goes beside it as
`<out>.key.json` for checking the alerts afterwards, never to the server. The output holds corpus text: keep it under the gitignored `data/local/`, never commit it.
"""

import argparse
import json
import random
from pathlib import Path

import pandas as pd

DEFAULT_SEED = 230
MIN_COMMANDS = 6  # the alert engine's n_min is 5 kept pieces
MAX_COMMANDS = 40


def pick(view: pd.DataFrame, humans: int, ais: int, seed: int) -> list[tuple[str, int, list[str]]]:
    """`(source, label, commands)` of the chosen sessions; AI picks are spread over the AI sources."""
    rng = random.Random(seed)
    test = view[(view["split"] == "test") & view["group"].notna()].copy()
    test["step"] = test["id"].str.rsplit("/", n=1).str[1].astype(int)
    test = test.sort_values(["group", "trajectory_id", "step"])
    sessions: dict[int, dict[str, list[tuple[str, list[str]]]]] = {0: {}, 1: {}}
    for (trajectory, label, source), rows in test.groupby(["trajectory_id", "label", "source"], sort=True):
        commands = rows["text"].tolist()
        if len(commands) >= MIN_COMMANDS:
            sessions[int(label)].setdefault(source, []).append((str(trajectory), commands[:MAX_COMMANDS]))
    chosen = []
    for label, wanted in ((0, humans), (1, ais)):
        pools = {source: rng.sample(items, len(items)) for source, items in sorted(sessions[label].items())}
        while wanted and any(pools.values()):
            for source, items in pools.items():
                if wanted and items:
                    chosen.append((source, label, items.pop()[1]))
                    wanted -= 1
    rng.shuffle(chosen)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("view", type=Path, help="a training view parquet (commands.parquet of a run)")
    parser.add_argument("out", type=Path, help="the JSONL to write (under data/local/)")
    parser.add_argument("--humans", type=int, default=10)
    parser.add_argument("--ais", type=int, default=10)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    chosen = pick(pd.read_parquet(args.view), args.humans, args.ais, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    key = {}
    with args.out.open("w") as handle:
        for index, (source, label, commands) in enumerate(chosen):
            name = f"demo-{index:03d}"
            key[name] = {"label": "ai" if label else "human", "source": source, "commands": len(commands)}
            for command in commands:
                handle.write(json.dumps({"session": name, "kind": "typed_line", "text": command}) + "\n")
    args.out.with_name(args.out.name + ".key.json").write_text(json.dumps(key, indent=1))
    humans = sum(1 for v in key.values() if v["label"] == "human")
    print(f"wrote {len(key)} sessions ({humans} human, {len(key) - humans} ai) to {args.out}")


if __name__ == "__main__":
    main()
