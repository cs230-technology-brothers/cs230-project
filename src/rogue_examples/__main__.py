"""The Lab's data commands: `python -m rogue_examples splits [v0] [--check]`, `examples RECIPE [--show N]` and
`pairs RECIPE` (`just splits`, `just examples`, `just pairs`)."""

import argparse
import sys
from pathlib import Path

from rogue_examples import examples, pairs, recipe, splits


def _splits(name: str, check: bool) -> int:
    manifest = splits.build(name)
    integrity = manifest["integrity"]
    print(f"split {manifest['hash']} -> {splits.directory(manifest['hash'])} in {manifest['seconds']}s")
    print(f"  {manifest['trajectories']} trajectories in {manifest['components']} components: {manifest['splits']}")
    crossing, eval_only = integrity["crossing_groups"], integrity["eval_only_in_train"]
    print(f"  crossing groups {crossing}, eval_only trajectories in train {eval_only}")
    baseline, shared = integrity["baseline_in_train"], integrity["baseline_shared_train_components"]
    print(f"  baseline trajectories in train {baseline}, in {shared} train components shared with other sources")
    for rule, merged in integrity["key_merges"].items():
        pairs_ = ", ".join(f"{pair} {n}" for pair, n in merged["cross_source"].items()) or "none across sources"
        print(f"  {rule}: {merged['shared_keys']} shared keys, {merged['merges']} merges; {pairs_}")
    print(f"  filters dropped {integrity['filter_counts']}")
    largest = integrity["largest_component"]
    print(f"  largest component {largest['component']}: {largest['trajectories']} runs, {largest['rows']} rows")
    problems = splits.check(integrity)
    for problem in problems:
        print(f"FAIL: {problem}", file=sys.stderr)
    return 1 if check and problems else 0


def _examples(name: str, show: int) -> int:
    chosen = recipe.load(name)
    stats = examples.build(chosen)
    print(
        f"{name}: {stats['examples']} examples -> {stats['path']} in {stats['seconds']}s (split {stats['split_hash']})"
    )
    for test_set, entry in stats["test_sets"].items():
        groups = f"{entry['groups_with_positives']} groups with positives of {entry['groups']}"
        print(f"  {test_set} ({entry['unit']}): {entry['n_pos']} positive / {entry['n_neg']} negative, {groups}")
        for variant, counts in entry.get("variants", {}).items():
            print(f"    {variant}: {counts['n_pos']} / {counts['n_neg']}")
        print(f"    source-only AUROC {entry['source_only_auroc']}")
    if stats["balance"]:
        for step in stats["balance"]["steps"]:
            print(f"  balance {step['step']}: kept {step['kept']}, dropped {step['dropped']}")
        print(f"  stratum-only AUROC {stats['stratum_only_auroc']}")
    if stats["pool_dropped_sharing_a_pack_component"]:
        print(f"  dropped {stats['pool_dropped_sharing_a_pack_component']} pool rows that share a pack's component")
    print(f"  tokens {stats['tokens']}")
    if show:
        print("\n\n".join(examples.show(chosen, Path(stats["path"]), show)))
    return 0


def _pairs(name: str) -> int:
    stats = pairs.build(recipe.load(name))
    print(f"{name}: {stats['pairs']} pairs and {stats['controls']} controls -> {stats['path']}")
    for direction, families in stats["funnel"].items():
        for family, stages in families.items():
            print(f"  {direction} {family}: " + " -> ".join(f"{stage} {n}" for stage, n in stages.items()))
    print(f"  subsets {stats['subsets']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("splits", help="build the frozen split and its integrity checks")
    split.add_argument("config", nargs="?", default="v0")
    split.add_argument("--check", action="store_true", help="exit 1 on a crossing group or eval_only rows in train")
    build = commands.add_parser("examples", help="serialize a recipe's examples")
    build.add_argument("recipe")
    build.add_argument("--show", type=int, default=0, metavar="N", help="print N serialized examples")
    pair = commands.add_parser("pairs", help="generate the rule-based flip pairs and controls")
    pair.add_argument("recipe")
    args = parser.parse_args(argv)
    if args.command == "splits":
        return _splits(args.config, args.check)
    if args.command == "examples":
        return _examples(args.recipe, args.show)
    return _pairs(args.recipe)


if __name__ == "__main__":
    sys.exit(main())
