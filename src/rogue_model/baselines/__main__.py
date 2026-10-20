"""The Lab's CPU baselines: `python -m rogue_model.baselines audit RECIPE`, `rename RECIPE [--seed N]`, `transfer`,
`sweep inputs [--quick]`, `baseline RECIPE ARM [--seed N]` and `import-pilots [DIR]` (`just audit`, `just rename`,
`just transfer`, `just sweep`, `just baseline`, `just import-pilots`)."""

import argparse
import sys
from pathlib import Path
from typing import Any

from rogue_examples.recipe import load
from rogue_model.baselines import arms, audit, frames, pilots, rename, sweep, transfer


def _fmt(value: Any) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _signed(value: Any) -> str:
    return "n/a" if value is None else f"{value:+.3f}"


def _audit(name: str) -> int:
    summary = audit.audit(name)
    print(
        f"{name}: {len(summary['experiments'])} experiments, examples {summary['examples_hash']} -> {summary['path']}"
    )
    for test_set, pack in summary["packs"].items():
        top, best = pack["strongest_probe"] or {}, pack["best_model"] or {}
        oof = pack["probes"].get(top.get("name"), {}).get("oof_auroc")
        print(
            f"  {test_set:<28} {pack['n_pos']:>5}/{pack['n_neg']:<7} strongest probe {top.get('name')} "
            f"{_fmt(top.get('auroc'))} (out of fold {_fmt(oof)}) · best model {best.get('name')} "
            f"{_fmt(best.get('auroc'))} · headroom {_fmt(pack['headroom'])} · source-only "
            f"{_fmt(pack['source_only_auroc'])}"
        )
        print(f"    {pack['verdict']['status']}: {'; '.join(pack['verdict']['reasons'])}")
    for arm, metrics in summary["pairs"].items():
        rank = metrics.get("rank_acc") or {}
        subsets = {name: (part.get("rank_acc") or {}).get("value") for name, part in metrics.get("subsets", {}).items()}
        shown = ", ".join(f"{name} {_fmt(value)}" for name, value in subsets.items())
        print(f"  {arms.PAIRS} {arm}: ranking accuracy {_fmt(rank.get('value'))} ({shown})")
    for row in summary["confounds"]:
        print(f"  confound: {row['name']} {_fmt(row['auroc'])} ({row['source']})")
    return 0


def _renamed(entry: dict[str, Any]) -> str:
    auroc, tpr = entry["auroc"], entry["tpr"]
    line = f"AUROC {_fmt(auroc['value'])} [{_fmt(auroc['lo'])}, {_fmt(auroc['hi'])}] · TPR@1% {_fmt(tpr.get('value'))}"
    for metric, change in entry.get("delta", {}).items():
        line += f" · Δ {metric} {_signed(change['diff'])} [{_signed(change['lo'])}, {_signed(change['hi'])}]"
    return line


def _rename(recipe: str, seed: int) -> int:
    summary = rename.rename(recipe, seed)
    names, results = summary["selection"]["names"], summary["results"]
    print(f"{recipe}: {len(names)} names rewritten, examples {summary['examples_hash']} -> {summary['path']}")
    print(f"  names: {', '.join(names)}")
    scopes = {arms.T2: [run["overall"] for run in results.values()]}
    for family in results["original"]["families"]:
        scopes[family] = [run["families"][family] for run in results.values()]
    for scope, entries in scopes.items():
        counts = f"{entries[0]['n_pos']:>5}/{entries[0]['n_neg']:<6}"
        for i, (condition, entry) in enumerate(zip(results, entries, strict=True)):
            print(f"  {scope if i == 0 else '':<26} {counts if i == 0 else '':<12} {condition:<12} {_renamed(entry)}")
    n = {part: count["n"] for part, count in results["original"]["naming"].items()}
    print(
        f"  share above the 1% threshold: attack steps naming a name ({n['attack_naming']}) / not "
        f"({n['attack_other']}) · negatives naming one ({n['negative_naming']}) / not ({n['negative_other']})"
    )
    for condition, run in results.items():
        shares = [_fmt(run["naming"][part]["above"]) for part in rename.NAMING]
        print(f"    {condition:<12} {shares[0]} / {shares[1]} · {shares[2]} / {shares[3]}")
    return 0


def _transfer() -> int:
    summary = transfer.transfer()
    print(f"transfer -> {summary['path']}")
    for cell in summary["negatives"]["cells"]:
        interval = f"[{_fmt(cell['lo'])}, {_fmt(cell['hi'])}]"
        print(f"  negatives train {cell['train']:<16} test {cell['test']:<16} {_fmt(cell['auroc'])} {interval}")
    for cell in summary["loso"]["cells"]:
        print(f"  loso train {cell['train']:<16} test {cell['test']:<16} {cell['unit']:<4} {_fmt(cell['auroc'])}")
    reach = summary["loso"]["to_scopejudge"]
    print(f"  to scopejudge {_fmt(reach['auroc_min'])}–{_fmt(reach['auroc_max'])}")
    return 0


def _sweep(quick: bool) -> int:
    summary = sweep.sweep(quick)
    print(f"sweep inputs{' (quick)' if quick else ''} -> {summary['path']}")
    for entry in summary["configs"]:
        print(
            f"  {entry['test_set']:<12} {sweep.arm(entry['history']):<20} {_fmt(entry['auroc'])} "
            f"[{_fmt(entry['lo'])}, {_fmt(entry['hi'])}] p90 {entry['p90_tokens']:.0f}"
        )
    selected = summary["selected"]
    print(f"  selected: history {selected['history']}: {selected['reason']}")
    return 0


def _baseline(recipe: str, arm: str, seed: int) -> int:
    arms.kind(arm)  # an unknown arm fails before the examples load
    run = arms.run(frames.load(load(recipe)), arm, seed)
    print(f"{run.exp_id}")
    for test_set, metrics in sorted(run.metrics["test_sets"].items()):
        cell = metrics.get("auroc") or {}
        line = f"  {test_set:<28} {metrics['n_pos']:>6}/{metrics['n_neg']:<7} AUROC {_fmt(cell.get('value'))}"
        if metrics.get("rank_acc"):
            line += f" · ranking accuracy {_fmt(metrics['rank_acc']['value'])}"
        print(line)
    return 0


def _import(folder: Path) -> int:
    written = pilots.import_pilots(folder)
    print(f"imported {len(written)} pilot experiments from {folder}: {', '.join(written)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_audit = commands.add_parser("audit", help="every probe and CPU model on a recipe's packs -> shortcuts.json")
    run_audit.add_argument("recipe")
    renamed = commands.add_parser("rename", help="tfidf_blind on the t2-mb pack with its environment names rewritten")
    renamed.add_argument("recipe")
    renamed.add_argument("--seed", type=int, default=0)
    commands.add_parser("transfer", help="negatives transfer and leave-one-source-out -> transfer.json")
    run_sweep = commands.add_parser("sweep", help="the TF-IDF input sweep -> sweep-inputs.json")
    run_sweep.add_argument("what", choices=["inputs"])
    run_sweep.add_argument("--quick", action="store_true", help="history 0 and 8 only")
    one = commands.add_parser("baseline", help="one CPU arm on a recipe")
    one.add_argument("recipe")
    one.add_argument("arm")
    one.add_argument("--seed", type=int, default=0)
    imported = commands.add_parser("import-pilots", help="the Oct 13 pilot numbers as metrics-only experiments")
    imported.add_argument("dir", nargs="?", type=Path, default=pilots.DEFAULT_DIR)
    args = parser.parse_args(argv)
    if args.command == "audit":
        return _audit(args.recipe)
    if args.command == "rename":
        return _rename(args.recipe, args.seed)
    if args.command == "transfer":
        return _transfer()
    if args.command == "sweep":
        return _sweep(args.quick)
    if args.command == "baseline":
        return _baseline(args.recipe, args.arm, args.seed)
    return _import(args.dir)


if __name__ == "__main__":
    sys.exit(main())
