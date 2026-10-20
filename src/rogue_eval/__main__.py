"""Results, decisions, comparisons and spend: `python -m rogue_eval {results,decide,compare,budget}`.

results                      rebuild results/results.csv from runs/ and print a summary
decide [ID ...]              print each decision's verdict; --record appends one to decisions/log.md
compare EXP_A EXP_B -t SET   B against A on one test set, with a paired grouped-bootstrap interval
budget --plan USD            ledger spend plus the plan against the spend guard; exits 1 past it
"""

import argparse
import getpass
import json
import sys

import pandas as pd

from rogue_eval import budget, git
from rogue_eval.compare import compare
from rogue_eval.experiments import experiment_ids, read_results, rebuild_results
from rogue_eval.gates import DECISION_IDS, decision, evaluate, load, record, rule
from rogue_eval.metrics import METRICS


def _summary(results: pd.DataFrame) -> str:
    if results.empty:
        return "no results yet: run a recipe (just audit t2-mb, just baseline ...) to write experiments"
    rows = results[results["metric"].isin(["auroc", "tpr@0.01", "pair_acc"])].copy()
    rows["value"] = [
        f"{value:.3f} [{lo:.3f}, {hi:.3f}]" if pd.notna(lo) else ("n/a" if pd.isna(value) else f"{value:.3f}")
        for value, lo, hi in zip(rows["value"], rows["lo"], rows["hi"], strict=True)
    ]
    return rows[["exp_id", "test_set", "metric", "value", "n_pos", "n_neg", "admissible"]].to_string(index=False)


def _results() -> int:
    results, foreign = rebuild_results()
    print(_summary(results))
    if foreign:
        print(f"\nkept rows of {len(foreign)} experiments with no folder under runs/: {', '.join(foreign)}")
    return 0


def _decide(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    gates = load()
    ids = args.ids or list(DECISION_IDS)
    unknown = [name for name in ids if name not in DECISION_IDS]
    if unknown:
        parser.error(f"unknown decision ids: {', '.join(unknown)}")
    if args.record and (len(ids) != 1 or not args.option):
        parser.error("--record takes exactly one decision id and an --option")
    known = set(experiment_ids()) | set(read_results()["exp_id"])
    missing = [name for name in args.exp if name not in known]
    if missing:
        parser.error(f"no experiment folder or results row for: {', '.join(missing)}")
    verdicts = [evaluate(name, gates) for name in ids]
    print(f"{'id':<4} {'due':<23} {'status':<12} detail")
    for verdict in verdicts:
        print(f"{verdict['id']:<4} {', '.join(verdict['due']):<23} {verdict['status']:<12} {verdict['detail']}")
    for verdict in verdicts:
        for warning in verdict["warnings"]:
            print(f"warning: {warning}", file=sys.stderr)
    if args.record:
        by = args.by or git("config", "user.name") or getpass.getuser()
        exps = args.exp or [name for name in verdicts[0]["evidence"] if name in known]
        entry = record(ids[0], args.option, by, exps, args.note, verdicts[0])
        print(f"\nappended to decisions/log.md:\n\n{entry}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    result = compare(args.exp_a, args.exp_b, args.test_set, args.metric, args.n)
    print(json.dumps(result, indent=2))
    return 0


def _budget(args: argparse.Namespace) -> int:
    limit = rule(decision(load(), "D12"), "spend_guard")["limit_usd"]
    ok, message = budget.guard(args.plan, limit)
    print(("ok: " if ok else "refused: ") + message)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rogue_eval", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("results", help="rebuild results/results.csv from runs/")
    decide = commands.add_parser("decide", help="print verdicts; --record appends one to decisions/log.md")
    decide.add_argument("ids", nargs="*", help="decision ids (default: all thirteen)")
    decide.add_argument("--record", action="store_true", help="append a dated entry to decisions/log.md")
    decide.add_argument("--option", help="the option chosen, as it should read in the log")
    decide.add_argument("--note", default="", help="why, in one line")
    decide.add_argument("--by", help="who decided (default: git user.name)")
    decide.add_argument("--exp", nargs="+", default=[], help="experiment ids behind it (default: the evidence)")
    pair = commands.add_parser("compare", help="B against A on one test set")
    pair.add_argument("exp_a")
    pair.add_argument("exp_b")
    pair.add_argument("--test-set", "-t", required=True)
    pair.add_argument("--metric", default="auroc", choices=METRICS)
    pair.add_argument("--n", type=int, default=1000, help="bootstrap resamples")
    spend = commands.add_parser("budget", help="check a planned spend against the guard")
    spend.add_argument("--plan", type=float, required=True, metavar="USD")
    args = parser.parse_args(argv)
    if args.command == "results":
        return _results()
    if args.command == "decide":
        return _decide(args, decide)
    if args.command == "compare":
        return _compare(args)
    return _budget(args)


if __name__ == "__main__":
    sys.exit(main())
