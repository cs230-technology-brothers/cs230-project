"""Spot runs on AWS: `python -m rogue_model.aws {up,pull,check,record}` (`just aws-up`, `just aws-pull`).

up RECIPE ARM [--seeds S ...] [--fold K] [--go] refuses, before planning anything, when
  - the recipe has no shortcut audit (runs/_audit/<recipe>/shortcuts.json), or the audit was made for other examples
    than the recipe builds now (its examples_hash): CPU evidence comes before GPU hours; or
  - ledger spend plus this plan's estimate passes the spend guard (rogue_eval.budget.guard at D12's limit).
The folds are the ones the trainer will train (a fold with no rows, such as LinuxArena's fifth, is skipped), so --fold
must be one of them. Otherwise it prints the plan as one bash script of aws CLI, rsync and ssh commands, and runs it
only with --go: launch a spot instance, push the repository without the licence-restricted tables (and the plan's
experiment folders already here, so a rerun resumes them), rebuild those tables there and stop unless every table's
sha256 matches this machine's (`check`), then train each seed fold by fold, pulling its experiment back after every
fold. When the script exits it pulls each experiment once more (with adapters and checkpoints after a failure, while
the instance still answers), terminates the instance and records its hours in the ledger. So a spot interruption costs
the running fold's steps but no finished fold, and a later `aws up` of the same plan resumes from what came back.
The estimate is GPU-hours per fold run (--gpu-h, else the proposal's estimate for the model) times the runs (seeds
times folds) times the instance's price.

pull EXP rsyncs runs/<exp_id>/ back from ROGUE_AWS_HOST without adapters or checkpoints (--adapters and --checkpoints
keep them), then rebuilds results/results.csv so the experiment's rows are on the board.

Settings come from the environment: ROGUE_AWS_REGION, ROGUE_AWS_AMI, ROGUE_AWS_KEY (key pair), ROGUE_AWS_SG (security
group), ROGUE_AWS_USER (default ubuntu) and ROGUE_AWS_HOST (user@host, for pull). A missing one prints as <NAME> and
blocks --go.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rogue_data import source as catalog
from rogue_eval import budget, gates, runs_dir
from rogue_eval.experiments import exp_id, rebuild_results
from rogue_examples import data, examples, recipe, splits
from rogue_model.lora import arms, model_name
from rogue_model.lora import data as lora_data

GPU_H = {"q06b": 1.2, "q17b": 3.0, "q4b": 8.0}  # per fold run with its eval pack, the proposal's estimates (±50%)
INSTANCES = {"a10g-spot": ("g5.xlarge", True), "a10g-on-demand": ("g5.xlarge", False), "l4-spot": ("g6.xlarge", True)}
SETTINGS = ("ROGUE_AWS_REGION", "ROGUE_AWS_AMI", "ROGUE_AWS_KEY", "ROGUE_AWS_SG")
REMOTE = "cs230-project"
PUSH_EXCLUDES = tuple(  # anchored at the repository root
    f"/{name}"
    for name in (
        ".git",
        ".venv",
        ".claude",
        "data/raw",
        "data/local",
        "data/splits",
        "data/examples",
        "data/pairs",
        "runs",
    )
)
PULL_EXCLUDES = ("adapter/", "checkpoint-*/")
UV = "~/.local/bin/uv"


@dataclass(frozen=True)
class Plan:
    recipe: str
    arm: str
    model: str
    seeds: tuple[int, ...]
    folds: tuple[int | str, ...]  # the fold runs per seed: one, every fold of the cross-fit, or ("all",)
    instance: str
    gpu_h: float  # per fold run

    @property
    def name(self) -> str:
        return f"{self.recipe}__{self.arm}__{self.model}"

    @property
    def runs(self) -> int:
        return len(self.seeds) * len(self.folds)

    @property
    def usd(self) -> float:
        return budget.cost(self.runs * self.gpu_h, self.instance)

    def experiments(self) -> list[str]:
        return [exp_id(self.recipe, self.arm, self.model, seed) for seed in self.seeds]


def setting(name: str) -> str | None:
    return os.environ.get(name) or None


def audit_path(recipe_name: str) -> Path:
    return runs_dir() / "_audit" / recipe_name / "shortcuts.json"


def current_examples_hash(chosen: recipe.Recipe) -> str:
    """The examples hash the recipe builds from the tables here now, without building anything."""
    split_hash = splits.split_hash(splits.load_config(chosen.split.config), data.hashes())
    return examples.examples_hash(chosen, split_hash)


def audit_problem(chosen: recipe.Recipe) -> str | None:
    """Why the recipe's shortcut audit cannot back a GPU run, or None when it is there and fresh."""
    path = audit_path(chosen.name)
    if not path.exists():
        return f"no shortcut audit of {chosen.name} at {path}: run `just audit {chosen.name}` first"
    found = json.loads(path.read_text(encoding="utf-8")).get("examples_hash")
    wanted = current_examples_hash(chosen)
    if found != wanted:
        return (
            f"the shortcut audit of {chosen.name} is stale: it scored examples {found}, the recipe now builds "
            f"{wanted} (recipe, split or tables changed); run `just audit {chosen.name}` again"
        )
    return None


def guard_limit() -> float:
    return float(gates.rule(gates.decision(gates.load(), "D12"), "spend_guard")["limit_usd"])


def lora_arm(name: str) -> arms.Arm:
    arm = arms.load(name)
    if arm.kind != "lora":
        raise ValueError(f"arm {name} is {arm.kind}; aws up trains LoRA arms")
    return arm


def make_plan(args: argparse.Namespace, chosen: recipe.Recipe, arm: arms.Arm) -> Plan:
    """The plan for the recipe's folds as the trainer counts them (building its examples here when they are missing)."""
    model = model_name(args.model or arm.model)
    frame, _, _ = lora_data.rows(chosen, arm)
    available = lora_data.folds(frame, chosen.split.folds)
    if args.fold is not None and available == [lora_data.ALL]:
        raise ValueError(f"recipe {args.recipe} has no cross-fitted pack, so no --fold")
    if args.fold is not None and args.fold not in available:
        raise ValueError(f"recipe {args.recipe} has folds {available}; there is no fold {args.fold}")
    folds = (args.fold,) if args.fold is not None else tuple(available)
    gpu_h = args.gpu_h if args.gpu_h is not None else GPU_H[model]
    return Plan(args.recipe, args.arm, model, tuple(args.seeds), folds, args.instance, gpu_h)


def local_sources() -> list[str]:
    """The sources whose tables may not be redistributed, so the instance rebuilds them."""
    return [source_id for source_id in catalog.all_ids() if not catalog.load(source_id)[0].redistribute]


def _value(name: str) -> str:
    return setting(name) or f"<{name}>"


def _launch(plan: Plan) -> str:
    """aws ec2 run-instances for the plan, printing the instance id."""
    region, ami, key, group = (shlex.quote(_value(name)) for name in SETTINGS)
    instance_type, spot = INSTANCES[plan.instance]
    parts = [
        f"aws ec2 run-instances --region {region} --image-id {ami} --instance-type {instance_type}",
        f"--key-name {key} --security-group-ids {group}",
        "--instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time}'" if spot else "",
        "--block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=200,VolumeType=gp3}'",
        f"--tag-specifications 'ResourceType=instance,Tags=[{{Key=Name,Value=rogue-{plan.name}}}]'",
        "--query 'Instances[0].InstanceId' --output text",
    ]
    return " \\\n  ".join(part for part in parts if part)


def script(plan: Plan) -> str:
    """The bash script that runs the plan."""
    q = shlex.quote
    region = q(_value("ROGUE_AWS_REGION"))
    remote = f"{setting('ROGUE_AWS_USER') or 'ubuntu'}@$HOST"
    ssh = f'ssh -o StrictHostKeyChecking=accept-new "{remote}"'
    hashes = q(str(runs_dir() / "_aws" / plan.name / "hashes.json"))
    pushed = f".rogue-hashes-{plan.name}.json"
    sources = " ".join(local_sources())
    spend = f"uv run python -m rogue_model.aws record {q(plan.name)} --instance {plan.instance}"
    describe = f'aws ec2 describe-instances --region {region} --instance-ids "$ID"'
    terminate = f'aws ec2 terminate-instances --region {region} --instance-ids "$ID" > /dev/null'
    rebuild = (
        f"cd {REMOTE} && {UV} sync --group train --quiet && {UV} run python -m rogue_data fetch {sources} && "
        f"{UV} run python -m rogue_data build {sources} && {UV} run python -m rogue_model.aws check {pushed}"
    )
    summary = (
        f"# {plan.name}: seeds {', '.join(map(str, plan.seeds))}; folds {', '.join(map(str, plan.folds))}; "
        f"{plan.runs} fold run(s) on {plan.instance}, about {plan.runs * plan.gpu_h:.1f} GPU-h, ${plan.usd:.2f}"
    )
    names = " ".join(plan.experiments())
    pull = f'uv run python -m rogue_model.aws pull "$@" --host "{remote}"'
    lines = [
        "#!/usr/bin/env bash",
        summary,
        "set -euo pipefail",
        'HOST=""',
        f'pull_back() {{ {pull} || echo "could not pull $1" >&2; }}',
        f"ID=$({_launch(plan)})",
        "START=$(date +%s)",
        "finish() {",
        "  status=$?",
        '  if [ -n "$HOST" ]; then',
        f"    for name in {names}; do",
        '      if [ "$status" -eq 0 ]; then pull_back "$name"; else pull_back "$name" --adapters --checkpoints; fi',
        "    done",
        "  fi",
        f"  {terminate}",
        f"  {spend} --seconds $(( $(date +%s) - START ))",
        "}",
        "trap finish EXIT",
        f'aws ec2 wait instance-status-ok --region {region} --instance-ids "$ID"',
        f"HOST=$({describe} --query 'Reservations[0].Instances[0].PublicDnsName' --output text)",
        f"uv run python -m rogue_model.aws check {hashes} --write",
        "rsync -az " + " ".join(f"--exclude {q(item)}" for item in PUSH_EXCLUDES) + f' ./ "{remote}:{REMOTE}/"',
        f'rsync -az {hashes} "{remote}:{REMOTE}/{pushed}"',
        f"{ssh} 'mkdir -p {REMOTE}/runs'",
    ]
    for name in plan.experiments():
        local = q(str(runs_dir() / name))
        lines.append(f'if [ -d {local} ]; then rsync -az {local}/ "{remote}:{REMOTE}/runs/{name}/"; fi')
    lines += [
        f"{ssh} 'command -v {UV} > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh'",
        f"{ssh} '{rebuild}'",
    ]
    train = f"{UV} run --group train python -m rogue_model.lora train {plan.recipe} {plan.arm}"
    for seed, name in zip(plan.seeds, plan.experiments(), strict=True):
        for k in plan.folds:
            fold = "" if k == lora_data.ALL else f" --fold {k}"
            options = f"--seed {seed}{fold} --model {plan.model} --instance {plan.instance}"
            lines += [f"{ssh} 'cd {REMOTE} && {train} {options}'", f"pull_back {name}"]
    return "\n".join(lines) + "\n"


def up(args: argparse.Namespace) -> int:
    chosen, arm = recipe.load(args.recipe), lora_arm(args.arm)
    problem = audit_problem(chosen)
    if problem:
        print(f"refused: {problem}", file=sys.stderr)
        return 1
    plan = make_plan(args, chosen, arm)
    ok, message = budget.guard(plan.usd, guard_limit())
    if not ok:
        print(f"refused: {message}", file=sys.stderr)
        return 1
    print(f"# ok: {message}")
    text = script(plan)
    print(text, end="")
    if not args.go:
        print("# dry run: nothing ran; --go runs this script")
        return 0
    missing = [name for name in SETTINGS if not setting(name)]
    if missing:
        print(f"refused: set {', '.join(missing)} before --go", file=sys.stderr)
        return 1
    folder = runs_dir() / "_aws" / plan.name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "up.sh").write_text(text, encoding="utf-8")
    return subprocess.run(["bash", str(folder / "up.sh")], check=False).returncode


def pull_command(experiment: str, host: str, adapters: bool = False, checkpoints: bool = False) -> list[str]:
    excludes = [item for item, keep in zip(PULL_EXCLUDES, (adapters, checkpoints), strict=True) if not keep]
    target = runs_dir() / experiment
    return [
        "rsync",
        "-az",
        *(f"--exclude={item}" for item in excludes),
        f"{host}:{REMOTE}/runs/{experiment}/",
        f"{target}/",
    ]


def pull(args: argparse.Namespace) -> int:
    host = args.host or setting("ROGUE_AWS_HOST")
    if not host:
        print("refused: pass --host user@host or set ROGUE_AWS_HOST", file=sys.stderr)
        return 1
    command = pull_command(args.exp, host, args.adapters, args.checkpoints)
    print(" ".join(shlex.quote(part) for part in command))
    if args.dry_run:
        return 0
    (runs_dir() / args.exp).mkdir(parents=True, exist_ok=True)
    code = subprocess.run(command, check=False).returncode
    if code == 0:
        results, _ = rebuild_results()
        print(f"results/results.csv rebuilt: {int(results['exp_id'].eq(args.exp).sum())} rows for {args.exp}")
    return code


def check(args: argparse.Namespace) -> int:
    """With --write, record this machine's table hashes; without, compare the tables here against them."""
    path = Path(args.hashes)
    found = data.hashes()
    if args.write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(found, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote the sha256 of {len(found)} tables to {path}")
        return 0
    wanted: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    differ = sorted(name for name in set(wanted) | set(found) if wanted.get(name) != found.get(name))
    if differ:
        print(f"tables differ from the planning machine's: {', '.join(differ)}", file=sys.stderr)
        return 1
    print(f"all {len(found)} tables match")
    return 0


def record(args: argparse.Namespace) -> int:
    gpu_h = args.seconds / 3600
    usd = budget.cost(gpu_h, args.instance)
    budget.record(args.name, f"aws {args.instance}", round(gpu_h, 4), round(usd, 4), "instance lifetime, aws up")
    print(f"recorded {gpu_h:.2f} GPU-h, ${usd:.2f} for {args.name}")
    return 0


def _positive(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {text}")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rogue_model.aws", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("up", help="plan a spot run; refuses past the guard or without a fresh audit")
    launch.add_argument("recipe")
    launch.add_argument("arm")
    launch.add_argument("--seeds", type=int, nargs="+", default=[0])
    launch.add_argument("--fold", type=int, help="one fold of the cross-fit (default: every fold)")
    launch.add_argument("--model", help="q06b, q17b or q4b (default: the arm's)")
    launch.add_argument("--instance", choices=sorted(INSTANCES), default="a10g-spot")
    launch.add_argument("--gpu-h", type=_positive, help="GPU-hours per fold run (default: the model's estimate)")
    launch.add_argument("--go", action="store_true", help="run the plan instead of printing it")
    back = commands.add_parser("pull", help="copy an experiment folder back, without adapters")
    back.add_argument("exp")
    back.add_argument("--host", help="user@host (default: ROGUE_AWS_HOST)")
    back.add_argument("--adapters", action="store_true", help="also copy the adapters")
    back.add_argument("--checkpoints", action="store_true", help="also copy the checkpoints, so a rerun resumes")
    back.add_argument("--dry-run", action="store_true", help="print the rsync command only")
    tables = commands.add_parser("check", help="compare the tables here with the planning machine's hashes")
    tables.add_argument("hashes")
    tables.add_argument("--write", action="store_true", help="write this machine's hashes instead")
    spend = commands.add_parser("record", help="append an instance's lifetime to the spend ledger")
    spend.add_argument("name")
    spend.add_argument("--seconds", type=float, required=True)
    spend.add_argument("--instance", choices=sorted(INSTANCES), required=True)
    args = parser.parse_args(argv)
    try:
        handler = {"up": up, "pull": pull, "check": check, "record": record}[args.command]
        return handler(args)
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
