"""The LoRA commands (they need the train group: `uv run --group train python -m rogue_model.lora ...`).

train RECIPE ARM [--seed S] [--fold K]  train every fold not done yet (or fold K), then write the experiment
predict EXP                             add every step of the test trajectories, the reader's score lane
bench MODEL [--steps N]                 training and scoring tokens/s on this machine -> runs/_bench/
prompted RECIPE [--arm prompted]        score the recipe with the instruct model and a fixed prompt, no training
"""

import argparse
import sys

from rogue_eval import budget


def _report(folder: object) -> int:
    if folder is None:
        print("no fold finished, so no experiment was written")
        return 1
    print(f"wrote {folder}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rogue_model.lora", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train a LoRA arm: every fold, or one with --fold")
    train.add_argument("recipe")
    train.add_argument("arm")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--fold", type=int, help="train only this fold of the cross-fit")
    train.add_argument("--model", help="q06b, q17b or q4b (default: the arm's)")
    train.add_argument("--data-seed", type=int, help="the data-order seed (default: the seed)")
    train.add_argument("--n-train", type=int, help="examples per fold (default: the arm's n_train; 0 for all)")
    train.add_argument("--max-steps", type=int, help="stop after this many optimizer steps (a smoke test)")
    train.add_argument("--device", help="cpu, mps or cuda (default: the best available)")
    train.add_argument("--instance", choices=sorted(budget.PRICES), help="the AWS price that meta.json's usd uses")
    train.add_argument("--restart", action="store_true", help="discard the folds' checkpoints and train them again")
    predict = commands.add_parser("predict", help="score every step of an experiment's test trajectories (the lane)")
    predict.add_argument("exp")
    predict.add_argument("--device")
    bench = commands.add_parser("bench", help="tokens/s for LoRA training and scoring")
    bench.add_argument("model", help="q06b, q17b, q4b or an alias such as qwen3-0.6b")
    bench.add_argument("--steps", type=int, default=5)
    bench.add_argument("--batch", type=int, default=8)
    bench.add_argument("--tokens", type=int, default=1024, help="sequence length")
    bench.add_argument("--arm", default="lora-blind", help="whose rank and gradient checkpointing to use")
    bench.add_argument("--device")
    prompted = commands.add_parser("prompted", help="the prompted instruct-model row")
    prompted.add_argument("recipe")
    prompted.add_argument("--arm", default="prompted")
    prompted.add_argument("--seed", type=int, default=0)
    prompted.add_argument("--device")
    args = parser.parse_args(argv)
    if args.command == "train":
        from rogue_model.lora.train import train as run_train

        folder = run_train(
            args.recipe,
            args.arm,
            args.seed,
            args.fold,
            args.model,
            args.data_seed,
            args.n_train,
            args.max_steps,
            args.device,
            args.instance,
            args.restart,
        )
        return _report(folder)
    if args.command == "predict":
        from rogue_model.lora.predict import run as run_predict

        return _report(run_predict(args.exp, args.device))
    if args.command == "bench":
        from rogue_model.lora.bench import run as run_bench

        path = run_bench(args.model, args.steps, args.batch, args.tokens, args.arm, device_name=args.device)
        print(path.read_text(encoding="utf-8"))
        return 0
    from rogue_model.lora.prompted import run as run_prompted

    return _report(run_prompted(args.recipe, args.arm, args.seed, args.device))


if __name__ == "__main__":
    sys.exit(main())
