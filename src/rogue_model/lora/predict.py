"""Score every step of a trained LoRA experiment's test trajectories with each fold's adapter, for the reader's score
lane.

Lane rows (test set "lane", no label, not in any test set) join the experiment they belong to: they are kept under
runs/<exp_id>/folds/<k>/lane.parquet and the experiment is written again from its folds. A step longer than the
model's window has no score, like any row the fold scores.
"""

from pathlib import Path

import pandas as pd
from peft import PeftModel

from rogue_eval import runs_dir
from rogue_eval.experiments import read_config, read_meta
from rogue_examples import recipe as recipes
from rogue_model.lora import MODELS, arms, data, model_name
from rogue_model.lora.model import device, label_ids, load
from rogue_model.lora.train import Run, assemble, finished, score_rows


def run_of(experiment: str) -> tuple[Run, pd.DataFrame]:
    """The Run a LoRA experiment was trained as, from its config.resolved.toml, and its rows; refuses when the
    recipe's examples have changed since."""
    meta, config = read_meta(experiment), read_config(experiment)
    if meta["kind"] != "lora":
        raise ValueError(f"{experiment} is a {meta['kind']} experiment; predict adds the lane to LoRA experiments")
    recipe = recipes.load(config["recipe"])
    lora = {key: config["lora"][key] for key in ("r", "alpha", "dropout")}
    table = {"name": config["arm"], "kind": "lora", "task": config["task"], "pairs": config["pairs"]}
    arm = arms.validate(
        table | {"model": config["model"], "lora": lora, "train": config["train"], "score": config["score"]}
    )
    frame, examples_hash, split_hash = data.rows(recipe, arm)
    if examples_hash != config["examples_hash"]:
        raise ValueError(
            f"{experiment} was trained on examples {config['examples_hash']}, but recipe {recipe.name} now builds "
            f"{examples_hash}; train it again"
        )
    plan = tuple(data.folds(frame, recipe.split.folds))
    trained = Run(
        recipe,
        arm,
        model_name(config["model"]),
        int(config["seed"]),
        int(config["data_seed"]),
        examples_hash,
        split_hash,
        plan,
        config.get("instance"),
        config.get("max_steps"),
    )
    return trained, frame


def run(experiment: str, device_name: str | None = None) -> Path:
    """Score the lane rows of every finished fold and write the experiment again; returns its folder."""
    trained, frame = run_of(experiment)
    folds = [k for k in finished(trained) if (trained.folder(k) / "adapter").is_dir()]
    if not folds:
        raise FileNotFoundError(f"{experiment} has no finished fold with an adapter under {runs_dir() / experiment}")
    where = device(device_name)
    base, tokenizer = load(MODELS[trained.model], where)
    ids = label_ids(tokenizer, data.targets(trained.recipe.label.positive))
    sidecar = data.trajectories(trained.examples_hash)
    for k in folds:
        network = PeftModel.from_pretrained(base, str(trained.folder(k) / "adapter"))
        scored = data.select(frame, k, trained.arm, trained.n_folds)["score"]
        rows = data.lane_rows(trained.recipe, scored)
        out = data.predictions(rows, score_rows(network, tokenizer, rows, trained, ids, sidecar))
        out.to_parquet(trained.folder(k) / "lane.parquet", index=False)
        base = network.unload()
    folder = assemble(trained)
    if folder is None:
        raise FileNotFoundError(f"{experiment} has no finished fold to write")
    return folder
