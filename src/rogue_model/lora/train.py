"""Train a LoRA arm on a recipe: one fold of the cross-fit (--fold k) or every fold in turn, then write the
experiment from the folds done so far, so a partial cross-fit is an ordinary experiment over its folds' rows.

A transformers Trainer subclass computes cross-entropy over the two label logits at the last position (model.py);
LoRA sits on every linear layer with the arm's rank and alpha. Training and dev batches are built by length within
the arm's score.batch_tokens (Batches, from model.batches; at most train.batch and score.batch texts each), the
training ones shuffled per epoch from the data seed, and every text weighs the same in the loss whatever the size of
its batch. Each fold checkpoints every save_steps optimizer steps into runs/<exp_id>/folds/<k>/ and resumes from its
last checkpoint when run again, refusing one made for another plan (other examples, arm settings, model, seeds or
--max-steps; --restart starts the fold over), and no experiment mixes folds finished for different plans. A
--max-steps run is a smoke test: its max_steps is in the plan, in config.resolved.toml and in a tag, so a full run
never takes its folds for finished ones. The dev AUROC at every eval step (so at every checkpoint) becomes the fold's
curve; the experiment's curve is the folds' mean over the stretch they share. A fold without dev rows of both labels
has none.
config.resolved.toml carries n_train and deny_share (the folds' mean), p90_tokens of the training texts, over_window
(the training and dev rows longer than the model's window, skipped and left out of the curve: each row once, however
many folds skipped it, from the folds' over_window.parquet; the per-fold counts are under [crossfit]), the recipe's
[serializer], [lora] and the folds done under [crossfit]; tokens_per_s counts training tokens over the training
time, dev evaluations included. metrics.json carries over_window per test set: its rows left unscored.
"""

import gc
import hashlib
import json
import platform
import shutil
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Sampler
from transformers import Trainer, TrainingArguments

from rogue_eval import budget, runs_dir
from rogue_eval.experiments import exp_id, write_experiment
from rogue_eval.metrics import auroc
from rogue_examples import recipe as recipes
from rogue_examples.recipe import Recipe
from rogue_model.lora import MODELS, arms, data, model_name, revision_label
from rogue_model.lora.arms import Arm
from rogue_model.lora.model import (
    batches,
    collate,
    device,
    encode_within,
    head_logits,
    label_ids,
    lengths,
    limit,
    load,
    loss,
    score,
    score_ids,
    seeds,
)

CHECKPOINTS_KEPT = 2
LOG_STEPS = 10


@dataclass(frozen=True)
class Run:
    """What one LoRA experiment is: everything its folds share."""

    recipe: Recipe
    arm: Arm
    model: str  # short name
    seed: int
    data_seed: int
    examples_hash: str
    split_hash: str
    plan: tuple[int | str, ...]  # the folds, or ("all",)
    instance: str | None = None  # an AWS price key, so meta.json carries the spend
    max_steps: int | None = None  # a smoke test's optimizer steps per fold; None trains the arm's epochs

    @property
    def exp_id(self) -> str:
        return exp_id(self.recipe.name, self.arm.name, self.model, self.seed)

    def folder(self, k: int | str) -> Path:
        return runs_dir() / self.exp_id / "folds" / str(k)

    @property
    def n_folds(self) -> int | None:
        return data.fold_count(self.plan, self.recipe.split.folds)


class Batches(Sampler[list[int]]):
    """The Trainer's batches: the texts grouped by length within the token budget (model.batches), in that order for
    the dev set and, with a seed, shuffled per epoch for training. The order of an epoch comes from the seed and the
    epoch the Trainer sets (set_epoch), so a resumed fold draws the one it left; accelerate reads batch_size."""

    def __init__(self, lengths: Sequence[int], batch: int, batch_tokens: int, seed: int | None = None) -> None:
        self.batches = batches(lengths, batch, batch_tokens)
        self.batch_size = batch
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def order(self, epoch: int) -> list[int]:
        if self.seed is None:
            return list(range(len(self.batches)))
        generator = torch.Generator().manual_seed(self.seed + epoch)
        return torch.randperm(len(self.batches), generator=generator).tolist()

    def __iter__(self) -> Iterator[list[int]]:
        return (self.batches[i] for i in self.order(self.epoch))

    def __len__(self) -> int:
        return len(self.batches)

    def seen(self, steps: int, accumulation: int) -> int:
        """The texts trained on after `steps` optimizer steps of `accumulation` batches each (fewer at an epoch's
        end)."""
        per_epoch = -(-len(self.batches) // accumulation)
        epochs, rest = divmod(steps, per_epoch)
        picked = self.order(epochs)[: rest * accumulation]
        return epochs * sum(map(len, self.batches)) + sum(len(self.batches[i]) for i in picked)


class LabelTrainer(Trainer):
    """A Trainer whose loss is cross-entropy over the two label logits, whose predictions are scores and whose
    dataloaders draw Batches (by length, within the token budget) instead of its fixed-count samplers. A batch's loss
    is the sum over its texts divided by the texts of the whole accumulation window, so every text weighs the same
    whatever the size of its batch."""

    loss_is_scaled_for_ga = True  # compute_loss divides by the window's texts, so Trainer must not divide again

    def __init__(
        self,
        *args: Any,
        label_ids: tuple[int, int],
        train_batches: Batches,
        dev_batches: Batches | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.label_ids = label_ids
        self.train_batches = train_batches
        self.dev_batches = dev_batches

    def _loader(self, dataset: Any, drawn: Batches | None) -> DataLoader:
        loader = DataLoader(
            dataset, batch_sampler=drawn, collate_fn=self.data_collator, pin_memory=self.args.dataloader_pin_memory
        )
        return self.accelerator.prepare(loader)

    def get_train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, self.train_batches)

    def get_eval_dataloader(self, eval_dataset: Any = None) -> DataLoader:
        return self._loader(self.eval_dataset, self.dev_batches)

    def get_batch_samples(self, epoch_iterator: Iterator[Any], num_batches: int, device: Any) -> tuple[list, Any]:
        """The accumulation window's batches and how many texts they hold, which compute_loss divides by."""
        samples, _ = super().get_batch_samples(epoch_iterator, num_batches, device)
        return samples, sum(len(batch["labels"]) for batch in samples)

    def _logits(self, network: Any, inputs: dict[str, Any]) -> Any:
        """The head reads the decoder directly, past the forward that accelerate wraps in autocast, so it casts
        here."""
        unwrapped = self.accelerator.unwrap_model(network)
        with torch.autocast(self.args.device.type, dtype=torch.bfloat16, enabled=self.args.bf16):
            return head_logits(unwrapped, inputs["input_ids"], inputs["attention_mask"], self.label_ids)

    def compute_loss(
        self, model: Any, inputs: dict[str, Any], return_outputs: bool = False, num_items_in_batch: Any = None
    ) -> Any:
        logits = self._logits(model, inputs)
        value = loss(logits, inputs["labels"], num_items_in_batch)
        return (value, logits) if return_outputs else value

    def prediction_step(
        self, model: Any, inputs: dict[str, Any], prediction_loss_only: bool, ignore_keys: list[str] | None = None
    ) -> tuple[Any, Any, Any]:
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            logits = self._logits(model, inputs)
        return loss(logits, inputs["labels"]).detach(), score(logits).detach(), inputs["labels"]


def lora_config(arm: Arm) -> LoraConfig:
    return LoraConfig(
        r=arm.lora.r,
        lora_alpha=arm.lora.alpha,
        lora_dropout=arm.lora.dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )


def _items(ids: list[list[int]], labels: np.ndarray) -> list[dict[str, Any]]:
    return [{"input_ids": item, "labels": int(label)} for item, label in zip(ids, labels, strict=True)]


def _dev_metrics(owners: np.ndarray, labels: np.ndarray, drawn: Batches) -> Any:
    """compute_metrics for the dev set: AUROC over its rows, a run's step scores mean-pooled; the predictions come in
    the order of the dev batches."""
    order = np.concatenate(drawn.batches)

    def compute(prediction: Any) -> dict[str, float]:
        scores = np.empty(len(order))
        scores[order] = np.asarray(prediction.predictions, dtype=float).reshape(-1)
        return {"auroc": auroc(labels, data.pooled(scores, owners, len(labels)))}

    return compute


def _plan_record(run: Run, k: int | str, train: pd.DataFrame) -> dict[str, Any]:
    ids = "\n".join(sorted(train["example_id"].astype(str)))
    return {
        "exp_id": run.exp_id,
        "fold": str(k),
        "examples_hash": run.examples_hash,
        "train_ids_sha256": hashlib.sha256(ids.encode()).hexdigest(),
        "arm": asdict(replace(run.arm, description="")),
        "model": run.model,
        "seed": run.seed,
        "data_seed": run.data_seed,
        "max_steps": run.max_steps,
    }


def _last_checkpoint(folder: Path) -> str | None:
    """The newest complete checkpoint in the fold's folder: the trainer writes trainer_state.json last, so a save cut
    short (a killed process, a copy pulled mid-save) has none and is passed over."""
    steps = {
        int(path.name.removeprefix("checkpoint-")): path
        for path in folder.glob("checkpoint-*")
        if path.name.removeprefix("checkpoint-").isdigit() and (path / "trainer_state.json").is_file()
    }
    return str(steps[max(steps)]) if steps else None


def _check_plan(folder: Path, record: dict[str, Any]) -> None:
    """Refuse to resume checkpoints made for another plan; write the plan for a fresh fold."""
    path = folder / "plan.json"
    if path.exists() and _last_checkpoint(folder):
        before = json.loads(path.read_text(encoding="utf-8"))
        changed = sorted(key for key in record if before.get(key) != record[key])
        if changed:
            raise ValueError(
                f"{folder} holds checkpoints for another plan ({', '.join(changed)} differ); "
                "pass --restart to train this fold from scratch"
            )
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def _curve(history: list[dict[str, Any]], drawn: Batches, accumulation: int) -> pd.DataFrame:
    """The fold's dev AUROC by training texts seen, one point per evaluated step."""
    points = {int(entry["step"]): float(entry["eval_auroc"]) for entry in history if "eval_auroc" in entry}
    steps = sorted(points)
    return pd.DataFrame(
        {
            "examples_seen": [drawn.seen(step, accumulation) for step in steps],
            "dev_auroc": [points[step] for step in steps],
            "step": steps,
        }
    )


def _arguments(run: Run, folder: Path, where: torch.device, has_dev: bool) -> Any:
    cfg = run.arm.train
    return TrainingArguments(
        output_dir=str(folder),
        per_device_train_batch_size=cfg.batch,
        per_device_eval_batch_size=run.arm.score.batch,
        gradient_accumulation_steps=cfg.accumulation,
        num_train_epochs=cfg.epochs,
        max_steps=run.max_steps or -1,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=cfg.warmup,
        weight_decay=0.0,
        bf16=where.type == "cuda",
        gradient_checkpointing=cfg.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps" if has_dev else "no",
        eval_steps=cfg.eval_steps,
        eval_on_start=has_dev,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=CHECKPOINTS_KEPT,
        logging_steps=LOG_STEPS,
        report_to="none",
        seed=run.seed,
        data_seed=run.data_seed,
        use_cpu=where.type == "cpu",
        remove_unused_columns=False,
        dataloader_pin_memory=where.type == "cuda",
        disable_tqdm=True,
    )


def _elapsed(folder: Path, seconds: float) -> float:
    """Add a session's seconds to the fold's running total, so a resumed fold reports all of its time."""
    path = folder / "elapsed.json"
    total = (json.loads(path.read_text(encoding="utf-8"))["seconds"] if path.exists() else 0.0) + seconds
    path.write_text(json.dumps({"seconds": round(total, 1)}) + "\n", encoding="utf-8")
    return total


def _release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


Measured = tuple[list[str], np.ndarray, np.ndarray]  # rows' texts, each text's row, which rows are over the window


def score_rows(
    network: Any,
    tokenizer: Any,
    rows: pd.DataFrame,
    run: Run,
    ids: tuple[int, int],
    sidecar: pd.DataFrame,
    measured: Measured | None = None,
) -> Any:
    """Each row's score from the network (a run's steps mean-pooled), NaN for a row longer than the window. `measured`
    is the rows' texts as _fit built and measured them, so a fold serializes and measures its score rows once; without
    it (predict's lane rows) the texts are built and measured here. The sidecar is data.trajectories()."""
    if rows.empty:
        return np.empty(0)
    if measured is None:
        texts, owners = data.texts(rows, run.recipe, run.arm, sidecar)
        cap = limit(network, run.arm.score.max_tokens)
        measured = texts, owners, data.over_window(lengths(tokenizer, texts), owners, len(rows), cap)
    tokens, _, owners = encode_within(tokenizer, *measured)
    cfg = run.arm.score
    scores = score_ids(network, tokens, ids, tokenizer.pad_token_id, cfg.batch, cfg.batch_tokens)
    return data.pooled(scores, owners, len(rows))


def _resumed_step(checkpoint: str | None) -> int:
    return int(checkpoint.rsplit("-", 1)[1]) if checkpoint else 0


def _fit(
    run: Run, folder: Path, parts: dict[str, pd.DataFrame], where: torch.device, sidecar: pd.DataFrame
) -> tuple[Any, Any, tuple[int, int], dict[str, Any], Measured]:
    """Train the fold's adapter, resuming from its last checkpoint; returns the network, the tokenizer, the label ids,
    the fold's facts and the score rows' measured texts. Every text the fold reads is measured first (model.lengths,
    no ids kept): a row longer than the window is skipped in training, left out of the curve and, later, unscored;
    the counts are printed before any training so a limit that drops many rows shows at once, and the skipped
    training and dev rows go to over_window.parquet, so the experiment counts each once however many folds skip it."""
    train, dev = parts["train"], parts["dev"]
    seeds(run.seed)
    network, tokenizer = load(MODELS[run.model], where)
    cap = limit(network, run.arm.score.max_tokens)
    ids = label_ids(tokenizer, data.targets(run.recipe.label.positive))
    network = get_peft_model(network, lora_config(run.arm))
    texts = {name: data.texts(part, run.recipe, run.arm, sidecar) for name, part in parts.items()}
    over = {
        name: data.over_window(lengths(tokenizer, found), owners, len(parts[name]), cap)
        for name, (found, owners) in texts.items()
    }
    skipped = {name: int(mask.sum()) for name, mask in over.items()}
    if any(skipped.values()):
        print(
            f"{sum(skipped.values())} rows of fold {folder.name} are longer than {cap} tokens and are never cut: "
            f"{skipped['train']} skipped in training, {skipped['dev']} out of the curve, {skipped['score']} unscored"
        )
    pd.concat(
        [parts[name].loc[over[name], ["example_id"]].astype(str).assign(part=name) for name in ("train", "dev")]
    ).to_parquet(folder / "over_window.parquet", index=False)
    train_ids, found, train_owners = encode_within(tokenizer, *texts["train"], over["train"])
    train_labels = train["label"].to_numpy(dtype=int)
    if len(set(train_labels[train_owners])) < 2:
        raise ValueError(
            f"fold {folder.name} of {run.exp_id} has training rows of one label once the {skipped['train']} longer "
            f"than {cap} tokens are skipped"
        )
    dev_ids, dev_found, dev_owners = encode_within(tokenizer, *texts["dev"], over["dev"])
    dev_labels = dev["label"].to_numpy(dtype=int)
    has_dev = bool(dev_ids) and len(set(dev_labels[dev_owners])) == 2
    cfg, budget_ = run.arm.train, run.arm.score.batch_tokens
    train_batches = Batches(found, cfg.batch, budget_, run.data_seed)
    dev_batches = Batches(dev_found, run.arm.score.batch, budget_) if has_dev else None
    trainer = LabelTrainer(
        model=network,
        args=_arguments(run, folder, where, has_dev),
        train_dataset=_items(train_ids, train_labels[train_owners]),
        eval_dataset=_items(dev_ids, dev_labels[dev_owners]) if has_dev else None,
        data_collator=partial(collate, pad_id=tokenizer.pad_token_id),
        compute_metrics=_dev_metrics(dev_owners, dev_labels, dev_batches) if dev_batches else None,
        label_ids=ids,
        train_batches=train_batches,
        dev_batches=dev_batches,
    )
    checkpoint = _last_checkpoint(folder)
    clock = time.monotonic()
    trainer.train(resume_from_checkpoint=checkpoint)
    state = trainer.state
    evaluated = {entry.get("step") for entry in state.log_history if "eval_auroc" in entry}
    if has_dev and state.global_step not in evaluated:
        trainer.evaluate()
    train_s = time.monotonic() - clock
    _curve(state.log_history, train_batches, cfg.accumulation).to_parquet(folder / "curve.parquet", index=False)
    seen = train_batches.seen(state.global_step, cfg.accumulation)
    session = seen - train_batches.seen(_resumed_step(checkpoint), cfg.accumulation)
    mean_tokens = float(np.mean(found))
    facts = {
        "n_train": len(train) - skipped["train"],
        "deny_share": float(train_labels[~over["train"]].mean()),
        "texts": len(train_ids),
        "p90_tokens": float(np.quantile(found, 0.9)),
        "n_dev": len(dev) - skipped["dev"],
        "over_window": skipped,
        "steps": state.global_step,
        "epochs": state.num_train_epochs,
        "examples_seen": seen,
        "train_s": round(train_s, 1),
        "tokens_per_s": round(session * mean_tokens / train_s, 1) if train_s and session else None,
    }
    del trainer
    scoring, owners = texts["score"]
    return network, tokenizer, ids, facts, (scoring, owners, over["score"])


def train_fold(run: Run, frame: pd.DataFrame, k: int | str, device_name: str | None = None) -> Path:
    """Train, checkpoint and score one fold; its folder ends up with adapter/, scores.parquet, over_window.parquet,
    curve.parquet and fold.json."""
    folder = run.folder(k)
    parts = data.select(frame, k, run.arm, run.n_folds)
    train, scored = parts["train"], parts["score"]
    if train.empty or train["label"].nunique() < 2:
        raise ValueError(f"fold {k} of {run.exp_id} needs training rows of both labels, found {len(train)} rows")
    _check_plan(folder, _plan_record(run, k, train))
    sidecar = data.trajectories(run.examples_hash)
    started = time.monotonic()
    try:
        where = device(device_name)
        network, tokenizer, ids, facts, measured = _fit(run, folder, parts, where, sidecar)
        network.save_pretrained(str(folder / "adapter"))
        scores = score_rows(network, tokenizer, scored, run, ids, sidecar, measured)
        data.predictions(scored, scores).to_parquet(folder / "scores.parquet", index=False)
        del network
    finally:
        wall = _elapsed(folder, time.monotonic() - started)
        _release()
    facts = {"fold": str(k), **facts, "n_scored": len(scored), "device": where.type, "host": platform.node()}
    facts["wall_s"] = round(wall, 1)
    (folder / "fold.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    return folder


SHARED = ("examples_hash", "arm", "model", "seed", "data_seed", "max_steps")  # what every fold must agree on


def finished(run: Run) -> list[int | str]:
    """The finished folds; refuses when one was trained for another plan, so an experiment never mixes them."""
    done = [k for k in run.plan if (run.folder(k) / "scores.parquet").exists()]
    current = _plan_record(run, "", pd.DataFrame({"example_id": []}))
    stale: dict[str, list[str]] = {}
    for k in done:
        before = json.loads((run.folder(k) / "plan.json").read_text(encoding="utf-8"))
        if changed := [key for key in SHARED if before.get(key) != current[key]]:
            stale[str(k)] = changed
    if stale:
        changed = sorted({key for keys in stale.values() for key in keys})
        raise ValueError(
            f"folds {', '.join(stale)} of {run.exp_id} were trained for another plan ({', '.join(changed)} differ); "
            "train them again with --restart"
        )
    return done


def _mean_curve(curves: list[pd.DataFrame]) -> pd.DataFrame | None:
    """The folds' mean dev AUROC by examples seen, interpolated over the stretch every fold covers."""
    curves = [curve.sort_values("examples_seen") for curve in curves if len(curve)]
    if not curves:
        return None
    if len(curves) == 1:
        return curves[0][["examples_seen", "dev_auroc"]].reset_index(drop=True)
    low = max(float(curve["examples_seen"].iloc[0]) for curve in curves)
    high = min(float(curve["examples_seen"].iloc[-1]) for curve in curves)
    grid = sorted({float(x) for curve in curves for x in curve["examples_seen"] if low <= x <= high})
    values = [np.interp(grid, curve["examples_seen"], curve["dev_auroc"]) for curve in curves]
    return pd.DataFrame({"examples_seen": grid, "dev_auroc": np.mean(values, axis=0), "folds": len(curves)})


def config(run: Run, facts: list[dict[str, Any]], done: list[int | str]) -> dict[str, Any]:
    chosen = MODELS[run.model]
    skipped = pd.concat([pd.read_parquet(run.folder(k) / "over_window.parquet") for k in done])
    return {
        "recipe": run.recipe.name,
        "arm": run.arm.name,
        "kind": run.arm.kind,
        "model": run.model,
        "model_repo": chosen.repo,
        "model_revision": chosen.revision,
        "seed": run.seed,
        "data_seed": run.data_seed,
        "max_steps": run.max_steps,
        "task": run.arm.task,
        "pairs": run.arm.pairs,
        "n_train": int(round(np.mean([fact["n_train"] for fact in facts]))),
        "deny_share": float(np.mean([fact["deny_share"] for fact in facts])),
        "p90_tokens": float(np.mean([fact["p90_tokens"] for fact in facts])),
        # rows longer than the window, each once: a pack row four folds skip in training is one row (the per-fold
        # counts are under crossfit)
        "over_window": {
            name: int(skipped.loc[skipped["part"].eq(name), "example_id"].nunique()) for name in ("train", "dev")
        },
        "examples_hash": run.examples_hash,
        "split_hash": run.split_hash,
        "instance": run.instance,
        "serializer": asdict(run.recipe.serializer),
        "lora": asdict(run.arm.lora) | {"target": "all-linear"},
        "train": asdict(run.arm.train),
        "score": asdict(run.arm.score),
        "crossfit": {
            "folds": [str(k) for k in run.plan],
            "done": [str(k) for k in done],
            "n_train": [fact["n_train"] for fact in facts],
            "over_window": {name: [fact["over_window"][name] for fact in facts] for name in ("train", "dev")},
        },
    }


def assemble(run: Run) -> Path | None:
    """Write the experiment from the folds done so far (with any score-lane rows predict added); None before the
    first fold is done."""
    done = finished(run)
    if not done:
        return None
    parts = []
    for k in done:
        parts.append(pd.read_parquet(run.folder(k) / "scores.parquet"))
        lane = run.folder(k) / "lane.parquet"
        if lane.exists():
            parts.append(pd.read_parquet(lane))
    facts = [json.loads((run.folder(k) / "fold.json").read_text(encoding="utf-8")) for k in done]
    curves = [pd.read_parquet(run.folder(k) / "curve.parquet") for k in done]
    wall = float(sum(fact["wall_s"] for fact in facts))
    train_s = sum(fact["train_s"] for fact in facts)
    rates = [fact["tokens_per_s"] * fact["train_s"] for fact in facts if fact.get("tokens_per_s")]
    gpu_h = sum(fact["wall_s"] for fact in facts if fact["device"] in ("cuda", "mps")) / 3600
    complete = len(done) == len(run.plan)
    tags = [] if complete else [f"partial cross-fit: folds {', '.join(map(str, done))} of {len(run.plan)}"]
    if run.max_steps:
        tags.append(f"smoke test: max_steps {run.max_steps}")
    meta = {
        "recipe": run.recipe.name,
        "arm": run.arm.name,
        "model": run.model,
        "model_revision": revision_label(MODELS[run.model]),
        "seed": run.seed,
        "kind": "lora",
        "split_hash": run.split_hash,
        "examples_hash": run.examples_hash,
        "wall_s": round(wall, 1),
        "tokens_per_s": round(sum(rates) / train_s, 1) if rates and train_s else None,
        "gpu_h": round(gpu_h, 4),
        "usd": round(budget.cost(gpu_h, run.instance), 4) if run.instance else 0.0,
        "tags": tags,
        "notes": f"{len(done)} of {len(run.plan)} folds; devices {', '.join(sorted({f['device'] for f in facts}))}",
    }
    predictions = pd.concat(parts, ignore_index=True)
    return write_experiment(
        run.exp_id,
        meta,
        predictions,
        config(run, facts, done),
        _mean_curve(curves),
        data.over_window_counts(predictions),
    )


def prepare(
    recipe_name: str,
    arm_name: str,
    seed: int = 0,
    model: str | None = None,
    data_seed: int | None = None,
    n_train: int | None = None,
    instance: str | None = None,
    max_steps: int | None = None,
) -> tuple[Run, pd.DataFrame]:
    """The run and the rows for a recipe and a LoRA arm; the arm carries the model trained, so the plan matches the
    arm predict rebuilds from config.resolved.toml."""
    recipe = recipes.load(recipe_name)
    arm = arms.load(arm_name)
    if arm.kind != "lora":
        raise ValueError(f"arm {arm_name} is a {arm.kind} arm; `python -m rogue_model.lora prompted` scores it")
    short = model_name(model or arm.model)
    arm = replace(arm, model=short)
    if n_train is not None:
        arm = replace(arm, train=replace(arm.train, n_train=n_train))
    if instance is not None and instance not in budget.PRICES:
        raise ValueError(f"no price for {instance}; known: {', '.join(budget.PRICES)}")
    if max_steps is not None and max_steps < 1:
        raise ValueError(f"max_steps must be at least 1, got {max_steps}")
    frame, examples_hash, split_hash = data.rows(recipe, arm)
    plan = tuple(data.folds(frame, recipe.split.folds))
    data_seed = seed if data_seed is None else data_seed
    run = Run(recipe, arm, short, seed, data_seed, examples_hash, split_hash, plan, instance, max_steps)
    return run, frame


def train(
    recipe_name: str,
    arm_name: str,
    seed: int = 0,
    fold: int | None = None,
    model: str | None = None,
    data_seed: int | None = None,
    n_train: int | None = None,
    max_steps: int | None = None,
    device_name: str | None = None,
    instance: str | None = None,
    restart: bool = False,
) -> Path | None:
    """Train one fold (fold=k) or every fold not done yet (the cross-fit runner), then write the experiment."""
    run, frame = prepare(recipe_name, arm_name, seed, model, data_seed, n_train, instance, max_steps)
    if fold is not None and fold not in run.plan:
        raise ValueError(f"recipe {recipe_name} has folds {list(run.plan)}; there is no fold {fold}")
    todo = [fold] if fold is not None else list(run.plan)
    if restart:
        for k in todo:
            shutil.rmtree(run.folder(k), ignore_errors=True)
    finished(run)  # refuses folds finished for another plan before training anything
    for k in todo:
        if (run.folder(k) / "scores.parquet").exists():
            print(f"fold {k} of {run.exp_id} is done (--restart trains it again)")
            continue
        print(f"training fold {k} of {run.exp_id} ({len(run.plan)} folds)")
        train_fold(run, frame, k, device_name)
    return assemble(run)
