"""`char_cnn`: a small byte-level network (models/nets.py) trained from scratch per unit, small enough for a CPU.

The `[char_cnn]` table holds the architecture (nets.SPEC_KEYS: `embed_dim`, `max_bytes`, `layers`, `pool`, `hidden`,
`dropout`) and the training settings (TRAINING). Training follows hf_classifier's recipe: finetune_sample (every human
train row, at most `ai_per_human` AI rows each), a cross-entropy weighted by class_weights, and the epoch with the best
dev AUROC is kept; with AdamW, a linear warmup and decay, and early stopping after `patience` epochs without a better
dev AUROC (0: never). `max_steps` > 0 caps the steps, as for the transformers.

The model is saved as `<unit>__<name>/` with `model.safetensors` and `config.json` (the architecture), so load() needs
neither pickles nor transformers, and the architecture travels with the weights.
"""

import json
import math
import re
import shutil
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cross_entropy

from rogue_authorship import UNITS
from rogue_authorship.models import nets
from rogue_authorship.models.base import Model
from rogue_authorship.models.training import class_weights, finetune_sample

# training settings of [char_cnn] -> their type (an int is accepted for a float)
TRAINING = {
    "name": str,
    "epochs": int,
    "batch_size": int,
    "lr": float,
    "warmup": float,
    "patience": int,
    "device": str,
}
DEVICES = ("auto", "cpu", "mps", "cuda")
FILES = ("model.safetensors", "config.json")


def spec_of(config: dict) -> dict:
    """The architecture of a flat config (the CHAR_CNN_* keys)."""
    return {key: config[f"CHAR_CNN_{key.upper()}"] for key in nets.SPEC_KEYS}


def train_device(name: str) -> torch.device:
    """`auto`: CUDA, else Apple's MPS, else the CPU."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


@torch.inference_mode()
def logits_of(
    net: nets.ByteClassifier, texts: Sequence[str], device: torch.device, batch_size: int = 256
) -> torch.Tensor:
    """float32 logits (human, AI) on the CPU, scored in batches of similar length (padding does not change a score)."""
    net.eval()
    order = np.argsort([len(text) for text in texts], kind="stable")
    out = torch.zeros((len(texts), 2))
    for i in range(0, len(order), batch_size):
        picked = order[i : i + batch_size]
        ids, mask = nets.encode([texts[j] for j in picked], net.spec["max_bytes"])
        out[torch.from_numpy(picked)] = net(ids.to(device), mask.to(device)).float().cpu()
    return out


class CharCNN(Model):
    kind = "char_cnn"
    pickle_free = True  # safetensors weights, JSON architecture

    @classmethod
    def check_config(cls, config: dict) -> None:
        from rogue_authorship.config import ConfigError

        table = config.get(cls.kind)
        if not isinstance(table, dict):
            raise ConfigError(f"[models] kinds has {cls.kind}, but the config has no [{cls.kind}] table")
        expected = [*TRAINING, *nets.SPEC_KEYS]
        if missing := [k for k in expected if k not in table]:
            raise ConfigError(f"[{cls.kind}] lacks {', '.join(missing)}")
        if extra := sorted(set(table) - set(expected)):
            raise ConfigError(f"unknown keys {', '.join(f'{cls.kind}.{k}' for k in extra)}")
        for key, kind in TRAINING.items():
            value = table[key]
            fits = isinstance(value, kind) if kind is not float else isinstance(value, int | float)
            if not fits or isinstance(value, bool):
                raise ConfigError(f"{cls.kind}.{key} must be {kind.__name__}, got {value!r}")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", table["name"]):
            raise ConfigError(f"{cls.kind}.name must be letters, digits, _ . or -, not {table['name']!r}")
        for key in ("epochs", "batch_size", "lr"):
            if not (math.isfinite(table[key]) and table[key] > 0):
                raise ConfigError(f"{cls.kind}.{key} must be above 0 and finite, not {table[key]}")
        if not 0 <= table["warmup"] < 1 or table["patience"] < 0:
            raise ConfigError(f"{cls.kind}.warmup must be in [0, 1) and {cls.kind}.patience at least 0")
        if table["device"] not in DEVICES:
            raise ConfigError(f"{cls.kind}.device must be one of {', '.join(DEVICES)}, not {table['device']!r}")
        try:
            nets.check_spec({key: table[key] for key in nets.SPEC_KEYS})
        except (TypeError, ValueError) as error:
            raise ConfigError(f"[{cls.kind}] {error}") from None

    @classmethod
    def names(cls, config: dict) -> list[tuple[str, str]]:
        return [(unit, config["CHAR_CNN_NAME"]) for unit in UNITS]

    def path(self, run_dir: Path) -> Path:
        return Path(run_dir) / f"{self.unit}__{self.name}"

    def files(self) -> list[str]:
        return [f"{self.unit}__{self.name}/{name}" for name in FILES]

    def fit(self, train: pd.DataFrame, dev: pd.DataFrame, run_dir: Path) -> None:
        from safetensors.torch import save_file
        from sklearn.metrics import roc_auc_score

        config, run_dir = self.config, Path(run_dir)
        torch.manual_seed(config["SEED"])
        rng = np.random.default_rng(config["SEED"])
        sample = finetune_sample(train, config)
        texts, labels = sample["text"].tolist(), sample["label"].to_numpy(dtype=np.int64)
        device = train_device(config["CHAR_CNN_DEVICE"])
        spec = spec_of(config)
        net = nets.ByteClassifier(spec).to(device)
        n_params = sum(p.numel() for p in net.parameters())
        counts = np.bincount(labels)
        print(
            f"{self.unit}: {self.name}, {n_params:,} parameters, on {device}, fitting {counts} (human, AI)", flush=True
        )

        batch_size, epochs = config["CHAR_CNN_BATCH_SIZE"], config["CHAR_CNN_EPOCHS"]
        total = epochs * math.ceil(len(texts) / batch_size)
        if config["MAX_STEPS"] > 0:
            total = min(total, config["MAX_STEPS"])
        warm = int(config["CHAR_CNN_WARMUP"] * total)
        optimizer = torch.optim.AdamW(net.parameters(), lr=config["CHAR_CNN_LR"], weight_decay=config["WEIGHT_DECAY"])
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm))
        )
        weight = class_weights(labels).to(device)
        dev_texts, dev_labels = dev["text"].tolist(), dev["label"].to_numpy()

        best, best_auroc, log, step, stale = None, -math.inf, [], 0, 0
        start = time.perf_counter()
        for epoch in range(1, epochs + 1):
            net.train()
            loss_sum, batches = torch.zeros((), device=device), 0
            order = rng.permutation(len(texts))
            for i in range(0, len(order), batch_size):
                picked = order[i : i + batch_size]
                ids, mask = nets.encode([texts[j] for j in picked], spec["max_bytes"])
                target = torch.from_numpy(labels[picked]).to(device)
                loss = cross_entropy(net(ids.to(device), mask.to(device)), target, weight=weight)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                schedule.step()
                loss_sum += loss.detach()
                batches, step = batches + 1, step + 1
                if step >= total:
                    break
            scores = logits_of(net, dev_texts, device)
            auroc = float(roc_auc_score(dev_labels, (scores[:, 1] - scores[:, 0]).numpy()))
            row = {"epoch": epoch, "step": step, "train_loss": loss_sum.item() / max(1, batches), "dev_auroc": auroc}
            log.append(row | {"seconds": round(time.perf_counter() - start, 1)})
            print(
                f"{self.unit}: epoch {epoch} step {step:,} loss {row['train_loss']:.4f} dev AUROC {auroc:.4f}",
                flush=True,
            )
            if auroc > best_auroc:
                best_auroc, stale = auroc, 0
                best = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
            else:
                stale += 1
            if step >= total or (config["CHAR_CNN_PATIENCE"] and stale >= config["CHAR_CNN_PATIENCE"]):
                break
        assert best is not None
        # written beside the final dir and renamed, so trained() holds only for a complete model
        final = self.path(run_dir)
        partial = final.with_name(final.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir()
        save_file(best, partial / "model.safetensors")
        (partial / "config.json").write_text(json.dumps({"kind": self.kind, **spec}, indent=2) + "\n")
        partial.rename(final)
        pd.DataFrame(log).to_csv(run_dir / f"{self.unit}__{self.name}_log.csv", index=False)
        minutes = (time.perf_counter() - start) / 60
        print(f"{self.unit}: best dev AUROC {best_auroc:.4f}; {step:,} steps in {minutes:.1f} min")

    def load(self, run_dir: Path) -> "CharCNN":
        """The architecture from the model's config.json, the weights from safetensors; on CUDA, else Apple's MPS, else
        the CPU (`device` overrides; the server and the tests pass cpu)."""
        from safetensors.torch import load_file

        path = self.path(run_dir)
        saved = json.loads((path / "config.json").read_text())
        self.torch_device = torch.device(self.device) if self.device else train_device("auto")
        self.bf16 = False
        self.net = nets.ByteClassifier({key: saved[key] for key in nets.SPEC_KEYS})
        self.net.load_state_dict(load_file(path / "model.safetensors"))
        self.net.to(self.torch_device).eval()
        return self

    def score(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        logits = logits_of(self.net, list(texts), self.torch_device, batch_size)
        return (logits[:, 1] - logits[:, 0]).numpy().astype(np.float64)
