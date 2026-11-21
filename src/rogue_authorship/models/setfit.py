"""SetFit on windows: human windows are scarce, so a few-shot method may suit them better than
fine-tuning.

For each `N` in `SETFIT_N`, `N` train windows per class (all of a class if it has fewer), then SetFit (`SETFIT_*`
settings) on the hf_classifier's encoder (the hub `BASE_MODEL`, or the run's MLM-pretrained model).
"""

import re
import shutil
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

from rogue_authorship.models.base import Model


class SetFit(Model):
    kind = "setfit"

    @classmethod
    def names(cls, config: dict) -> list[tuple[str, str]]:
        from rogue_authorship.models.hf_classifier import tag

        return [("windows", f"setfit{n}_{tag(config)}") for n in config["SETFIT_N"]]

    @property
    def n(self) -> int:
        match = re.match(r"setfit(\d+)_", self.name)
        assert match, self.name
        return int(match[1])

    def path(self, run_dir: Path) -> Path:
        return Path(run_dir) / f"{self.unit}__{self.name}"

    def resume_state(self, run_dir: Path) -> list[Path]:
        from rogue_authorship.models.hf_classifier import encoder_state

        return encoder_state(self.config, run_dir)

    def fit(self, train: pd.DataFrame, dev: pd.DataFrame, run_dir: Path) -> None:
        import setfit.logging
        from datasets import Dataset
        from setfit import SetFitModel
        from setfit import Trainer as SetFitTrainer
        from setfit import TrainingArguments as SetFitArguments
        from transformers import set_seed

        from rogue_authorship.models.hf_classifier import encoder

        setfit.logging.set_verbosity_error()
        config, run_dir = self.config, Path(run_dir)
        _, model_dir = encoder(config, run_dir)
        set_seed(config["SEED"])
        print(f"human train windows: {(train['label'] == 0).sum():,}")
        sample = pd.concat(
            [g.sample(n=min(self.n, len(g)), random_state=config["SEED"]) for _, g in train.groupby("label")]
        )
        model = SetFitModel.from_pretrained(model_dir)
        assert model.model_body is not None
        model.model_body.max_seq_length = config["MAX_LEN"]  # a hub BASE_MODEL would otherwise use its own limit
        args = SetFitArguments(
            output_dir=str(run_dir / "tmp"),
            batch_size=config["SETFIT_BATCH_SIZE"],
            body_learning_rate=config["SETFIT_BODY_LR"],
            num_iterations=config["SETFIT_ITERATIONS"],
            num_epochs=1,
            max_steps=config["MAX_STEPS"],
            max_length=config["MAX_LEN"],
            seed=config["SEED"],
            save_strategy="no",
            logging_strategy="no",
            report_to="none",
            show_progress_bar=False,
        )
        start = time.perf_counter()
        SetFitTrainer(model=model, args=args, train_dataset=Dataset.from_pandas(sample[["text", "label"]])).train()
        print(f"setfit n={self.n}: trained on {len(sample):,} windows in {time.perf_counter() - start:.0f}s")
        model.save_pretrained(str(self.path(run_dir)))
        shutil.rmtree(run_dir / "tmp", ignore_errors=True)

    def load(self, run_dir: Path) -> "SetFit":
        from setfit import SetFitModel

        self.model = SetFitModel.from_pretrained(str(self.path(run_dir)))
        return self

    def proba(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self.model.predict_proba(list(texts), batch_size=128, as_numpy=True))[:, 1]

    def score(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        return logit(np.clip(self.proba(texts).astype(np.float64), 1e-7, 1 - 1e-7))
