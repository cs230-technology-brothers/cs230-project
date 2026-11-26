"""The parts of the fine-tuning recipe that every trained kind shares: which train rows to fit on, and the class weights
of the loss. Kept free of transformers, so a small kind's serving path does not import it."""

import numpy as np
import pandas as pd
import torch


def finetune_sample(train: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Every human train row and at most AI_PER_HUMAN AI rows per human row (sampled with SEED)."""
    human, ai = train[train["label"] == 0], train[train["label"] == 1]
    n = min(len(ai), config["AI_PER_HUMAN"] * len(human))
    return pd.concat([human, ai.sample(n=n, random_state=config["SEED"])])


def class_weights(labels) -> torch.Tensor:
    """Cross-entropy weights inversely proportional to class frequency, n / (2 n_class): each class weighs half."""
    return torch.tensor(len(labels) / (2 * np.bincount(labels)), dtype=torch.float32)
