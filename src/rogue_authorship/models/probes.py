"""Surface-feature probes (formerly notebook 02 §7): score each row by one feature, with no fitting, to show how far the
known confounds (length, the `<SANDBOX>` mask, heredocs, comments, line count) go on their own."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from rogue_authorship import UNITS
from rogue_authorship.models.base import Model

PROBES = {
    "length": lambda text: text.str.len(),
    "sandbox": lambda text: text.str.contains("<SANDBOX>", regex=False),
    "heredoc": lambda text: text.str.contains("<<", regex=False),
    "comment": lambda text: text.str.contains(r"(?m)^#"),
    "lines": lambda text: text.str.count("\n") + 1,
}


class Probe(Model):
    kind = "probes"
    probabilistic = False

    @classmethod
    def names(cls, config: dict) -> list[tuple[str, str]]:
        return [(unit, name) for unit in UNITS for name in PROBES]

    def score(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        return PROBES[self.name](pd.Series(texts)).astype(float).to_numpy()
