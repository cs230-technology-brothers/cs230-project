"""Score shell commands with the fine-tuned models of a run (imports torch)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit

from rogue_authorship import UNITS, models, read_thresholds, release
from rogue_authorship.text import clean, split_commands, windows_of

COLUMNS = ["unit", "pasted", "seen", "P(AI)", "alert", "balanced", "tfidf"]
MAX_PASTE_CHARS = 1_000_000  # predict() refuses longer text: splitting and scoring stay within seconds


class Predictor:
    """The serving models of a run dir (commands and windows), its config, thresholds and TF-IDF baselines.

    The serving kind is the config's `MODELS_SERVE` (`[models] serve`), or `models.SERVING_KIND` for runs that predate
    it (every release so far). `names` maps each unit to its model's name in results.csv (by default the kind's names in
    this run, MODEL for the releases) and `model` is the commands one. Both units' models load through the registry
    (`models.get(kind)(...).load(run_dir)`), so serving scores with the same code as training-time evaluation.
    Fine-tuned weights load from safetensors only (no pickle). serving=True (the server) refuses a kind whose files
    are pickles (Model.pickle_free false: tfidf, setfit) and tfidf=True. The TF-IDF baselines are pickles (joblib)
    and are loaded only with tfidf=True; the TF-IDF column is left out without them or if the run has no
    `tfidf_<unit>.joblib` files. A run named like a pinned release whose config.json has no `SCRUBBER_VERSION` takes
    the release's `scrubber_version` from `release.RELEASES` (the previous release's tables were scrubbed, but its
    config predates the key), so clean() scrubs as in training. Transformers score under bf16 autocast on a GPU with native
    bf16 support, as in training; fp32 on CPU and other GPUs.
    """

    def __init__(
        self,
        run_dir: Path | str,
        device: str | None = None,
        *,
        tfidf: bool = False,
        model: str | None = None,
        serving: bool = False,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.config = json.loads((self.run_dir / "config.json").read_text())
        pinned = release.RELEASES.get(release.tag_of(self.run_dir))
        if not self.config.get("SCRUBBER_VERSION") and pinned:
            # authorship-20261024-131347 predates the key, but its tables were scrubbed: scrub as it was trained
            self.config["SCRUBBER_VERSION"] = pinned["scrubber_version"]
        if version := self.config.get("SCRUBBER_VERSION"):
            from rogue_data.scrub import SCRUBBER_VERSION

            if version != SCRUBBER_VERSION:
                raise ValueError(f"run was trained with scrubber {version}, but {SCRUBBER_VERSION} is installed")
        self.kind = self.config.get("MODELS_SERVE", models.SERVING_KIND)
        if self.kind is None:
            raise ValueError(f"{self.run_dir} serves no model (its config has [models] serve = none)")
        cls = models.get(self.kind)
        if serving and (tfidf or not cls.pickle_free):
            raise ValueError(
                f"{self.run_dir} serves kind {self.kind!r}, whose files are pickles: a server loads only pickle-free "
                "kinds (" + ", ".join(k for k in models.KINDS if models.get(k).pickle_free) + ") and never TF-IDF"
            )
        self.names = {unit: model or name for unit, name in cls.names(self.config)}  # unit -> name in results.csv
        self.model = self.names["commands"]
        self.thresholds = read_thresholds(self.run_dir)
        self.models = {unit: cls(self.config, unit, self.names[unit], device).load(self.run_dir) for unit in UNITS}
        first = self.models["commands"]
        self.device = getattr(first, "torch_device", torch.device("cpu"))
        self.bf16 = getattr(first, "bf16", False)
        paths = {unit: self.run_dir / f"tfidf_{unit}.joblib" for unit in UNITS}
        self.tfidf = {}
        if tfidf and all(path.exists() for path in paths.values()):
            import joblib  # unpickles: never on the serving path

            self.tfidf = {unit: joblib.load(path) for unit, path in paths.items()}

    def logodds(self, unit: str, texts: list[str], batch_size: int = 256) -> np.ndarray:
        """log P(AI) / P(human) of cleaned texts from the `unit` model; expit() of it is P(AI)."""
        return np.asarray(self.models[unit].score(texts, batch_size=batch_size), dtype=np.float64)

    def _scored(self, unit: str, kind: str, pasted: list[str], seen: list[str | None]) -> pd.DataFrame:
        # one row per text; seen None = dropped by a mask
        rows = pd.DataFrame({"unit": kind, "pasted": pasted, "seen": seen})
        kept = rows["seen"].notna()
        texts = rows.loc[kept, "seen"].tolist()
        rows["logodds"] = pd.Series(self.logodds(unit, texts), index=rows.index[kept])
        if self.tfidf:
            scores = self.tfidf[unit].predict_proba(texts)[:, 1] if texts else []
            rows["tfidf"] = pd.Series(scores, index=rows.index[kept])
        return rows

    def predict(self, text: str, mode: str = "auto") -> pd.DataFrame:
        """Score pasted text: one row per command, per window and for the session.

        mode "auto" splits the text with split_commands(); "one" scores it as a single command. Command rows have
        the text as pasted and as the model saw it after clean(), P(AI), "AI"/"human" at the alert and balanced
        thresholds, and TF-IDF's P(AI). With 2 or more kept commands, the window model scores each `WINDOW`-command
        window, and a session row holds the mean log-odds of the command scores, judged by the command thresholds.
        Empty input gives an empty table; text longer than `MAX_PASTE_CHARS` raises ValueError.
        """
        if mode not in ("auto", "one"):
            raise ValueError(f"mode must be 'auto' or 'one', not {mode!r}")
        if len(text) > MAX_PASTE_CHARS:
            raise ValueError(f"{len(text):,} characters is over the {MAX_PASTE_CHARS:,} a paste may have")
        columns = [column for column in COLUMNS if column != "tfidf" or self.tfidf]
        text = text.replace("\r\n", "\n")
        pasted = split_commands(text) if mode == "auto" else [text.strip()] if text.strip() else []
        if not pasted:
            return pd.DataFrame(columns=columns)
        commands = self._scored("commands", "command", pasted, [clean(p, self.config) for p in pasted])
        parts = [commands]
        kept = commands.dropna(subset="seen")
        if len(kept) >= 2:
            window = self.config["WINDOW"]
            texts = windows_of(kept["seen"].tolist(), self.config)
            spans = [f"commands {i + 1}-{min(i + window, len(kept))} (kept)" for i in range(0, len(kept), window)]
            parts.append(self._scored("windows", "window", spans[: len(texts)], list(texts)))
            session: dict[str, object] = {"unit": "session", "pasted": f"{len(kept)} commands", "seen": "mean log-odds"}
            session["logodds"] = kept["logodds"].mean()
            if self.tfidf:
                session["tfidf"] = expit(logit(np.clip(kept["tfidf"], 1e-7, 1 - 1e-7)).mean())
            parts.append(pd.DataFrame([session]))
        out = pd.concat(parts, ignore_index=True)
        out["P(AI)"] = expit(out["logodds"])
        unit = out["unit"].map({"command": "commands", "session": "commands", "window": "windows"})
        for at in ["alert", "balanced"]:
            t = unit.map(lambda u, at=at: self.thresholds[u, self.names[u]][at])
            out[at] = np.where(out["P(AI)"].isna(), "", np.where(out["P(AI)"] >= t, "AI", "human"))
        out["seen"] = out["seen"].fillna("dropped (agent marker)")
        return out[columns]
