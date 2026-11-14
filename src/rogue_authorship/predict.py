"""Score shell commands with the fine-tuned models of a run (imports torch)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from rogue_authorship import MODEL, UNITS, read_thresholds
from rogue_authorship.text import clean, split_commands, windows_of

COLUMNS = ["unit", "pasted", "seen", "P(AI)", "alert", "balanced", "tfidf"]


class Predictor:
    """Both fine-tuned models of a run dir (commands and windows), its config, thresholds and TF-IDF baselines.

    The fine-tuned weights load from safetensors only (no pickle). The TF-IDF baselines are pickles (joblib) and are
    loaded only with tfidf=True; the TF-IDF column is left out without them or if the run has no
    `tfidf_<unit>.joblib` files. Serving never sets tfidf. Scoring runs under bf16 autocast as 02 did on a GPU with
    native bf16 support; fp32 on CPU and other GPUs.
    """

    def __init__(
        self, run_dir: Path | str, device: str | None = None, *, tfidf: bool = False, model: str = MODEL
    ) -> None:
        self.run_dir = Path(run_dir)
        self.model = model
        self.config = json.loads((self.run_dir / "config.json").read_text())
        if version := self.config.get("SCRUBBER_VERSION"):
            from rogue_data.scrub_load import load

            if (installed := load(allow_stub=False).version) != version:
                raise ValueError(f"run was trained with scrubber {version}, but {installed} is installed")
        self.thresholds = read_thresholds(self.run_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        self.tokenizers, self.models = {}, {}
        for unit in UNITS:
            path = self.run_dir / f"{unit}__{model}"
            self.tokenizers[unit] = AutoTokenizer.from_pretrained(path)
            self.models[unit] = (
                AutoModelForSequenceClassification.from_pretrained(path, use_safetensors=True).to(self.device).eval()
            )
        paths = {unit: self.run_dir / f"tfidf_{unit}.joblib" for unit in UNITS}
        self.tfidf = {}
        if tfidf and all(path.exists() for path in paths.values()):
            import joblib  # unpickles: never on the serving path

            self.tfidf = {unit: joblib.load(path) for unit, path in paths.items()}

    @torch.inference_mode()
    def logodds(self, unit: str, texts: list[str], batch_size: int = 256) -> np.ndarray:
        """log P(AI) / P(human) of cleaned texts from the `unit` model; expit() of it is P(AI)."""
        out = [np.zeros(0)]
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizers[unit](
                list(texts[i : i + batch_size]),
                truncation=True,
                max_length=self.config["MAX_LEN"],
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
                logits = self.models[unit](**batch).logits.float()
            out.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
        return np.concatenate(out)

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
        Empty input gives an empty table.
        """
        if mode not in ("auto", "one"):
            raise ValueError(f"mode must be 'auto' or 'one', not {mode!r}")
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
            t = unit.map(lambda u, at=at: self.thresholds[u, self.model][at])
            out[at] = np.where(out["P(AI)"].isna(), "", np.where(out["P(AI)"] >= t, "AI", "human"))
        out["seen"] = out["seen"].fillna("dropped (agent marker)")
        return out[columns]
