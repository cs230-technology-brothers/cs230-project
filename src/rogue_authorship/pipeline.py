"""The authorship training pipeline: a config -> one run dir under runs/authorship/<timestamp>/.

Stages, in order (STAGES):

- views: raw tables -> cleaned, split, deduplicated `commands.parquet` and `windows.parquet`, plus
  `sequences.parquet` (held-out commands in order, for the audit) and `pretrain_corpus.parquet` (rogue_authorship.views)
- baselines: fit the CPU model kinds (probes, tfidf)
- models: fit the GPU model kinds (hf_classifier, setfit)
- evaluate: score every model's dev, test and eval-only rows -> predictions/, results.csv, results_long.csv
- audit: the shortcut audit -> audit/, plots/ (rogue_authorship.audit)

A plain run does every stage and skips work whose output exists, so rerunning a run dir (`--run`) resumes it. Naming
stages (`--stages evaluate,audit`) redoes just those: views are rebuilt (and must equal the saved ones), CPU models are
refit, every model is re-scored and every audit table rewritten. Trained transformers are never refit: delete their
`<unit>__<name>/` dir to retrain one.

Every run dir has config.resolved.toml (the config), config.json (its flat keys, for releases and Predictor),
meta.json (git, hashes, seed, host and every session's stages and times) and the outputs above.
"""

import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from rogue_authorship import UNITS, audit, models, views
from rogue_authorship import config as configs
from rogue_authorship import metrics as m

STAGES = ["views", "baselines", "models", "evaluate", "audit"]
BASELINE_KINDS = {"probes", "tfidf"}  # kinds fit in the baselines stage (CPU); every other kind is a `models` kind
ROOT = configs.ROOT
RUNS = ROOT / "runs" / "authorship"
DATA = ROOT / "data"
VIEW_FILES = [*(f"{unit}.parquet" for unit in UNITS), views.SEQUENCES, "pretrain_corpus.parquet"]
LONG_METRICS = ["auroc", "ap", "macro_f1", "f1_human", "f1_ai", "tpr@f1", "tpr@fpr", "fpr@fpr"]
LONG_METRICS += ["flagged@f1", "flagged@fpr"]


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def seed_everything(seed: int) -> None:
    """Python, NumPy and (if installed) PyTorch, as transformers.set_seed does."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git(*args: str) -> str | None:
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def sha256_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def views_sha256(run_dir: Path) -> str | None:
    """One hash of the views' (id, text, label, split) rows: equal hashes mean the same examples and split."""
    digest = hashlib.sha256()
    for unit in UNITS:
        path = Path(run_dir) / f"{unit}.parquet"
        if not path.exists():
            return None
        frame = pd.read_parquet(path, columns=["id", "text", "label", "split"]).sort_values("id")
        digest.update(unit.encode())
        digest.update(pd.util.hash_pandas_object(frame.astype(str), index=False).to_numpy().tobytes())
    return digest.hexdigest()


def data_hash(flat: dict) -> str | None:
    return sha256_json(flat["data_sha256"]) if "data_sha256" in flat else None


def meta_of(run_dir: Path, flat: dict, session: dict, kind: str = "authorship", split_hash: str | None = None) -> dict:
    """meta.json (rogue_eval's META conventions): what ran, at which git sha and data, where, and every session.

    split_hash defaults to views_sha256(run_dir), the authorship views' hash."""
    path = Path(run_dir) / "meta.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    lock = ROOT / "uv.lock"
    status = git("status", "--porcelain", "--", "src", "configs")
    meta = {
        "exp_id": Path(run_dir).name,
        "recipe": flat.get("NAME"),
        "kind": kind,
        "seed": flat["SEED"],
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "uv_lock_sha": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None,
        "code_sha256": flat.get("code_sha256"),
        "examples_hash": data_hash(flat),  # the raw tables read
        "split_hash": split_hash or views_sha256(run_dir),  # the views built from them
        "host": platform.node() or None,
        "created": old.get("created", session["started"]),
        "updated": now(),
        "sessions": [*old.get("sessions", []), session],
    }
    return meta


def write_meta(run_dir: Path, flat: dict, session: dict, **kwargs) -> dict:
    meta = meta_of(run_dir, flat, session, **kwargs)
    (Path(run_dir) / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def results_long(run_dir: Path, flat: dict, meta: dict) -> pd.DataFrame:
    """results.csv melted to one row per (unit, model, subset, metric), with rogue_eval's RESULT_COLUMNS."""
    results = pd.read_csv(Path(run_dir) / "results.csv")
    metrics_ = [c for c in LONG_METRICS if c in results]
    long = results.melt(
        id_vars=["unit", "model", "subset", "seed", "n_human", "n_ai"], value_vars=metrics_, var_name="metric"
    )
    long = long.dropna(subset=["value"])
    out = pd.DataFrame(
        {
            "exp_id": meta["exp_id"],
            "recipe": meta["recipe"],
            "arm": long["unit"],
            "model": long["model"],
            "seed": long["seed"],
            "kind": "authorship",
            "test_set": long["subset"],
            "metric": long["metric"],
            "value": long["value"],
            "lo": np.nan,
            "hi": np.nan,
            "n_pos": long["n_ai"],
            "n_neg": long["n_human"],
            "git_sha": meta["git_sha"],
            "split_hash": meta["split_hash"],
            "examples_hash": meta["examples_hash"],
            "created": meta["updated"],
        }
    )
    out.to_csv(Path(run_dir) / "results_long.csv", index=False)
    return out


class Pipeline:
    def __init__(self, config: dict, run_dir: Path, data_dir: Path = DATA) -> None:
        self.config, self.run_dir, self.data_dir = config, Path(run_dir), Path(data_dir)
        self.kinds = config["models"]["kinds"]
        self.flat = configs.flat(config)

    # ----- setup
    def computed(self) -> dict:
        """The config.json keys this checkout determines before reading data: git, code hash, scrubber, masks and
        the served models' names and files."""
        out = {"git": git("describe", "--always", "--dirty"), "code_sha256": views.code_sha256()}
        if self.config["data"].get("scrub", True):
            from rogue_data.scrub_load import load as load_scrubber

            out["SCRUBBER_VERSION"] = load_scrubber(allow_stub=False).version
        else:
            out["SCRUBBER_VERSION"] = None
        out["masks"] = views.MASKS if self.config["data"]["mask"] else []
        flat = configs.flat(self.config)
        if flat["MODELS_SERVE"] is not None:  # what Predictor loads and a release must ship (release.required)
            served = models.instances(flat, [flat["MODELS_SERVE"]])
            out["SERVE_NAMES"] = {model.unit: model.name for model in served}
            out["SERVE_FILES"] = [name for model in served for name in model.files()]
        return out

    def setup(self) -> None:
        configs.check_resume(self.run_dir, self.config)
        computed = self.computed()
        configs.check_computed(self.run_dir, computed)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        configs.write_resolved(self.run_dir, self.config)
        self.flat = configs.write_flat(self.run_dir, self.config, computed)

    # ----- stages
    def views(self, force: bool) -> None:
        if not force and all((self.run_dir / f).exists() for f in VIEW_FILES) and "data_sha256" in self.flat:
            print("views: saved, skipped")
            return
        flat, data = self.flat, self.data_dir
        print("restricted sources:", views.check_restrictions(flat))
        rows = views.load_rows(flat, data)
        sources = {"sources": sorted(rows["source"].unique())}
        sources["data_sha256"] = views.data_sha256(flat | sources, data)  # the tables of the sources used
        configs.check_computed(self.run_dir, sources)
        self.flat = configs.write_flat(self.run_dir, self.config, {**self.flat, **sources})
        rows = views.split_rows(views.clean_rows(rows, flat), flat)
        print(f"{len(rows):,} commands after scrubbing, masking and normalizing")
        commands, windows = views.make_units(rows, flat)
        units = {"commands": commands, "windows": windows}
        views.save(self.run_dir, units)
        views.save_sequences(self.run_dir, rows)
        corpus = views.save_pretrain_corpus(self.run_dir, units)
        for unit, frame in units.items():
            counts = pd.crosstab(frame["split"], frame["label"]).rename(columns={0: "human", 1: "ai"})
            print(f"{unit}: {len(frame):,} rows\n{counts.to_string()}")
        print(f"{len(corpus):,} pretraining texts")

    def units(self) -> dict[str, pd.DataFrame]:
        return {unit: pd.read_parquet(self.run_dir / f"{unit}.parquet") for unit in UNITS}

    def instances(self, stage: str) -> list[models.Model]:
        """The stage's models, unit by unit within each stage as notebook 02 ordered them."""
        wanted = [k for k in self.kinds if (k in BASELINE_KINDS) == (stage == "baselines")]
        found = models.instances(self.flat, wanted)
        return sorted(found, key=lambda model: UNITS.index(model.unit))

    def fit(self, stage: str, force: bool) -> None:
        units = self.units()
        for model in self.instances(stage):
            if model.trained(self.run_dir) and not (force and stage == "baselines"):
                print(f"{stage}: {model.unit}__{model.name} trained, skipped")
                continue
            frame = units[model.unit]
            train, dev = frame[frame["split"] == "train"], frame[frame["split"] == "dev"]
            start = time.perf_counter()
            model.fit(train, dev, self.run_dir)
            print(f"{stage}: {model.unit}__{model.name} fit in {time.perf_counter() - start:.0f}s", flush=True)

    def evaluate(self, force: bool) -> None:
        units = self.units()
        results_path = self.run_dir / "results.csv"
        done = set()
        if results_path.exists():
            saved = pd.read_csv(results_path)
            done = set(zip(saved["unit"], saved["model"], strict=True))
        for model in [*self.instances("baselines"), *self.instances("models")]:
            prediction = self.run_dir / "predictions" / f"{model.unit}__{model.name}.parquet"
            if not force and (model.unit, model.name) in done and prediction.exists():
                continue
            if not model.trained(self.run_dir):
                raise FileNotFoundError(f"{model.unit}__{model.name} is not trained: run its fit stage first")
            frame = units[model.unit]
            held = frame[frame["split"] != "train"]
            scores = model.load(self.run_dir).held_scores(held["text"].tolist())
            m.evaluate(self.run_dir, model.unit, model.name, held.assign(score=scores), self.flat)
            print(f"evaluate: {model.unit}__{model.name}", flush=True)
        if results_path.exists():
            with pd.option_context("display.width", 250, "display.max_columns", 40):
                print(m.report(self.run_dir).to_string())

    def audit(self, force: bool) -> None:
        audit.run(self.run_dir, self.flat, self.data_dir, force=force)

    # ----- driver
    def run(self, stages: list[str] | None = None) -> Path:
        unknown = sorted(set(stages or []) - set(STAGES))
        if unknown:
            raise ValueError(f"unknown stages {', '.join(unknown)}; known: {', '.join(STAGES)}")
        self.setup()
        session = {"started": now(), "argv": sys.argv[1:], "stages": stages or STAGES}
        print(f"run dir: {self.run_dir} | git {self.flat.get('git')} | seed {self.config['seed']}", flush=True)
        try:
            for stage in [s for s in STAGES if stages is None or s in stages]:
                print(f"===== {stage}", flush=True)
                seed_everything(self.config["seed"])
                force = stages is not None
                if stage == "views":
                    self.views(force)
                elif stage in ("baselines", "models"):
                    self.fit(stage, force)
                elif stage == "evaluate":
                    self.evaluate(force)
                    results_long(self.run_dir, self.flat, meta_of(self.run_dir, self.flat, session))
                elif stage == "audit":
                    self.audit(force)
            session["status"] = "done"
        except BaseException as error:
            session["status"] = f"failed: {type(error).__name__}"
            raise
        finally:
            session["finished"] = now()
            write_meta(self.run_dir, self.flat, session)
        print(f"run dir: {self.run_dir}")
        return self.run_dir


def run_dir_of(run: str | None, runs: Path = RUNS) -> Path:
    """A new timestamped run dir (None), or a run's dir from its name or path."""
    if run is None:
        return runs / datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    path = Path(run)
    return path if path.is_absolute() or path.parent != Path(".") else runs / run


def train(path: Path, run: str | None = None, stages: list[str] | None = None, sets=(), smoke: bool = False) -> Path:
    """`python -m rogue_authorship train`: resolve the config, then run its pipeline (its top-level `pipeline`)."""
    config = configs.load(path, sets, smoke)
    if config["pipeline"] == "liu_buford":
        from rogue_authorship.replication import liu_buford

        return liu_buford.train(config, run, stages)
    return Pipeline(config, run_dir_of(run)).run(stages)


def resolve_run(run: str) -> Path:
    """A run dir from a path or a name under runs/authorship/."""
    run_dir = run_dir_of(run)
    if not (run_dir / "config.json").exists():
        raise FileNotFoundError(f"{run_dir} is not a run dir (no config.json)")
    return run_dir


def run_audit(run: str, sections: list[str] | None = None, force: bool = False, data_dir: Path = DATA) -> None:
    """`python -m rogue_authorship audit`: the audit of an existing run, from its config.json (old runs too)."""
    run_dir = resolve_run(run)
    seed_everything(configs.read_run(run_dir)["SEED"])
    audit.run(run_dir, configs.read_run(run_dir), data_dir, sections, force)


def compare(run_a: str, run_b: str) -> pd.DataFrame:
    """Two runs' metrics side by side; refuses runs built from different data or views."""
    dirs = [resolve_run(run_a), resolve_run(run_b)]
    flats = [configs.read_run(d) for d in dirs]
    for what, values in [
        ("raw data (data_sha256)", [data_hash(f) for f in flats]),
        ("views (commands/windows rows and split)", [views_sha256(d) for d in dirs]),
    ]:
        if None in values:
            raise ValueError(f"cannot compare: a run has no {what}")
        if values[0] != values[1]:
            raise ValueError(f"cannot compare {dirs[0].name} and {dirs[1].name}: their {what} differ")
    key = ["unit", "model", "subset"]
    cols = ["auroc", "ap", "macro_f1", "tpr@fpr", "fpr@fpr"]
    a, b = (pd.read_csv(d / "results.csv").set_index(key)[cols] for d in dirs)
    both = a.join(b, how="outer", lsuffix="_a", rsuffix="_b")
    for c in cols:
        both[f"{c}_delta"] = both[f"{c}_b"] - both[f"{c}_a"]
    order = [f"{c}_{s}" for c in cols for s in ["a", "b", "delta"]]
    both = both[order]
    subsets = both.index.get_level_values("subset").isin(["dev", "test", "test_matched", "eval_only"])
    print(f"A = {dirs[0]}\nB = {dirs[1]}")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(both[subsets].round(4).to_string())
    return both
