"""The authorship training pipeline: a config -> one run dir under runs/authorship/<timestamp>/.

Stages, in order (STAGES):

- views: raw tables -> cleaned, split, deduplicated `commands.parquet` and `windows.parquet`, plus
  `sequences.parquet` (held-out commands in order, for the audit) and `pretrain_corpus.parquet` (rogue_authorship.views)
- baselines: fit the CPU model kinds (probes, tfidf)
- models: fit the GPU model kinds (hf_classifier, setfit)
- evaluate: score every model's dev, test and eval-only rows -> predictions/, results.csv, results_long.csv
- audit: the shortcut audit -> audit/, plots/ (rogue_authorship.audit)

A plain run does every stage and skips work whose output exists, so rerunning a run dir (`--run`) resumes it;
evaluate re-scores a model whose files changed since it was scored (predictions/fingerprints.json). Naming stages
(`--stages evaluate,audit`) redoes just those: views are rebuilt (and must equal the saved ones), CPU models are refit,
every model is re-scored and every audit table rewritten; missing views are built first. Trained transformers are never
refit: delete their `<unit>__<name>/` and `<unit>__<name>_checkpoints/` dirs to retrain one. Pulled releases
(MANIFEST.sha256) are read-only: neither trained nor audited.

Every run dir has config.resolved.toml (the config), config.json (its flat keys, for releases and Predictor; `git` and
`code_sha256` of the session that created it), meta.json (git, hashes, seed, host and every session's stages, times,
git sha and code hash) and the outputs above.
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
RUNS = configs.RUNS_ROOT / "authorship"
DATA = ROOT / "data"
VIEW_FILES = [*(f"{unit}.parquet" for unit in UNITS), views.SEQUENCES, "pretrain_corpus.parquet"]
LONG_METRICS = ["auroc", "ap", "macro_f1", "f1_human", "f1_ai", "tpr@f1", "tpr@fpr", "fpr@fpr"]
LONG_METRICS += ["flagged@f1", "flagged@fpr"]
FINGERPRINTS = "fingerprints.json"  # in predictions/: {"<unit>__<name>": the model's fingerprint when it was scored}
# {"fit" | "scored": {"<unit>__<name>": views_sha256()}, "state": {"<path in the run dir>": views_sha256()}};
# runs before it have none, and runs before "state" have no "state"
VIEWS_USED = "views_used.json"
UNKNOWN = "unknown"  # the record of what a session finds without one when it starts without views: never matches
MANIFEST = "MANIFEST.sha256"  # release.MANIFEST: marks a pulled release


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
        for start in range(0, len(frame), 100_000):  # in slices: a row's hash depends on that row alone
            rows = frame.iloc[start : start + 100_000].astype(str)
            digest.update(pd.util.hash_pandas_object(rows, index=False).to_numpy().tobytes())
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
    # this session's checkout; the top-level values are the first session's (what built the run)
    current = {
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "code_sha256": views.code_sha256(),
        "uv_lock_sha": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None,
    }
    first = {k: old.get(k, current[k]) for k in current}
    meta = {
        "exp_id": Path(run_dir).name,
        "recipe": flat.get("NAME"),
        "kind": kind,
        "seed": flat["SEED"],
        "git_sha": first["git_sha"],
        "git_dirty": first["git_dirty"],
        "uv_lock_sha": first["uv_lock_sha"],
        "code_sha256": old.get("code_sha256", flat.get("code_sha256", current["code_sha256"])),
        "examples_hash": data_hash(flat),  # the raw tables read
        "split_hash": split_hash or views_sha256(run_dir),  # the views built from them
        "host": platform.node() or None,
        "created": old.get("created", session["started"]),
        "updated": now(),
        "sessions": [*old.get("sessions", []), current | session],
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
        self._views_hash: str | None = None

    # ----- setup
    def computed(self) -> dict:
        """The config.json keys this checkout determines before reading data: git, code hash, scrubber, the sources
        the config names (data.sources; without it the views stage records the sources it found), masks and the
        served models' names and files."""
        out = {"git": git("describe", "--always", "--dirty"), "code_sha256": views.code_sha256()}
        if self.config["data"].get("scrub", True):
            from rogue_data.scrub import SCRUBBER_VERSION

            out["SCRUBBER_VERSION"] = SCRUBBER_VERSION
        else:
            out["SCRUBBER_VERSION"] = None
        if (sources := configs.sources(self.config)) is not None:
            out["sources"] = sources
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
            if (built := self.flat.get("code_sha256")) and (changed := views.code_changed(built, views.code_sha256())):
                print(
                    f"WARNING: the saved views were built by other code ({', '.join(changed)} changed since); "
                    "they are reused as they are. `--stages views` rebuilds and checks them.",
                    flush=True,
                )
            return
        self._views_hash = None
        flat, data = self.flat, self.data_dir
        print("restricted sources:", views.check_restrictions(flat))
        rows = views.load_rows(flat, data)
        sources = {"sources": sorted(rows["source"].unique())}
        sources["data_sha256"] = views.data_sha256(flat | sources, data)  # the tables of the sources used
        configs.check_computed(self.run_dir, sources)
        self.flat = configs.write_flat(self.run_dir, self.config, {**self.flat, **sources})
        rows = views.clean_rows(rows, flat)  # its own statement, so that the raw rows are freed before the split
        rows = views.split_rows(rows, flat)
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

    def views_hash(self) -> str | None:
        if self._views_hash is None:
            self._views_hash = views_sha256(self.run_dir)
        return self._views_hash

    def views_used(self) -> dict[str, dict[str, str | None]]:
        path = self.run_dir / VIEWS_USED
        return json.loads(path.read_text()) if path.exists() else {"fit": {}, "scored": {}}

    def record_views(self, step: str, key: str) -> None:
        used = self.views_used()
        used[step][key] = self.views_hash()
        (self.run_dir / VIEWS_USED).write_text(json.dumps(used, indent=2, sort_keys=True) + "\n")

    def check_fit_views(self, key: str) -> None:
        """Refuse a model fit on other views than the run's current ones (a model without a record passes)."""
        fit = self.views_used()["fit"].get(key)
        if fit is not None and fit != self.views_hash():
            raise ValueError(
                f"{key} was fit on other views than {self.run_dir}'s current ones (views_sha256 {fit[:12]}, now "
                f"{str(self.views_hash())[:12]}): start a new run"
            )

    def check_state(self, model: models.Model, record: bool = True) -> None:
        """Refuse a model's leftover training state (checkpoints, mlm/, tokenizer/) started on other views.

        A path is recorded with the views when a fit starts without it (record); a path left by a run from before
        these records passes, as models do in check_fit_views.
        """
        used = self.views_used()
        state = used.setdefault("state", {})
        for path in model.resume_state(self.run_dir):
            name = path.relative_to(self.run_dir).as_posix()
            if not path.exists():
                state[name] = self.views_hash()
            elif (was := state.get(name)) is not None and was != self.views_hash():
                raise ValueError(
                    f"{name}/ in {self.run_dir} was started on other views than the current ones (views_sha256 "
                    f"{was[:12]}, now {str(self.views_hash())[:12]}): delete it or start a new run"
                )
        if record:
            (self.run_dir / VIEWS_USED).write_text(json.dumps(used, indent=2, sort_keys=True) + "\n")

    def adopt_views(self, record: str | None = None) -> None:
        """Give the trained models and saved predictions a session finds without a views_used.json record (runs from
        before it) one, as fingerprints.json is adopted, so that later changes of the views are caught. Predictions get
        the current views; a model gets its predictions' record (it was fit no later than they were scored), else the
        current views. Called at the start of a session whose views were already there.

        record=UNKNOWN, at the start of a session without views: what it finds was made from views that are gone, so
        the views it builds will not match them (models and states are refused, predictions and audit tables redone).
        """
        used = self.views_used()
        everything = [*self.instances("baselines"), *self.instances("models")]
        keys = {f"{model.unit}__{model.name}": model for model in everything}
        scored = [
            k for k in keys if k not in used["scored"] and (self.run_dir / "predictions" / f"{k}.parquet").exists()
        ]
        fit = [k for k, model in keys.items() if k not in used["fit"] and model.path(self.run_dir) is not None]
        fit = [k for k in fit if keys[k].trained(self.run_dir)]
        if record is not None:
            audit.adopt(self.run_dir, record)
        if not scored and not fit:
            return
        for key in scored:
            used["scored"][key] = record or self.views_hash()
        for key in fit:
            used["fit"][key] = used["scored"].get(key, record or self.views_hash())
        (self.run_dir / VIEWS_USED).write_text(json.dumps(used, indent=2, sort_keys=True) + "\n")
        print(
            f"{VIEWS_USED}: recorded {len(fit)} trained model(s) and {len(scored)} saved prediction(s) "
            f"found without a record{' as made from views that are gone' if record == UNKNOWN else ''}"
        )

    def preflight(self, stages: list[str], force: bool) -> None:
        """Before the first fit or score of a session: every unit's dev holds both labels (the thresholds need them),
        and the requested stages find no model they keep, and no state a fit would reuse, from other views, nor a model
        evaluate needs that nothing trains. A refusal then comes before anything is refit or re-scored."""
        for unit in UNITS:
            frame = pd.read_parquet(self.run_dir / f"{unit}.parquet", columns=["split", "label"])
            if frame.loc[frame["split"] == "dev", "label"].nunique() < 2:
                raise ValueError(f"{unit}: dev needs human and AI rows to set the thresholds (checked before fitting)")
        refit = set()
        for stage in [s for s in ("baselines", "models") if s in stages]:
            for model in self.instances(stage):
                key = f"{model.unit}__{model.name}"
                if model.trained(self.run_dir) and not (force and stage == "baselines"):
                    self.check_fit_views(key)
                else:
                    refit.add(key)
                    self.check_state(model, record=False)
        if "evaluate" in stages:
            done = self.done()
            for model in [*self.instances("baselines"), *self.instances("models")]:
                key = f"{model.unit}__{model.name}"
                if key in refit:
                    continue
                if model.trained(self.run_dir):
                    self.check_fit_views(key)
                elif not self.kept(model, done, force):
                    raise FileNotFoundError(f"{key} is not trained: run its fit stage first")

    def has_views(self) -> bool:
        return all((self.run_dir / f"{unit}.parquet").exists() for unit in UNITS)

    def train_dev(self, unit: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """A unit's train and dev rows, with the columns a model kind's fit() reads."""
        frame = pd.read_parquet(self.run_dir / f"{unit}.parquet", columns=["text", "label", "split"])
        return frame[frame["split"] == "train"], frame[frame["split"] == "dev"]

    def held(self, unit: str) -> pd.DataFrame:
        """A unit's dev, test and eval-only rows, with the columns scoring and metrics.evaluate() read."""
        columns = ["id", "text", "label", "split", "source", "matched", "matched_set"]
        frame = pd.read_parquet(self.run_dir / f"{unit}.parquet", columns=columns)
        return frame[frame["split"] != "train"]

    def instances(self, stage: str) -> list[models.Model]:
        """The stage's models, unit by unit within each stage."""
        wanted = [k for k in self.kinds if (k in BASELINE_KINDS) == (stage == "baselines")]
        found = models.instances(self.flat, wanted)
        return sorted(found, key=lambda model: UNITS.index(model.unit))

    def fit(self, stage: str, force: bool) -> None:
        unit = None  # the unit whose rows are held: one at a time, and its models follow each other (instances)
        for model in self.instances(stage):
            key = f"{model.unit}__{model.name}"
            if model.trained(self.run_dir) and not (force and stage == "baselines"):
                self.check_fit_views(key)
                print(f"{stage}: {key} trained, skipped")
                continue
            if model.unit != unit:
                unit = model.unit
                train, dev = self.train_dev(unit)
            start = time.perf_counter()
            self.check_state(model)
            model.fit(train, dev, self.run_dir)
            self.record_views("fit", key)
            print(f"{stage}: {key} fit in {time.perf_counter() - start:.0f}s", flush=True)

    def stale(self, model: models.Model, fingerprints: dict) -> bool:
        """Whether a scored model changed since: its fingerprint differs from the saved one (runs scored before
        fingerprints were saved: its files are newer than its predictions)."""
        key, current = f"{model.unit}__{model.name}", model.fingerprint(self.run_dir)
        if key in fingerprints:
            return fingerprints[key] != current
        path = model.path(self.run_dir)
        prediction = self.run_dir / "predictions" / f"{key}.parquet"
        return path is not None and path.stat().st_mtime_ns > prediction.stat().st_mtime_ns

    def done(self) -> set[tuple[str, str]]:
        """The (unit, model) pairs in results.csv."""
        path = self.run_dir / "results.csv"
        if not path.exists():
            return set()
        saved = pd.read_csv(path)
        return set(zip(saved["unit"], saved["model"], strict=True))

    def kept(self, model: models.Model, done: set[tuple[str, str]], force: bool) -> bool:
        """Whether evaluate() may keep a model's saved predictions for how they were scored: not forced, in results.csv
        with its predictions file, and scored on the current views (a model that changed since is found by stale()).
        An untrained model must have them kept."""
        key = f"{model.unit}__{model.name}"
        scored = (model.unit, model.name) in done and (self.run_dir / "predictions" / f"{key}.parquet").exists()
        current = self.views_hash()
        return not force and scored and self.views_used()["scored"].get(key, current) == current

    def evaluate(self, force: bool) -> None:
        unit = None  # the unit whose held-out rows are held, as in fit()
        results_path = self.run_dir / "results.csv"
        fingerprints_path = self.run_dir / "predictions" / FINGERPRINTS
        fingerprints = json.loads(fingerprints_path.read_text()) if fingerprints_path.exists() else {}
        done = self.done()
        for model in [*self.instances("baselines"), *self.instances("models")]:
            key = f"{model.unit}__{model.name}"
            prediction = self.run_dir / "predictions" / f"{key}.parquet"
            scored = (model.unit, model.name) in done and prediction.exists()
            if model.trained(self.run_dir):
                self.check_fit_views(key)
            if not force and scored and not self.kept(model, done, force):
                print(f"evaluate: {key} was scored on other views, re-scoring")
            elif self.kept(model, done, force):
                if not model.trained(self.run_dir):
                    print(f"evaluate: {key} has predictions but no saved model, kept")
                    continue
                if not self.stale(model, fingerprints):
                    if key not in fingerprints:  # a run scored before fingerprints were saved
                        fingerprints[key] = model.fingerprint(self.run_dir)
                        fingerprints_path.write_text(json.dumps(fingerprints, indent=2, sort_keys=True) + "\n")
                    continue
                print(f"evaluate: {key} changed since it was scored, re-scoring")
            if not model.trained(self.run_dir):
                raise FileNotFoundError(f"{key} is not trained: run its fit stage first")
            if model.unit != unit:
                unit = model.unit
                held = self.held(unit)
            scores = model.load(self.run_dir).held_scores(held["text"].tolist())
            m.evaluate(self.run_dir, model.unit, model.name, held.assign(score=scores), self.flat)
            fingerprints[key] = model.fingerprint(self.run_dir)
            fingerprints_path.write_text(json.dumps(fingerprints, indent=2, sort_keys=True) + "\n")
            self.record_views("scored", key)
            print(f"evaluate: {key}", flush=True)
        if results_path.exists():
            with pd.option_context("display.width", 250, "display.max_columns", 40):
                print(m.report(self.run_dir).to_string())

    def audit(self, force: bool) -> None:
        audit.run(self.run_dir, self.flat, self.data_dir, force=force, views_hash=self.views_hash())

    # ----- driver
    def run(self, stages: list[str] | None = None) -> Path:
        unknown = sorted(set(stages or []) - set(STAGES))
        if unknown:
            raise ValueError(f"unknown stages {', '.join(unknown)}; known: {', '.join(STAGES)}")
        self.setup()
        session = {"started": now(), "argv": sys.argv[1:], "stages": stages or STAGES}
        print(f"run dir: {self.run_dir} | git {self.flat.get('git')} | seed {self.config['seed']}", flush=True)
        try:
            if self.has_views():
                self.adopt_views()
            else:  # views a session builds are new: what it finds was not made from them
                self.adopt_views(UNKNOWN)
            requested, checked = [s for s in STAGES if stages is None or s in stages], False
            for stage in requested:
                if stage != "views" and not self.has_views():
                    print("===== views (missing: built first)", flush=True)
                    seed_everything(self.config["seed"])
                    self.views(force=False)
                force = stages is not None
                if stage in ("baselines", "models", "evaluate") and not checked:
                    self.preflight(requested, force)
                    checked = True
                print(f"===== {stage}", flush=True)
                seed_everything(self.config["seed"])
                if stage == "views":
                    self.views(force)
                elif stage in ("baselines", "models"):
                    self.fit(stage, force)
                elif stage == "evaluate":
                    self.evaluate(force)
                    meta = meta_of(self.run_dir, self.flat, session, split_hash=self.views_hash())
                    results_long(self.run_dir, self.flat, meta)
                elif stage == "audit":
                    self.audit(force)
            session["status"] = "done"
        except BaseException as error:
            session["status"] = f"failed: {type(error).__name__}"
            raise
        finally:
            session["finished"] = now()
            write_meta(self.run_dir, self.flat, session, split_hash=self.views_hash())  # one hash per session
        print(f"run dir: {self.run_dir}")
        return self.run_dir


def run_dir_of(run: str | None, runs: Path = RUNS) -> Path:
    """A new timestamped run dir (None), or a run's dir from its name or path."""
    if run is None:
        return runs / datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    path = Path(run)
    return path if path.is_absolute() or path.parent != Path(".") else runs / run


def refuse_release(run_dir: Path, action: str) -> None:
    """ValueError if run_dir is a pulled release: its files must keep matching MANIFEST.sha256 (release.verify_run)."""
    if (Path(run_dir) / MANIFEST).exists():
        raise ValueError(
            f"{run_dir} is a pulled release ({MANIFEST}), which is read-only: cannot {action} it. "
            "Releases ship their TF-IDF baselines and results; to retrain, start a new run (no --run)."
        )


def train(path: Path, run: str | None = None, stages: list[str] | None = None, sets=(), smoke: bool = False) -> Path:
    """`python -m rogue_authorship train`: resolve the config, then run its pipeline (its top-level `pipeline`)."""
    config = configs.load(path, sets, smoke)
    if config["pipeline"] == "liu_buford":
        from rogue_authorship.replication import liu_buford

        return liu_buford.train(config, run, stages)
    run_dir = run_dir_of(run)
    refuse_release(run_dir, "train")
    return Pipeline(config, run_dir).run(stages)


def resolve_run(run: str) -> Path:
    """A run dir from a path or a name under runs/authorship/."""
    run_dir = run_dir_of(run)
    if not (run_dir / "config.json").exists():
        raise FileNotFoundError(f"{run_dir} is not a run dir (no config.json)")
    return run_dir


def run_audit(run: str, sections: list[str] | None = None, force: bool = False, data_dir: Path = DATA) -> None:
    """`python -m rogue_authorship audit`: the audit of an existing run, from its config.json (old runs too)."""
    run_dir = resolve_run(run)
    refuse_release(run_dir, "audit")
    seed_everything(configs.read_run(run_dir)["SEED"])
    audit.run(run_dir, configs.read_run(run_dir), data_dir, sections, force)


def compare(run_a: str, run_b: str) -> pd.DataFrame:
    """Two runs' metrics side by side; refuses runs built from different data or views."""
    dirs = [resolve_run(run_a), resolve_run(run_b)]
    flats = [configs.read_run(d) for d in dirs]
    for d in dirs:  # views_used.json: the views each model's results were scored on
        scored = json.loads((d / VIEWS_USED).read_text())["scored"] if (d / VIEWS_USED).exists() else {}
        if (now := views_sha256(d)) and (stale := sorted(k for k, used in scored.items() if used != now)):
            raise ValueError(f"cannot compare: {d.name}'s results were scored on other views ({', '.join(stale)})")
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
