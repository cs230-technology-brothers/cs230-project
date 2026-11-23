"""Shortcut audit, CPU only: how much of the TF-IDF result is authorship, and how much is
source, length, masking or harness? Tables go to `<run>/audit/`, the plot to `<run>/plots/`.

Needs the run's views and the TF-IDF and length-probe predictions (the `evaluate` stage), not the transformers;
`same_task` reads every model's saved predictions, the transformers' too, and no model file.
Thresholds always come from dev. The retrained TF-IDF models use the tfidf kind's settings on pre-hashed features and
score with log-odds; they train on the fine-tuning mix (every human train command, at most `AI_PER_HUMAN` AI train
commands per human one), because all AI train commands do not fit in memory three times over.

Sections (each skipped when its table exists and was made from the run's current views, unless forced): bootstrap,
same_task, length, masking, leave_one_out, session_length, top_features (also errors.csv). `audit/views_sha256.json`
records the views each table was made from; a table from before that record is recorded with the current views when
first found. Saved predictions scored on other views than the current ones (views_used.json `scored`) are refused.
"""

import json
import time
from collections.abc import Iterator
from functools import cached_property
from itertools import batched
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from rogue_authorship import UNITS, plots, views
from rogue_authorship.metrics import KEYS, bootstrap, ci, dev_thresholds, metrics
from rogue_authorship.models.tfidf import ROWS, classifier, hash_texts, hasher
from rogue_authorship.text import normalize

SECTIONS = {  # section -> the table that marks it done
    "bootstrap": "bootstrap.csv",
    "same_task": "same_task.csv",
    "length": "length.csv",
    "masking": "masking.csv",
    "leave_one_out": "leave_one_out.csv",
    "session_length": "session_length.csv",
    "top_features": "top_features.csv",
}
MADE_FROM = "views_sha256.json"  # in audit/: {section: views_sha256 of the views its table was made from}
FIXED = 20  # session_length: `test, n>=FIXED` keeps the same test trajectories at every k <= FIXED
# the columns of a view (views.COLUMNS) that the audit reads
VIEW_COLUMNS = ["id", "text", "label", "component", "split", "source", "harness", "trajectory_id", "matched"]
# same_task: where a person and agents worked on the same task, the AUROC within each task, averaged over tasks with
# each task weighted alike, on the views' rows (each distinct text once; see docs/model.md, Same-task score).
# Each family is a human source and the AI sources whose rows answer the same tasks. A task is a row's group without
# its namespace: terminalbench_oracles is outside the terminalbench namespace (data.namespaces), but its scripts carry
# TB2's task names
FAMILIES = {
    "terminalbench": ("terminalbench_oracles", ("terminalbench2_trajectories",)),  # oracle scripts, agent runs
    "basharena": ("stackexchange_seed_answers", ("monitoringbench", "labeled_bashbench")),  # by seed question
}
MIN_GROUPS = 20  # same_task: with fewer tasks holding both labels, over all families, there is no value
MIN_FAMILY_GROUPS = 5  # and with fewer in one family, no value for that family
REFERENCES = ("length", "tfidf")  # same_task: the baselines every model is compared with, on the same tasks and draws


def held_subsets(split: pd.Series, label: pd.Series, matched) -> dict[str, pd.Series]:
    """metrics.evaluate's subsets: eval-only rows plus the test rows of any label they lack."""
    test, eval_only = split.eq("test"), split.eq("eval_only")
    return {
        "test": test,
        "matched": (test | eval_only) & matched,
        "eval_only": eval_only | (test & ~label.isin(label[eval_only])),
    }


def family_rows(view: pd.DataFrame) -> pd.DataFrame:
    """The test and eval-only rows of FAMILIES (each family's human rows and its AI sources' AI rows) in tasks that
    hold both labels, with `family`, `task` and `key` (family and task) added and a fresh index."""
    parts = []
    for family, (human, ai) in FAMILIES.items():
        authored = (view["source"].eq(human) & view["label"].eq(0)) | (view["source"].isin(ai) & view["label"].eq(1))
        rows = view[view["split"].isin(["test", "eval_only"]) & authored]
        task = rows["group"].str.replace(r"^[^:]*:", "", regex=True)  # a string column even with no rows
        rows = rows.assign(family=family, task=task, key=family + ":" + task)
        parts.append(rows[rows.groupby("task")["label"].transform("nunique").eq(2)])
    return pd.concat(parts, ignore_index=True)


def task_aurocs(rows: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    """Per `key` of family_rows(): the AUROC within the task (AI above human, ties half) and its pairs, the task's AI
    rows times its human rows."""
    frame = pd.DataFrame({"key": rows["key"].to_numpy(), "label": rows["label"].to_numpy(), "score": score})
    by_task = {key: (task["label"], task["score"]) for key, task in frame.groupby("key", sort=True)}
    return pd.DataFrame(
        {
            "auroc": {key: roc_auc_score(label, score) for key, (label, score) in by_task.items()},
            "pairs": {key: int(label.sum() * (len(label) - label.sum())) for key, (label, _) in by_task.items()},
        }
    )


def group_mean(tasks: pd.DataFrame, references: dict[str, pd.DataFrame], draws: np.ndarray | None) -> dict[str, float]:
    """task_aurocs() rows of some tasks -> their mean AUROC with its 95% interval over `draws` (rows of resampled task
    positions), the AUROC pooled over pairs, and per REFERENCES model the mean difference to its rows of the same tasks
    with its interval over the same draws (NaN for a reference without rows). All NaN when draws is None (too few
    tasks)."""
    r = dict.fromkeys(["group_mean", "group_mean_lo", "group_mean_hi", "pooled"], np.nan)
    r |= dict.fromkeys([f"vs_{name}{end}" for name in REFERENCES for end in ["", "_lo", "_hi"]], np.nan)
    if draws is None:
        return r
    auroc = tasks["auroc"].to_numpy()
    r["group_mean"] = auroc.mean()
    r["group_mean_lo"], r["group_mean_hi"] = np.percentile(auroc[draws].mean(axis=1), [2.5, 97.5])
    r["pooled"] = (auroc * tasks["pairs"]).sum() / tasks["pairs"].sum()
    for name, reference in references.items():
        diff = auroc - reference["auroc"].to_numpy()
        r[f"vs_{name}"] = diff.mean()
        r[f"vs_{name}_lo"], r[f"vs_{name}_hi"] = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
    return r


def length_matched(frame: pd.DataFrame, seed: int, ratio: int = 5) -> pd.DataFrame:
    """Every human row plus up to `ratio` AI rows per human row from the same ~5%-wide length bucket (seeded)."""
    bucket = np.round(20 * np.log(frame["text"].str.len()))
    parts = []
    for _, rows in frame.groupby(bucket):
        human, ai = rows[rows["label"] == 0], rows[rows["label"] == 1]
        if len(human) and len(ai):
            parts += [human, ai.sample(min(len(ai), ratio * len(human)), random_state=seed)]
    return pd.concat(parts)


def scores(model, chunks) -> np.ndarray:
    """A fit_tfidf() model's log-odds of hashed rows, a chunk at a time: its TF-IDF step weights a copy of each."""
    return np.concatenate([model.decision_function(chunk) for chunk in chunks])


class Audit:
    def __init__(self, run_dir: Path, config: dict, data_dir: Path, views_hash: str | None = None) -> None:
        """views_hash: the run's views_sha256 when the caller has it (the pipeline does); hashed when first needed."""
        self.run_dir, self.config, self.data_dir = Path(run_dir), config, Path(data_dir)
        self.out = self.run_dir / "audit"
        self.out.mkdir(exist_ok=True)
        self.seed, self.n_boot = config["SEED"], config["N_BOOT"]
        self.hasher = hasher(config)
        self.raw_checked = False
        self._views_hash = views_hash

    @property
    def views_hash(self) -> str | None:
        if self._views_hash is None:
            from rogue_authorship.pipeline import views_sha256  # pipeline imports this module

            self._views_hash = views_sha256(self.run_dir)
        return self._views_hash

    def run(self, sections: list[str] | None = None, force: bool = False) -> None:
        for section in sections or list(SECTIONS):
            if section not in SECTIONS:
                raise ValueError(f"unknown audit section {section!r}; known: {', '.join(SECTIONS)}")
        if self.views_hash is None:  # every section reads the views, and a null record would never match
            raise FileNotFoundError(f"no views in {self.run_dir}: rebuild them with just authorship-views")
        path = self.out / MADE_FROM
        made = json.loads(path.read_text()) if path.exists() else {}
        for section in sections or list(SECTIONS):
            table = SECTIONS[section]
            if not force and (self.out / table).exists():
                if section not in made:  # a table from before the record: adopted
                    made[section] = self.views_hash
                    path.write_text(json.dumps(made, indent=2, sort_keys=True) + "\n")
                if (was := made[section]) == self.views_hash:
                    print(f"audit {section}: {table} exists, skipped")
                    continue
                print(f"audit {section}: {table} was made from other views (views_sha256 {str(was)[:12]}), redoing")
            print(f"===== audit {section}", flush=True)
            getattr(self, section)()
            made[section] = self.views_hash
            path.write_text(json.dumps(made, indent=2, sort_keys=True) + "\n")

    def check_raw(self) -> None:
        """Before a section reads the raw tables (masking, a rebuild of sequences): ValueError unless they are the
        ones the run's views were built from (config.json's data_sha256); a warning for runs that recorded none."""
        if self.raw_checked:
            return
        self.raw_checked = True
        saved = self.config.get("data_sha256")
        if not saved:
            print("WARNING: the run records no data_sha256; the raw tables cannot be checked against its views")
            return
        now = views.data_sha256(self.config, self.data_dir)
        differ = sorted(s for s in saved.keys() | now.keys() if saved.get(s) != now.get(s))
        if differ:
            raise ValueError(
                f"the raw tables of {', '.join(differ)} in {self.data_dir} differ from those {self.run_dir.name} was "
                "built from (config.json data_sha256): rebuild them at the run's commit (config.json `git`)"
            )

    def _boot(self, label, score, component, t=None) -> dict[str, float]:
        return bootstrap(label, score, component, self.seed, self.n_boot, t)

    def _thresholds(self, y, score) -> dict[str, float]:
        return dev_thresholds(y, score, self.config["MAX_FPR"])

    def view(self, unit: str, columns: list[str] | None = None) -> pd.DataFrame:
        """A unit's view (`columns`, by default VIEW_COLUMNS), read where it is used and not kept: the refits run
        without it."""
        return pd.read_parquet(self.run_dir / f"{unit}.parquet", columns=columns or VIEW_COLUMNS)

    def saved(self, unit: str, model: str, columns: list[str] | None = None) -> pd.DataFrame:
        """The saved held-out scores of a model joined back to the unit's columns (view()); ValueError if they were
        scored on other views than the current ones (predictions from before views_used.json pass)."""
        from rogue_authorship.pipeline import VIEWS_USED

        key = f"{unit}__{model}"
        used = self.run_dir / VIEWS_USED
        was = json.loads(used.read_text()).get("scored", {}).get(key) if used.exists() else None
        if was is not None and was != self.views_hash:
            raise ValueError(
                f"predictions/{key}.parquet in {self.run_dir} was scored on other views than the current ones "
                f"(views_sha256 {str(was)[:12]}, now {str(self.views_hash)[:12]}): run the evaluate stage first"
            )
        path = self.run_dir / "predictions" / f"{key}.parquet"
        return self.view(unit, columns).merge(pd.read_parquet(path)[["id", "score"]], on="id")

    @cached_property
    def cmds(self) -> pd.DataFrame:
        # the fine-tuning mix (every human train row, at most AI_PER_HUMAN AI rows per human row, sampled with SEED):
        # the hashed features of every AI train row do not fit in memory alongside the other variants
        cmds = self.view("commands")
        ai_train = cmds["split"].eq("train") & cmds["label"].eq(1)
        human_train = cmds["split"].eq("train") & cmds["label"].eq(0)
        n_ai = min(ai_train.sum(), self.config["AI_PER_HUMAN"] * human_train.sum())
        cmds = pd.concat([cmds[~ai_train], cmds[ai_train].sample(n=n_ai, random_state=self.seed)]).sort_index()
        return cmds.reset_index(drop=True)

    @property
    def y(self) -> np.ndarray:
        return self.cmds["label"].to_numpy()

    @property
    def is_train(self) -> np.ndarray:
        return self.cmds["split"].eq("train").to_numpy()

    def fit_tfidf(self, hashed, labels):
        """The tfidf kind's TF-IDF on `hasher` features, which it weights in place (as Tfidf.fit does): every caller
        hands it rows it selected or hashed for this fit."""
        model = make_pipeline(TfidfTransformer(sublinear_tf=True), classifier(self.config))
        tfidf, clf = (step for _, step in model.steps)
        clf.fit(tfidf.fit(hashed).transform(hashed, copy=False), labels)
        return model

    def hashed(self, texts) -> Iterator:
        """`hasher` features of texts as hash_texts() builds them, ROWS texts at a time."""
        return (hash_texts(self.hasher, batch) for batch in batched(texts, ROWS, strict=False))

    def held_scores(self, model, chunks) -> np.ndarray:
        """scores() of the held-out rows of `cmds`, as a column of `cmds`: NaN on the train rows, whose scores no table
        reads."""
        held = scores(model, chunks)
        score = np.full(len(self.cmds), np.nan, held.dtype)
        score[~self.is_train] = held
        return score

    def audit_metrics(self, frame: pd.DataFrame, score) -> dict[str, float]:
        """Dev thresholds; KEYS with 95% intervals on test, matched test and eval-only."""
        s, split = pd.Series(np.asarray(score), frame.index), frame["split"]
        t = self._thresholds(frame.loc[split == "dev", "label"], s[split == "dev"])
        r = {}
        for name, m in held_subsets(split, frame["label"], frame["matched"]).items():
            if frame.loc[m, "label"].nunique() == 2:
                point = metrics(frame.loc[m, "label"], s[m], t)
                interval = self._boot(frame.loc[m, "label"], s[m], frame.loc[m, "component"], t)
                r |= {f"{name}_{k}": point[k] for k in KEYS} | {f"{name}_{k}": v for k, v in interval.items()}
        return r

    def bootstrap(self) -> pd.DataFrame:
        """95% intervals for TF-IDF and the length probe on test and matched test, dev thresholds fixed."""
        boots = []
        for unit in UNITS:
            for model in ["tfidf", "length"]:
                scored = self.saved(unit, model)
                dev = scored[scored["split"] == "dev"]
                t = self._thresholds(dev["label"], dev["score"])
                subsets = held_subsets(scored["split"], scored["label"], scored["matched"])
                for subset in ["test", "matched"]:
                    frame = scored[subsets[subset]]
                    if frame["label"].nunique() < 2:
                        continue
                    point = metrics(frame["label"], frame["score"], t)
                    boots.append(
                        {"unit": unit, "model": model, "subset": subset, "components": frame["component"].nunique()}
                        | {k: point[k] for k in ["n_human", "n_ai", *KEYS]}
                        | self._boot(frame["label"], frame["score"], frame["component"], t)
                    )
        boots = pd.DataFrame(boots)
        boots.to_csv(self.out / "bootstrap.csv", index=False)
        print(ci(boots).to_string(index=False))
        return boots

    def same_task(self) -> pd.DataFrame:
        """The same-task score for each unit and saved model, over all FAMILIES and per family: group_mean() of the
        tasks, and the shares of the human and AI rows flagged at the alert threshold. Rows are the views' (one per
        distinct text). `trained` says whether a family's sources have train rows: its tasks are held out either way."""
        table = []
        for unit in UNITS:
            view = self.view(unit, ["id", "label", "group", "split", "source"])
            rows = family_rows(view)
            in_train = set(view.loc[view["split"].eq("train"), "source"])
            del view
            human = rows["label"].eq(0).to_numpy()
            prefix = f"{unit}__"
            models = sorted(
                p.stem.removeprefix(prefix) for p in (self.run_dir / "predictions").glob(f"{prefix}*.parquet")
            )
            per_task, flagged = {}, {}
            for model in models:
                scored = self.saved(unit, model, ["id", "label", "split"])
                dev = scored[scored["split"] == "dev"]
                alert = self._thresholds(dev["label"], dev["score"])["fpr"]
                score = rows[["id"]].merge(scored[["id", "score"]], how="left", on="id")["score"].to_numpy()
                if np.isnan(score).any():
                    raise ValueError(f"predictions/{prefix}{model}.parquet has no score for some rows of FAMILIES")
                per_task[model], flagged[model] = task_aurocs(rows, score), score >= alert
            scopes = {"all": (list(FAMILIES), MIN_GROUPS)} | {f: ([f], MIN_FAMILY_GROUPS) for f in FAMILIES}
            for scope, (families, minimum) in scopes.items():
                member = rows["family"].isin(families).to_numpy()
                keys = sorted(rows.loc[member, "key"].unique())
                # fewer tasks than the minimum: no value; the same draws for every model, so the differences pair
                enough, rng = len(keys) >= minimum, np.random.default_rng(self.seed)
                draws = rng.integers(0, len(keys), (self.n_boot, len(keys))) if enough else None
                trained = any(s in in_train for f in families for s in [FAMILIES[f][0], *FAMILIES[f][1]])
                references = {name: per_task[name].loc[keys] for name in REFERENCES if name in per_task}
                for model in models:
                    tasks = per_task[model].loc[keys]
                    r: dict[str, object] = {"unit": unit, "model": model, "family": scope, "groups": len(keys)}
                    r |= {"trained": trained, "n_human": (member & human).sum(), "n_ai": (member & ~human).sum()}
                    r |= {"pairs": tasks["pairs"].sum()} | group_mean(tasks, references, draws)
                    for name, side in [("human", member & human), ("ai", member & ~human)]:
                        r[f"{name}_flagged@fpr"] = flagged[model][side].mean() if side.any() else np.nan
                    table.append(r)
        table = pd.DataFrame(table)
        table.to_csv(self.out / "same_task.csv", index=False)
        with pd.option_context("display.width", 250):
            print(ci(table).round(3).to_string(index=False))
        return table

    def length(self) -> pd.DataFrame:
        """TF-IDF AUROC within quintiles of length (human test cut points) and on a length-matched subset."""
        by_length = []
        for unit in UNITS:
            test = self.saved(unit, "tfidf").query("split == 'test'")
            if test["label"].nunique() < 2:  # smoke runs: a test split without one label has no quintiles
                print(f"{unit}: test has only label {test['label'].unique().tolist()}, skipped")
                continue
            length = test["text"].str.len()
            cuts = np.unique(np.quantile(length[test["label"] == 0], np.linspace(0, 1, 6)))
            cuts[0], cuts[-1] = 0, np.inf
            subsets = {"all": test} | {str(b): rows for b, rows in test.groupby(pd.cut(length, cuts), observed=True)}
            subsets["length-matched"] = length_matched(test, self.seed)
            for name, rows in subsets.items():
                r = {
                    "unit": unit,
                    "subset": name,
                    "n_human": rows["label"].eq(0).sum(),
                    "n_ai": rows["label"].eq(1).sum(),
                }
                if rows["label"].nunique() == 2:
                    interval = self._boot(rows["label"], rows["score"], rows["component"])
                    r |= {"auroc_tfidf": roc_auc_score(rows["label"], rows["score"])}
                    r |= {f"auroc_tfidf_{b}": interval[f"auroc_{b}"] for b in ["lo", "hi"]}
                    r |= {"auroc_length": roc_auc_score(rows["label"], rows["text"].str.len())}
                by_length.append(r)
        by_length = pd.DataFrame(by_length)
        by_length.to_csv(self.out / "length.csv", index=False)
        print(ci(by_length).round(3).to_string(index=False))
        return by_length

    def _unmasked(self) -> pd.Series:
        # the raw command of each audited row, read with a semi-join on the view's keys: the raw tables hold far more
        # than fits in memory
        cmds = self.cmds
        keys = cmds[["source", "trajectory_id"]].assign(step=cmds["id"].str.rsplit("/", n=1).str[1].astype("int64"))
        self.check_raw()
        files = views.raw_files(self.config, self.data_dir)
        db = duckdb.connect()
        db.register("keys", keys.drop_duplicates())
        raw = db.execute(
            """select r.source, r.trajectory_id, r.step::bigint as step, r.command
            from read_parquet(?, union_by_name = true) r semi join keys k
            on r.source = k.source and r.trajectory_id = k.trajectory_id and r.step::bigint = k.step""",
            [[str(f) for f in files]],
        ).df()
        db.close()
        unmasked = keys.merge(raw, how="left", on=["source", "trajectory_id", "step"])["command"]
        assert len(unmasked) == len(cmds) and unmasked.notna().all()
        if self.config.get("SCRUBBER_VERSION"):
            from rogue_data.scrub import scrub

            return unmasked.map(lambda command: normalize(scrub(command)[0], self.config["MAX_CMD_CHARS"]))
        return unmasked.map(lambda command: normalize(command, self.config["MAX_CMD_CHARS"]))

    # Model (a) of the masking ablation: the baselines' TF-IDF refit on the fine-tuning mix, reused by leave_one_out
    # and session_length. Its rows are hashed once: the train rows into one matrix, which leave_one_out refits on parts
    # of, the held-out rows into chunks, which are only scored (stacked, they would be held twice while stacking).
    @cached_property
    def train_masked(self):
        return hash_texts(self.hasher, self.cmds["text"][self.is_train])

    @cached_property
    def held_masked(self) -> list:
        return list(self.hashed(self.cmds["text"][~self.is_train]))

    @cached_property
    def model_masked(self):
        return self.fit_tfidf(self.train_masked.copy(), self.y[self.is_train])  # a copy: the counts are refit on

    @cached_property
    def score_masked(self) -> np.ndarray:
        return self.held_scores(self.model_masked, self.held_masked)

    def masking(self) -> pd.DataFrame:
        """TF-IDF retrained on (a) masked text, (b) `<SANDBOX>` deleted, (c) no masks (scrubbed if the run
        scrubs, then normalize(); mask-dropped commands stay dropped)."""
        cmds = self.cmds
        text = cmds["text"]
        variants = {
            "masked": lambda: text,
            "sandbox_deleted": lambda: text.str.replace(views.SANDBOX, "", regex=False),
            "unmasked": self._unmasked,
        }
        has_sandbox = text.str.contains(views.SANDBOX, regex=False)
        print("share with <SANDBOX> by label:", has_sandbox.groupby(cmds["label"]).mean().round(4).to_dict())
        print("human, by source:", has_sandbox[cmds["label"] == 0].groupby(cmds["source"]).mean().round(4).to_dict())
        ablation = []
        for name, variant in variants.items():
            start = time.perf_counter()
            if name == "masked":
                score = self.score_masked
            else:  # only the train rows' features are held: the held-out rows are hashed as they are scored
                text = variant()
                # pyarrow's pool still holds the memory of the frames dropped so far (the view `cmds` was sampled from,
                # the raw commands of _unmasked): handed back before this variant's features are built on top of it
                pa.default_memory_pool().release_unused()
                model = self.fit_tfidf(hash_texts(self.hasher, text[self.is_train]), self.y[self.is_train])
                score = self.held_scores(model, self.hashed(text[~self.is_train]))
            ablation.append(
                {"variant": name, "seconds": round(time.perf_counter() - start)} | self.audit_metrics(cmds, score)
            )
        ablation = pd.DataFrame(ablation)
        ablation.to_csv(self.out / "masking.csv", index=False)
        print(ci(ablation).T.to_string(header=False))
        return ablation

    def leave_one_out(self) -> pd.DataFrame:
        """per human source and per AI harness with >= 1,000 test commands, retrain without its rows."""
        cmds, y, is_train = self.cmds, self.y, self.is_train
        train_masked, held_masked, score_masked = self.train_masked, self.held_masked, self.score_masked
        human_sources = sorted(cmds.loc[cmds["label"] == 0, "source"].unique())
        left_out = {f"human:{s}": cmds["source"].eq(s) for s in human_sources}
        ai_test = cmds.loc[cmds["split"].eq("test") & cmds["label"].eq(1), "harness"].value_counts()
        left_out |= {f"ai:{h}": cmds["harness"].eq(h) for h in ai_test[ai_test >= 1000].index}
        is_dev, is_test = cmds["split"].eq("dev").to_numpy(), cmds["split"].eq("test").to_numpy()
        t_in = self._thresholds(y[is_dev], score_masked[is_dev])
        loso = []
        for name, rows in left_out.items():
            out = rows.to_numpy()
            held = is_test & out
            if not held.any():
                continue
            model = self.fit_tfidf(train_masked[~out[is_train]], y[is_train & ~out])
            score = self.held_scores(model, held_masked)
            t_out = self._thresholds(y[is_dev & ~out], score[is_dev & ~out])
            against = held | (is_test & (y != y[held][0]))
            r = {"held_out": name, "train_dropped": (is_train & out).sum(), "n_test": held.sum()}
            r["components"] = cmds.loc[held, "component"].nunique()
            for tag, s, t in [("in", score_masked, t_in), ("out", score, t_out)]:
                r[f"auroc_{tag}"] = roc_auc_score(y[against], s[against])
                interval = self._boot(y[against], s[against], cmds.loc[against, "component"])
                r |= {f"auroc_{tag}_{b}": interval[f"auroc_{b}"] for b in ["lo", "hi"]}
                r |= {f"flagged@{k}_{tag}": (s[held] >= v).mean() for k, v in t.items()}
            loso.append(r)
            print(f"{name}: AUROC {r['auroc_in']:.3f} -> {r['auroc_out']:.3f}", flush=True)
        del self.train_masked, self.held_masked  # model (a) and its scores are cached: nothing reads these again
        loso = pd.DataFrame(loso)
        loso.to_csv(self.out / "leave_one_out.csv", index=False)
        print(ci(loso).round(3).to_string(index=False))
        return loso

    def sequences(self) -> pd.DataFrame:
        """Every cleaned dev, test and eval-only command in trajectory order, before dedupe (views' sequences file;
        rebuilt from the raw tables for runs that predate it)."""
        path = self.run_dir / views.SEQUENCES
        if not path.exists():
            self.check_raw()
            rows, _, _ = views.build(self.config, self.data_dir)
            views.save_sequences(self.run_dir, rows)
        return pd.read_parquet(path)

    def command_scores(self, commands: pd.Series) -> np.ndarray:
        """Model (a)'s log-odds of commands, each distinct one scored once. A missing command is kept as one (no -1
        code), so the hasher rejects it. Once score_masked is computed (masking, leave_one_out), a command that is a
        held-out text of `cmds` takes its score there, since a row's score depends on its text alone."""
        codes, texts = pd.factorize(commands, use_na_sentinel=False)
        if "score_masked" not in vars(self):  # not computed for this: it would hash and keep every held-out row
            return scores(self.model_masked, self.hashed(texts))[codes]
        held = ~self.is_train
        at = pd.Index(texts).get_indexer(
            self.cmds["text"][held]
        )  # the distinct command each held-out row's text is, or -1
        score = np.full(len(texts), np.nan, self.score_masked.dtype)
        score[at[at >= 0]] = self.score_masked[held][at >= 0]
        new = np.isnan(score)
        if new.any():
            score[new] = scores(self.model_masked, self.hashed(texts[new]))
        return score[codes]

    def session_length(self) -> pd.DataFrame:
        """a trajectory's score after k commands is the mean log-odds of its first k (model (a))."""
        seq = self.sequences()
        seq = seq.loc[seq["split"].isin(["dev", "test", "eval_only"])].copy()
        seq["score"] = self.command_scores(seq["command"])
        by_trajectory = seq.groupby(["source", "trajectory_id"], sort=False)["score"]
        seq["k"] = by_trajectory.cumcount() + 1
        seq["n"] = by_trajectory.transform("size")
        seq["mean"] = by_trajectory.cumsum() / seq["k"]
        k_values = self.config["K"]

        starts = seq[seq["k"].eq(1) & seq["label"].eq(0) & seq["split"].isin(["dev", "test"])]
        print("human trajectories with at least k commands:")
        counts = {k: starts[starts["n"] >= k].groupby(["split", "source"]).size() for k in k_values}
        print(pd.DataFrame(counts).fillna(0).astype(int).to_string())

        curve = []
        for k in k_values:
            at = seq[seq["k"] == k]
            dev = at[at["split"] == "dev"]
            if dev["label"].nunique() < 2:
                continue
            t = self._thresholds(dev["label"], dev["mean"])
            subsets = held_subsets(at["split"], at["label"], False)
            subsets = {"test": subsets["test"], "eval_only": subsets["eval_only"]}
            if k <= FIXED:
                subsets[f"test, n>={FIXED}"] = subsets["test"] & (at["n"] >= FIXED)
            for name, m in subsets.items():
                if at.loc[m, "label"].nunique() < 2:
                    continue
                r = metrics(at.loc[m, "label"], at.loc[m, "mean"], t)
                curve.append(
                    {"k": k, "subset": name}
                    | {c: r[c] for c in ["n_human", "n_ai", "auroc", "macro_f1", "fpr@fpr"]}
                    | self._boot(at.loc[m, "label"], at.loc[m, "mean"], at.loc[m, "component"])
                )
        curve = pd.DataFrame(curve)
        curve.to_csv(self.out / "session_length.csv", index=False)
        if len(curve):
            import matplotlib.pyplot as plt

            plt.close(plots.session_length(curve, self.run_dir / "plots" / "session_length.png"))
            with pd.option_context("display.width", 250):
                print(
                    ci(curve)
                    .pivot(index="k", columns="subset", values=["n_human", "n_ai", "auroc", "macro_f1"])
                    .round(3)
                )
        return curve

    def top_features(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """top n-grams of a non-hashed refit (interpretation only) and the most confident TF-IDF test errors."""
        cmds, seed = self.cmds, self.seed
        train = cmds[cmds["split"] == "train"]
        ai_train = train[train["label"] == 1]
        sample = pd.concat(
            [train[train["label"] == 0], ai_train.sample(min(100_000, len(ai_train)), random_state=seed)]
        )
        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=tuple(self.config["NGRAMS"]),
            lowercase=False,
            sublinear_tf=True,
            min_df=5,
            dtype=np.float32,
        )
        lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
        lr.fit(vectorizer.fit_transform(sample["text"]), sample["label"])
        coef = pd.Series(lr.coef_[0], vectorizer.get_feature_names_out())
        top = {"human": coef.nsmallest(30), "ai": coef.nlargest(30)}
        features = pd.concat(top, names=["label", "ngram"]).rename("coef")
        features.to_csv(self.out / "top_features.csv")
        print(pd.DataFrame({c: [f"{n!r} {w:+.1f}" for n, w in top[c].items()] for c in top}).to_string())

        errors = []
        for unit in UNITS:
            scored = self.saved(unit, "tfidf")
            dev, test = scored[scored["split"] == "dev"], scored[scored["split"] == "test"]
            t = self._thresholds(dev["label"], dev["score"])
            worst = pd.concat(
                [
                    test[test["label"] == 0].nlargest(20, "score").assign(error="human as AI"),
                    test[test["label"] == 1].nsmallest(20, "score").assign(error="AI as human"),
                ]
            )
            errors.append(worst.assign(unit=unit, flagged=worst["score"] >= t["fpr"]))
        errors = pd.concat(errors)[["unit", "error", "source", "harness", "score", "flagged", "text"]]
        errors.to_csv(self.out / "errors.csv", index=False)
        shown = errors.assign(text=errors["text"].str.replace("\n", " ⏎ ").str.slice(0, 100)).round(3)
        print(shown.to_string(index=False, justify="left"))
        return features.reset_index(), errors


def adopt(run_dir: Path, record: str) -> None:
    """Record the audit tables found without a record as made from `record` (pipeline.UNKNOWN: views that are gone)."""
    out = Path(run_dir) / "audit"
    path = out / MADE_FROM
    made = json.loads(path.read_text()) if path.exists() else {}
    found = {s: record for s, table in SECTIONS.items() if s not in made and (out / table).exists()}
    if found:
        path.write_text(json.dumps(made | found, indent=2, sort_keys=True) + "\n")


def run(
    run_dir: Path,
    config: dict,
    data_dir: Path,
    sections: list[str] | None = None,
    force: bool = False,
    views_hash: str | None = None,
) -> None:
    Audit(run_dir, config, data_dir, views_hash).run(sections, force)
