"""Replication of Liu & Buford (2023), *Anomaly Detection of Command Shell Sessions based on DistilBERT*
(arXiv:2310.13247), on our shell data: what notebook 01 trained, as a pipeline driven by
configs/authorship/liu_buford.toml. Notebook 01 shows the results of a run dir.

The paper labels sessions by counting the distinct MITRE ATT&CK keywords of its Table 1 (0 = normal, 3 or more =
abnormal, else abstain), pretrains a cased WordPiece tokenizer and DistilBERT from scratch with MLM, then trains
logistic regression on frozen embeddings, full fine-tuning and SetFit on 16 to 2048 samples per class (5 runs each).
Deviations from the paper are listed in notebook 01.

Stages (STAGES), each skipping work whose output exists, so rerunning a run dir (`--run`) resumes it:

- data: trajectories -> windows of up to `window` commands -> keyword classes (`all_windows.parquet`, every window)
  -> a 90:10 group split of the labelled ones (`windows.parquet`; rebuilt and checked against the saved one)
- pretrain: the tokenizer (`tokenizer/`) and the MLM (`mlm/`, `mlm_log.csv`) on every window whose group is not in
  test (`pretrain_corpus.parquet`), with token-length checks in `summary.json`
- few_shot: for each samples-per-class `n` and seed, logistic regression on frozen mean-pooled embeddings, fine-tuning
  and SetFit on one balanced sample -> `preds/<method>_<n>_<seed>.parquet` and a row of `metrics.csv` (runs already
  in metrics.csv are skipped, so seeds and sizes can be added to a finished run)
- sanity: the length-only baseline on the same samples (`length_metrics.csv`, CPU, always redone)
"""

import json
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from rogue_authorship import config as configs

STAGES = ["data", "pretrain", "few_shot", "sanity"]
RUNS = configs.ROOT / "runs" / "replication"
DATA = configs.ROOT / "data"
SMOKE = configs.CONFIGS / "liu_buford_smoke.toml"
# dotted key -> config.json key, in the order notebook 01 wrote them
FLAT = {
    "seed": "SEED",
    "data.smoke": "SMOKE",
    "data.smoke_frac": "SMOKE_FRAC",
    "data.window": "WINDOW",
    "data.min_commands": "MIN_COMMANDS",
    "data.max_cmd_chars": "MAX_CMD_CHARS",
    "data.max_window_chars": "MAX_WINDOW_CHARS",
    "data.test_frac": "TEST_FRAC",
    "data.test_cap": "TEST_CAP",
    "encoder.vocab_size": "VOCAB_SIZE",
    "encoder.max_len": "MAX_LEN",
    "encoder.base_model": "BASE_MODEL",
    "pretrain.eval_frac": "PRETRAIN_EVAL_FRAC",
    "pretrain.epochs": "PRETRAIN_EPOCHS",
    "pretrain.batch_size": "PRETRAIN_BATCH_SIZE",
    "pretrain.lr": "PRETRAIN_LR",
    "few_shot.samples_per_class": "SAMPLES_PER_CLASS",
    "few_shot.seeds": "SEEDS",
}
NOT_FLAT = {"data.eval_only", "data.baseline"}  # notebook 01 hard-coded these lists
NULLABLE = {"encoder.base_model"}
RESUMABLE = {"few_shot.samples_per_class", "few_shot.seeds"}  # may change when a run is resumed (notebook 01 too)
VIEW_COLUMNS = ["id", "text", "label", "n_keywords", "group", "split", "source", "model", "harness", "author"]
VIEW_COLUMNS += ["n_commands"]
CLASSES = ["normal", "abnormal", "abstain"]
METHODS = ["logreg", "finetune", "setfit"]

# Table 1 of the paper: MITRE ATT&CK techniques -> Linux keywords (68 distinct)
TECHNIQUES = {
    "T1018 Remote System Discovery": ["arp", "ping", "ip", "hosts"],
    "T1033 System Owner/User Discovery": ["whoami", "who", "w", "users", "USER"],
    "T1049 System Network Connections Discovery": ["netstat", "lsof", "who", "w"],
    "T1016 System Network Configuration Discovery": [
        "arp",
        "ipconfig",
        "ifconfig",
        "nbtstat",
        "netstat",
        "route",
        "ping",
        "ip",
    ],
    "T1082 System Information Discovery": [
        "df",
        "uname",
        "hostname",
        "env",
        "lspci",
        "lscpu",
        "lsmod",
        "dmidecode",
        "systeminfo",
    ],
    "T1087 Account Discovery": ["id", "groups", "lastlog", "ldapsearch"],
    "T1069 Permission Groups Discovery": ["groups", "id", "ldapsearch"],
    "T1040 Network Sniffing": ["tcpdump", "tshark"],
    "T1574.006 Dynamic Linker Hijacking": ["ld.so.preload", "LD_PRELOAD"],
    "T1547.006 Kernel Modules and Extensions": ["modprobe", "insmod", "lsmod", "rmmod", "modinfo"],
    "T1136 Create Account": ["useradd", "adduser"],
    "T1053.003 Cron": ["crontab", "cron"],
    "T1489 Service Stop": ["kill", "pkill"],
    "T1562.001 Disable or Modify Tools": ["systemctl"],
    "T1105 Ingress Tool Transfer": ["curl", "scp", "sftp", "tftp", "rsync", "finger", "wget"],
    "T1222.002 Linux File Permissions Modification": ["chown", "chmod", "chgrp", "chattr"],
    "T1003.008 /etc/passwd and /etc/shadow": ["passwd", "shadow"],
    "T1070.003 Clear Command History": [".bash_history", "HISTFILE", "HISTFILESIZE"],
    "T1548.003 Sudo and Sudo Caching": ["sudo", "sudoers"],
    "T1546.004 Unix Shell Configuration Modification": [
        "profile",
        "profile.d",
        ".profile",
        ".bash_profile",
        ".bash_login",
        ".bashrc",
        ".bash_logout",
    ],
}
KEYWORDS = sorted({k for words in TECHNIQUES.values() for k in words})
# whole words, case-sensitive: a keyword is a maximal run of these characters (no letter, digit, `_`, `.` or `-`
# directly before or after it)
WORD_RE = re.compile(r"[A-Za-z0-9_.\-]+")
KEYWORD_SET = frozenset(KEYWORDS)

# Table 2 of the paper (class counts) and Table 3: (precision, recall, F1) by samples per class, mean of 5 runs
PAPER_TABLE2 = {"normal": 790_363, "abnormal": 28_413, "abstain": 335_322}
PAPER_RATE = 28_413 / (790_363 + 28_413)  # abnormal share of labelled sessions
PAPER_TABLE3 = {
    "logreg": {
        16: (0.1464, 0.7860, 0.2454),
        32: (0.1625, 0.8248, 0.2711),
        64: (0.1713, 0.8754, 0.2862),
        128: (0.1922, 0.8849, 0.3155),
        256: (0.2070, 0.8890, 0.3356),
        512: (0.2308, 0.9027, 0.3676),
        1024: (0.2631, 0.9188, 0.4090),
        2048: (0.2944, 0.9267, 0.4467),
    },
    "finetune": {
        16: (0.1632, 0.5578, 0.2513),
        32: (0.1995, 0.6977, 0.3036),
        64: (0.1625, 0.8418, 0.2716),
        128: (0.1703, 0.9098, 0.2864),
        256: (0.3230, 0.9663, 0.4840),
        512: (0.4900, 0.9774, 0.6524),
        1024: (0.6483, 0.9854, 0.7819),
        2048: (0.7534, 0.9899, 0.8555),
    },
    "setfit": {
        16: (0.1569, 0.8287, 0.2622),
        32: (0.2059, 0.8930, 0.3331),
        64: (0.2712, 0.9484, 0.4210),
        128: (0.3909, 0.9758, 0.5563),
        256: (0.4819, 0.9850, 0.6459),
        512: (0.5845, 0.9866, 0.7337),
        1024: (0.7134, 0.9900, 0.8290),
        2048: (0.7934, 0.9894, 0.8802),
    },
}


# ----- config
def validate(config: dict) -> dict:
    """Every FLAT and NOT_FLAT key present (NULLABLE ones may be "none"), and no others."""
    listed = {*FLAT, *NOT_FLAT}
    sections = {key.split(".")[0] for key in listed if "." in key}
    unknown = sorted(set(config) - set(configs.TOP) - sections)
    if unknown:
        raise configs.ConfigError(f"unknown sections {', '.join(unknown)} for pipeline liu_buford")
    extra = sorted(f"{s}.{k}" for s in sections & set(config) for k in config[s] if f"{s}.{k}" not in listed)
    if extra:
        raise configs.ConfigError(f"unknown keys {', '.join(extra)}")
    missing = sorted(k for k in listed if k not in NULLABLE and configs._get(config, k, None) is None)
    if missing:
        raise configs.ConfigError(f"config lacks {', '.join(missing)}")
    return config


def flat(config: dict) -> dict:
    """notebook 01's config.json keys (without sources and git_commit, which the data stage adds)."""
    out = {name: configs._null(configs._get(config, key, None)) for key, name in FLAT.items()}
    return out | {
        "NAME": config["name"],
        "EVAL_ONLY": config["data"]["eval_only"],
        "BASELINE": config["data"]["baseline"],
    }


def truncate(text: str, n: int) -> str:
    """text cut to at most n characters, back to the last whitespace, so no partial word (`who` of `whoami`) stays."""
    if len(text) <= n:
        return text
    head = text[: n + 1]
    if head and not head[-1].isspace():  # the cut is inside a word: drop it
        head = head[: -len(head.rsplit(None, 1)[-1])]
    return head.rstrip()


def keywords_in(text: str) -> list[str]:
    """The distinct Table 1 keywords in text."""
    return sorted(KEYWORD_SET.intersection(WORD_RE.findall(text)))


# ----- data
# DuckDB's defaults are 80% of RAM and every core. Past the limit it spills to its temp directory, but its sort of
# the full tables ran out of memory below about 1.2 GB per thread, so more threads need a higher limit
DUCKDB = {"memory_limit": "2GB", "threads": 1}
BATCH = 100_000  # commands the data stage holds in pandas at a time


def source_use(c: dict) -> dict[str, str]:
    from rogue_data.source import all_ids

    return {s: "eval_only" if s in c["EVAL_ONLY"] else "baseline" if s in c["BASELINE"] else "train" for s in all_ids()}


def frames(result, size: int):
    """A DuckDB result as pandas frames of up to `size` rows; the first is empty, so no rows still give the columns."""
    reader = result.to_arrow_reader(size)
    yield reader.schema.empty_table().to_pandas()
    for batch in reader:
        yield batch.to_pandas()


def task_titles(tasks: pd.DataFrame) -> pd.DataFrame:
    title = tasks["task"].str.strip().str.split("\n").str[0].str.strip("# ").str.lower()
    return pd.DataFrame({"task_hash": tasks["task_hash"], "title": title})


def open_rows(c: dict, data_dir: Path, temp_dir: Path | None = None):
    """A DuckDB connection with the view `rows`: the commands of every built `use=train` source (not EVAL_ONLY or
    BASELINE) without benchmark canaries (views.read_raw's filters: `extra.canary`, views.CANARY), unexecuted
    keystrokes marked `not_entered`, with nemotron skill tasks grouped by task title; and the table of sources found.
    Refuses a config that would train on a source with a publisher use_restriction (views.check_restrictions), as
    the authorship pipeline does."""
    import duckdb

    from rogue_authorship import views

    print("restricted sources:", views.check_restrictions(c))
    use = source_use(c)
    files = sorted((data_dir / "processed").glob("*.parquet")) + sorted((data_dir / "local").glob("*.parquet"))
    sources = pd.DataFrame({"source": [f.stem for f in files], "dir": [f.parent.name for f in files]})
    sources["path"] = [str(f) for f in files]
    sources["use"] = sources["source"].map(use)
    sources["kept"] = sources["use"] == "train"
    not_built = sorted(s for s, u in use.items() if u == "train" and s not in set(sources["source"]))
    print("train sources with no built file here (skipped):", not_built)

    db = duckdb.connect(config=DUCKDB | ({"temp_directory": str(temp_dir)} if temp_dir else {}))
    db.read_parquet(sources.loc[sources["kept"], "path"].tolist(), union_by_name=True).create_view("raw")
    db.execute("set variable canary = $1", [views.CANARY])
    db.execute(
        """
        create temp view tagged as
        select *, coalesce(json_extract_string(extra, '$.entered'), '') = 'false' as not_entered,
               source = 'nemotron_terminal_corpus' and starts_with("group", 'skill_based_') as skill,
               case when task is not null then hash(task) end as task_hash
        from raw
        where coalesce(json_extract_string(extra, '$.canary'), '') != 'true'
        """
    )
    db.execute(
        "create temp view commands as select * from tagged where not regexp_matches(command, getvariable('canary'))"
    )
    # the task text repeats on every row of a trajectory (GBs over nemotron's rows): titles of the distinct ones only,
    # which the rows find by the hash of their task, so that the texts are not kept for the join. Not filtered by the
    # canary regex, a pass over every command: the rows it drops can only add titles, and the stage keeps only rows
    # that ran, whose own task's title is there either way
    query = "select distinct task, task_hash from tagged where skill and not not_entered and task is not null"
    titles = pd.concat([task_titles(tasks) for tasks in frames(db.execute(query), 10_000)], ignore_index=True)
    assert titles["task_hash"].is_unique, "two task texts with one hash"
    db.register("titles", titles)
    db.execute(
        """
        create temp view rows as
        select r.source, r.trajectory_id, r.step, r.command, r.author, r.model, r.harness,
               case when r.skill then 'nemotron_skill:' || t.title else r."group" end as "group", r.not_entered
        from commands r left join titles t on r.task_hash = t.task_hash
        """
    )
    print(f"nemotron skill tasks: {titles['title'].nunique():,} titles")
    return db, sources.drop(columns="path")


def load_rows(c: dict, data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every command of open_rows' `rows` that ran, in one frame (the data stage streams them: stream_windows), and
    the table of sources found."""
    db, sources = open_rows(c, data_dir)
    rows = db.execute("select * from rows order by source, trajectory_id, step").df()
    print(f"dropping {rows['not_entered'].sum():,} keystroke rows that never ran")
    rows = rows[~rows["not_entered"]].drop(columns="not_entered")
    assert rows["source"].map(source_use(c)).eq("train").all()
    print(f"{len(rows):,} commands")
    return rows, sources


def make_windows(rows: pd.DataFrame, c: dict) -> pd.DataFrame:
    """Every window of up to WINDOW commands (trajectories with at least MIN_COMMANDS; SMOKE_FRAC of them per source in
    smoke mode), normalized, truncated, with its keywords and class (normal, abnormal, abstain)."""
    rows = rows.sort_values(["trajectory_id", "step"]).reset_index(drop=True)
    assert rows.groupby("trajectory_id")["source"].nunique().max() == 1, "trajectory ids must be unique across sources"
    n_commands = rows.groupby("trajectory_id")["command"].transform("size")
    print(f"dropping {rows.loc[n_commands < c['MIN_COMMANDS'], 'trajectory_id'].nunique():,} short trajectories")
    rows = rows[n_commands >= c["MIN_COMMANDS"]]
    if c["SMOKE"]:
        trajectories = rows[["source", "trajectory_id"]].drop_duplicates()
        keep = trajectories.groupby("source").sample(frac=c["SMOKE_FRAC"], random_state=c["SEED"])["trajectory_id"]
        rows = rows[rows["trajectory_id"].isin(keep)]
    print(f"keeping {rows['trajectory_id'].nunique():,} trajectories, {len(rows):,} commands")
    windows = trajectory_windows(rows, c)
    print(f"{len(windows):,} windows:", windows["class"].value_counts().to_dict())
    return windows


def trajectory_windows(rows: pd.DataFrame, c: dict) -> pd.DataFrame:
    """make_windows' windows of whole trajectories whose rows are in step order."""
    rows = rows.copy()
    rows["command"] = (
        rows["command"]
        .str.strip()
        .str.replace(r"\d+", "0", regex=True)
        .map(lambda command: truncate(command, c["MAX_CMD_CHARS"]))
    )
    rows["window"] = rows.groupby("trajectory_id").cumcount() // c["WINDOW"]

    authors = rows.groupby("trajectory_id")["author"].unique()
    trajectory_author = authors.map(lambda a: a[0] if len(a) == 1 else "mixed")
    windows = (
        rows.groupby(["trajectory_id", "window"])
        .agg(
            text=("command", "\n".join),
            n_commands=("command", "size"),
            source=("source", "first"),
            model=("model", "first"),
            harness=("harness", "first"),
            group=("group", "first"),
        )
        .reset_index()
    )
    windows["truncated"] = windows["text"].str.len() > c["MAX_WINDOW_CHARS"]
    windows["text"] = windows["text"].map(lambda t: truncate(t, c["MAX_WINDOW_CHARS"]))
    windows["group"] = windows["group"].fillna(windows["trajectory_id"])
    windows["group"] = windows["group"].str.lower().str.replace("/", "__")
    windows["author"] = windows["trajectory_id"].map(trajectory_author)
    windows["id"] = windows["trajectory_id"] + ":" + windows["window"].astype(str)
    windows["n_chars"] = windows["text"].str.len()
    windows["keywords"] = windows["text"].map(keywords_in)
    windows["n_keywords"] = windows["keywords"].str.len()
    windows["class"] = np.select(
        [windows["n_keywords"] == 0, windows["n_keywords"] >= 3], ["normal", "abnormal"], default="abstain"
    )
    return windows


def whole_trajectories(batches):
    """Frames of whole trajectories from frames of rows in trajectory order: the last trajectory of a frame, which
    the next one may continue, goes into the next frame."""
    held = next(batches)
    for batch in batches:
        rows = pd.concat([held, batch], ignore_index=True)
        last = rows["trajectory_id"].isin(rows["trajectory_id"].tail(1))
        if not last.all():
            yield rows[~last]
        held = rows[last]
    yield held


def stream_windows(db, c: dict) -> pd.DataFrame:
    """make_windows on the commands of open_rows' connection without holding them all: DuckDB counts each
    trajectory's commands and sorts those of the trajectories kept, pandas gets them BATCH at a time."""
    db.execute(
        """
        create temp table trajectories as
        select source, trajectory_id, count(*) filter (where not not_entered) as n_commands,
               count(*) filter (where not_entered) as not_entered,
               count(model) as model, count(harness) as harness, count("group") as "group"
        from commands group by source, trajectory_id
        """
    )
    totals = 'select sum(not_entered), sum(n_commands), sum(model), sum(harness), sum("group") from trajectories'
    not_entered, n_commands, *valued = db.execute(totals).fetchone()
    print(f"dropping {not_entered or 0:,} keystroke rows that never ran")
    print(f"{n_commands or 0:,} commands")
    query = "select source, trajectory_id, n_commands from trajectories where n_commands > 0 order by trajectory_id"
    trajectories = db.execute(query).df()
    assert trajectories["source"].map(source_use(c)).eq("train").all()
    assert trajectories["trajectory_id"].is_unique, "trajectory ids must be unique across sources"
    short = trajectories["n_commands"] < c["MIN_COMMANDS"]
    print(f"dropping {short.sum():,} short trajectories")
    trajectories = trajectories[~short]
    if c["SMOKE"]:  # make_windows' sample: the same trajectories in the same order
        trajectories = trajectories.groupby("source").sample(frac=c["SMOKE_FRAC"], random_state=c["SEED"])
    print(f"keeping {len(trajectories):,} trajectories, {trajectories['n_commands'].sum():,} commands")
    db.register("kept", trajectories[["trajectory_id"]])
    query = """
    select source, trajectory_id, command, author, model, harness, "group" from rows
    where not not_entered and trajectory_id in (select trajectory_id from kept)
    order by trajectory_id, step
    """
    batches = whole_trajectories(frames(db.execute(query), BATCH))
    windows = pd.concat([trajectory_windows(rows, c) for rows in batches], ignore_index=True)
    for column, n in zip(["model", "harness", "group"], valued, strict=True):
        if not n:  # no row at all has one: DuckDB then gives load_rows an `object` column, which make_windows keeps
            windows[column] = windows[column].astype(object).where(windows[column].notna(), None)
    print(f"{len(windows):,} windows:", windows["class"].value_counts().to_dict())
    return windows


def split(windows: pd.DataFrame, c: dict) -> tuple[pd.DataFrame, set, dict]:
    """The labelled windows split 90:10 by group (test deduplicated against train and capped at TEST_CAP, at its
    natural class ratio), every group the splitter put in test, and counts of what was dropped."""
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    labelled = windows[windows["class"] != "abstain"].reset_index(drop=True)
    labelled["label"] = (labelled["class"] == "abnormal").astype(int)
    assert labelled["label"].nunique() == 2, "need both classes; raise smoke_frac"
    splitter = GroupShuffleSplit(n_splits=1, test_size=c["TEST_FRAC"], random_state=c["SEED"])
    _, test_idx = next(splitter.split(labelled, groups=labelled["group"]))
    labelled["split"] = "train"
    labelled.loc[test_idx, "split"] = "test"
    held_out_groups = set(labelled.loc[test_idx, "group"])

    # isin converts its argument value by value: give it the small side (test texts, then the train texts among them)
    in_test = labelled["split"] == "test"
    train_texts = labelled.loc[~in_test, "text"]
    in_both = train_texts[train_texts.isin(labelled.loc[in_test, "text"])]
    duplicate = in_test & labelled["text"].isin(in_both)
    labelled = labelled[~duplicate].reset_index(drop=True)
    test = labelled[labelled["split"] == "test"]
    over_cap = 0
    if len(test) > c["TEST_CAP"]:
        keep, _ = train_test_split(test.index, train_size=c["TEST_CAP"], stratify=test["label"], random_state=c["SEED"])
        dropped = test.index.difference(keep)
        over_cap = len(dropped)
        labelled = labelled.drop(index=dropped).reset_index(drop=True)
    train_groups = set(labelled.loc[labelled["split"] == "train", "group"])
    test_groups = set(labelled.loc[labelled["split"] == "test", "group"])
    assert not train_groups & test_groups, "a group is in both splits"
    counts = {"test_duplicates_dropped": int(duplicate.sum()), "test_over_cap_dropped": over_cap}
    print(f"dropped {counts}; groups: {len(train_groups):,} train, {len(test_groups):,} test")
    return labelled, held_out_groups, counts


# ----- the run
class Replication:
    """One run dir of the replication; see the module docstring for the stages."""

    def __init__(self, config: dict, run_dir: Path, data_dir: Path = DATA) -> None:
        self.config, self.run_dir, self.data_dir = config, Path(run_dir), Path(data_dir)
        self.c = flat(config)

    @property
    def summary_path(self) -> Path:
        return self.run_dir / "summary.json"

    def note(self, **values) -> None:
        """Add values to summary.json (counts and checks the notebook shows)."""
        old = json.loads(self.summary_path.read_text()) if self.summary_path.exists() else {}
        self.summary_path.write_text(json.dumps(old | values, indent=2) + "\n")

    def setup(self) -> None:
        resolved = self.run_dir / "config.resolved.toml"
        if resolved.exists():
            import tomllib

            old = tomllib.loads(resolved.read_text())
            differ = [k for k in configs.differences(old, configs.normalized(self.config)) if k not in RESUMABLE]
            if differ:
                raise configs.ConfigError(f"the config differs from the one {self.run_dir} was run with: {differ}")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        configs.write_resolved(self.run_dir, self.config)
        path = self.run_dir / "config.json"
        if path.exists():  # the resumable keys now, so a stage run without the data stage sees them too
            saved = json.loads(path.read_text())
            path.write_text(
                json.dumps(saved | {k: self.c[k] for k in ["SEEDS", "SAMPLES_PER_CLASS", "NAME"]}, indent=2)
            )

    def write_config(self, sources: list[str]) -> None:
        """config.json as notebook 01 wrote it (git_commit lists every commit that ran here), plus the data hashes."""
        from rogue_authorship import views
        from rogue_authorship.pipeline import git

        path = self.run_dir / "config.json"
        saved = json.loads(path.read_text()) if path.exists() else {}
        commits = saved.get("git_commit", [])
        commit = git("rev-parse", "HEAD")
        out = self.c | {"sources": sources}
        out["git_commit"] = commits if commit in commits else [*commits, commit]
        out["data_sha256"] = views.data_sha256({"BASELINE": self.c["BASELINE"], "sources": sources}, self.data_dir)
        for key in sorted((saved.keys() | out.keys()) - {"SEEDS", "SAMPLES_PER_CLASS", "git_commit", "NAME"}):
            if key in saved and saved[key] != out.get(key):
                raise configs.ConfigError(f"{key} differs from the run being resumed")
        path.write_text(json.dumps(out, indent=2))

    # ----- stages
    def data(self) -> None:
        db, sources = open_rows(self.c, self.data_dir, self.run_dir / "duckdb_tmp")
        self.write_config(sources.loc[sources["kept"], "source"].tolist())
        with db:
            windows = stream_windows(db, self.c)
        labelled, held_out_groups, counts = split(windows, self.c)
        path = self.run_dir / "windows.parquet"
        if path.exists():
            saved = pd.read_parquet(path, columns=["id", "split", "label"])
            pd.testing.assert_frame_equal(saved, labelled[["id", "split", "label"]], obj="split vs. the saved windows")
        labelled[VIEW_COLUMNS].to_parquet(path, index=False)
        windows["split"] = windows["id"].map(labelled.set_index("id")["split"]).fillna("unlabelled")
        windows["held_out_group"] = windows["group"].isin(held_out_groups)
        windows.to_parquet(self.run_dir / "all_windows.parquet", index=False)
        corpus = windows[~windows["held_out_group"]].reset_index(drop=True)
        assert not corpus["text"].isin(labelled.loc[labelled["split"] == "test", "text"]).any(), "test text in corpus"
        corpus[["text", "group", "class"]].to_parquet(self.run_dir / "pretrain_corpus.parquet", index=False)
        self.note(**counts, pretrain_corpus=len(corpus))
        print(f"wrote {len(labelled):,} labelled windows; pretraining corpus {len(corpus):,} windows")

    def tokenizer(self):
        from rogue_authorship.models.hf_classifier import tokenizer_for

        return tokenizer_for(self.c, self.run_dir)  # hub tokenizer, saved tokenizer/, or WordPiece on the corpus

    def model_dir(self) -> str:
        return self.c["BASE_MODEL"] or str(self.run_dir / "mlm")

    def pretrain(self) -> None:
        import torch

        tokenizer = self.tokenizer()
        print(f"vocabulary: {len(tokenizer):,} tokens")
        self.check_lengths(tokenizer)
        mlm_dir = self.run_dir / "mlm"
        if self.c["BASE_MODEL"] is not None or mlm_dir.exists():
            print("model:", self.model_dir())
            return
        from datasets import Dataset, disable_progress_bars
        from sklearn.model_selection import GroupShuffleSplit
        from transformers import (
            DataCollatorForLanguageModeling,
            DistilBertConfig,
            DistilBertForMaskedLM,
            Trainer,
            TrainingArguments,
        )
        from transformers.trainer_utils import get_last_checkpoint

        disable_progress_bars()
        c = self.c
        corpus = pd.read_parquet(self.run_dir / "pretrain_corpus.parquet")

        def tokenize(batch):
            return tokenizer(batch["text"], truncation=True, max_length=c["MAX_LEN"])

        eval_splitter = GroupShuffleSplit(n_splits=1, test_size=c["PRETRAIN_EVAL_FRAC"], random_state=c["SEED"])
        fit_idx, eval_idx = next(eval_splitter.split(corpus, groups=corpus["group"]))
        fit_texts = corpus["text"].iloc[fit_idx]
        eval_texts = corpus["text"].iloc[eval_idx]
        eval_texts = eval_texts[~eval_texts.isin(fit_texts[fit_texts.isin(eval_texts)])]
        mlm_train = Dataset.from_dict({"text": fit_texts.tolist()}).map(tokenize, batched=True, remove_columns=["text"])
        mlm_eval = Dataset.from_dict({"text": eval_texts.tolist()}).map(tokenize, batched=True, remove_columns=["text"])
        self.note(mlm_train=len(mlm_train), mlm_eval=len(mlm_eval), mlm_eval_dropped=len(eval_idx) - len(eval_texts))
        print(f"MLM windows: {len(mlm_train):,} train, {len(mlm_eval):,} eval")

        torch.manual_seed(c["SEED"])  # the model's init
        model = DistilBertForMaskedLM(DistilBertConfig(vocab_size=len(tokenizer), pad_token_id=tokenizer.pad_token_id))
        checkpoints = self.run_dir / "mlm_checkpoints"
        args = TrainingArguments(
            output_dir=str(checkpoints),
            num_train_epochs=c["PRETRAIN_EPOCHS"],
            per_device_train_batch_size=c["PRETRAIN_BATCH_SIZE"],
            per_device_eval_batch_size=c["PRETRAIN_BATCH_SIZE"],
            learning_rate=c["PRETRAIN_LR"],
            warmup_steps=0.05,
            weight_decay=0.01,
            logging_steps=0.01,
            eval_strategy="steps",
            eval_steps=0.05,
            save_strategy="epoch",
            save_total_limit=1,
            bf16=True,
            report_to="none",
            seed=c["SEED"],
            disable_tqdm=True,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=mlm_train,
            eval_dataset=mlm_eval,
            data_collator=DataCollatorForLanguageModeling(tokenizer, mlm_probability=0.15),
        )
        last = get_last_checkpoint(str(checkpoints)) if checkpoints.exists() else None
        result = trainer.train(resume_from_checkpoint=last)
        final_eval = trainer.evaluate()
        print(
            f"{result.global_step:,} steps in {result.metrics['train_runtime'] / 60:.1f} min; "
            f"final eval loss {final_eval['eval_loss']:.3f}"
        )
        trainer.save_model(str(mlm_dir))
        tokenizer.save_pretrained(mlm_dir)
        pd.DataFrame(trainer.state.log_history).to_csv(self.run_dir / "mlm_log.csv", index=False)

    def check_lengths(self, tokenizer, batch: int = 4096) -> None:
        """Token lengths of every window (`n_tokens` in all_windows.parquet), and an upper bound on the abnormal
        labels that truncation to MAX_LEN tokens could change (summary.json)."""
        path = self.run_dir / "all_windows.parquet"
        windows = pd.read_parquet(path)
        max_len = self.c["MAX_LEN"]
        texts, abnormal = windows["text"].tolist(), (windows["class"] == "abnormal").to_numpy()
        n_tokens, flipped = [], 0
        for start in range(0, len(texts), batch):  # in batches: every window's ids and offsets at once take tens of GB
            encoded = tokenizer(texts[start : start + batch], return_offsets_mapping=False)
            lengths = [len(ids) for ids in encoded["input_ids"]]
            cut = [start + j for j in np.flatnonzero(abnormal[start : start + batch] & (np.array(lengths) > max_len))]
            if cut:  # offsets only for these: unpadded, a text gets the same ones alone as in the whole batch
                offsets = tokenizer([texts[i] for i in cut], return_offsets_mapping=True)["offset_mapping"]
                for i, spans in zip(cut, offsets, strict=True):
                    seen_end = spans[max_len - 2][1]  # end of the last text token the model sees
                    flipped += len(keywords_in(truncate(texts[i], seen_end))) < 3
            n_tokens += lengths
        n_tokens = pd.Series(n_tokens)
        windows["n_tokens"] = n_tokens.to_numpy()
        windows.to_parquet(path, index=False)
        over = float((n_tokens > max_len).mean())
        self.note(over_max_len=over, abnormal=int(abnormal.sum()), abnormal_flipped_at_most=int(flipped))
        print(f"windows longer than {max_len} tokens: {over:.1%}; abnormal labels changed: at most {flipped:,}")

    def few_shot(self) -> None:
        """The grid, smallest n first; runs already in metrics.csv are skipped."""
        import torch
        import transformers
        from transformers import set_seed

        transformers.logging.set_verbosity_error()
        c = self.c
        labelled = pd.read_parquet(self.run_dir / "windows.parquet")
        train_pool = labelled[labelled["split"] == "train"]
        test_set = labelled[labelled["split"] == "test"]
        class_sizes = train_pool["label"].value_counts()
        print("train windows per class:", class_sizes.to_dict(), "test:", test_set["label"].value_counts().to_dict())
        metrics_path, preds_dir = self.run_dir / "metrics.csv", self.run_dir / "preds"
        preds_dir.mkdir(exist_ok=True)
        done = set()
        if metrics_path.exists():
            done = set(pd.read_csv(metrics_path)[["method", "n", "seed"]].itertuples(index=False, name=None))
        methods = FewShot(c, self.run_dir, self.tokenizer(), self.model_dir(), labelled, test_set)
        for n in c["SAMPLES_PER_CLASS"]:
            if class_sizes.min() < n:
                print(f"skipping n={n}: the smaller class has only {class_sizes.min()} train windows")
                continue
            for seed in c["SEEDS"]:
                sample = few_shot_sample(train_pool, n, seed)
                for method in METHODS:
                    if (method, n, seed) in done:
                        continue
                    set_seed(seed)
                    y_score, seconds = getattr(methods, method)(sample, seed)
                    row = save_run(metrics_path, preds_dir, test_set, method, n, seed, y_score, seconds)
                    print(f"{method:8} n={n:<5} seed={seed}  F1 {row['f1']:.3f}  train {seconds:.0f}s", flush=True)
                    torch.cuda.empty_cache()

    def sanity(self) -> None:
        """The length-only baseline: logistic regression on log characters and commands, on the same samples."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import precision_recall_fscore_support
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        labelled = pd.read_parquet(self.run_dir / "windows.parquet")
        train_pool = labelled[labelled["split"] == "train"]
        test_set = labelled[labelled["split"] == "test"]
        metrics = pd.read_csv(self.run_dir / "metrics.csv")
        rows = []
        for n, seed in sorted(set(metrics[["n", "seed"]].itertuples(index=False, name=None))):
            sample = few_shot_sample(train_pool, n, seed)
            clf = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed))
            clf.fit(length_features(sample), sample["label"])
            y_score = clf.predict_proba(length_features(test_set))[:, 1]
            precision, recall, f1, _ = precision_recall_fscore_support(
                test_set["label"], y_score >= 0.5, average="binary", pos_label=1, zero_division=0
            )
            rows.append(
                {"method": "length", "n": n, "seed": seed, "precision": precision, "recall": recall, "f1": f1}
                | {"auroc": auroc(test_set["label"], y_score)}
            )
        pd.DataFrame(rows).to_csv(self.run_dir / "length_metrics.csv", index=False)
        print(f"length baseline: {len(rows)} runs")

    def run(self, stages: list[str] | None = None) -> Path:
        from rogue_authorship.pipeline import seed_everything, write_meta

        unknown = sorted(set(stages or []) - set(STAGES))
        if unknown:
            raise ValueError(f"unknown stages {', '.join(unknown)}; known: {', '.join(STAGES)}")
        self.setup()
        session = {"started": now(), "argv": sys.argv[1:], "stages": stages or STAGES}
        print(f"run dir: {self.run_dir} | seed {self.config['seed']}", flush=True)
        try:
            for stage in [s for s in STAGES if stages is None or s in stages]:
                print(f"===== {stage}", flush=True)
                seed_everything(self.config["seed"])
                getattr(self, stage)()
            session["status"] = "done"
        except BaseException as error:
            session["status"] = f"failed: {type(error).__name__}"
            raise
        finally:
            session["finished"] = now()
            if (self.run_dir / "config.json").exists():
                flat_saved = json.loads((self.run_dir / "config.json").read_text())
                write_meta(self.run_dir, flat_saved, session, kind="liu_buford", split_hash=split_hash(self.run_dir))
        print(f"run dir: {self.run_dir}")
        return self.run_dir


class FewShot:
    """The paper's three supervised methods; each trains on a balanced sample, returns (test P(abnormal), seconds)."""

    def __init__(self, c: dict, run_dir: Path, tokenizer, model_dir: str, labelled: pd.DataFrame, test_set) -> None:
        self.c, self.run_dir, self.tokenizer, self.model_dir = c, run_dir, tokenizer, model_dir
        self.labelled, self.test_set = labelled, test_set
        self._embeddings = None

    def tokenize(self, batch):
        return self.tokenizer(batch["text"], truncation=True, max_length=self.c["MAX_LEN"])

    @property
    def embeddings(self) -> np.ndarray:
        """Mean-pooled last hidden states (padding excluded) of every labelled window; row i is labelled's row i."""
        if self._embeddings is None:
            import torch
            from transformers import AutoModel

            device = "cuda" if torch.cuda.is_available() else "cpu"
            encoder = AutoModel.from_pretrained(self.model_dir).to(device).eval()
            texts, vectors = self.labelled["text"].tolist(), []
            start = time.perf_counter()
            with torch.no_grad():
                for i in range(0, len(texts), 128):
                    batch = self.tokenizer(
                        texts[i : i + 128],
                        padding=True,
                        truncation=True,
                        max_length=self.c["MAX_LEN"],
                        return_tensors="pt",
                    ).to(encoder.device)
                    hidden = encoder(**batch).last_hidden_state
                    mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    vectors.append(((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy())
            self._embeddings = np.concatenate(vectors)
            print(f"embeddings {self._embeddings.shape} in {time.perf_counter() - start:.0f}s")
        return self._embeddings

    def logreg(self, sample: pd.DataFrame, seed: int) -> tuple[np.ndarray, float]:
        """Logistic regression on the frozen embeddings (scikit-learn defaults, max_iter 1000)."""
        from sklearn.linear_model import LogisticRegression

        embeddings = self.embeddings
        start = time.perf_counter()
        clf = LogisticRegression(max_iter=1000, random_state=seed).fit(embeddings[sample.index], sample["label"])
        seconds = time.perf_counter() - start
        return clf.predict_proba(embeddings[self.test_set.index])[:, 1], seconds

    def finetune(self, sample: pd.DataFrame, seed: int) -> tuple[np.ndarray, float]:
        """Full fine-tuning with the paper's lr 1e-5 and 5 epochs, batch size 16, bf16, no checkpoints."""
        import torch
        from datasets import Dataset
        from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer, TrainingArguments

        model = AutoModelForSequenceClassification.from_pretrained(self.model_dir, num_labels=2)
        train_ds = Dataset.from_dict({"text": sample["text"].tolist(), "label": sample["label"].tolist()})
        test_ds = Dataset.from_dict({"text": self.test_set["text"].tolist()})
        args = TrainingArguments(
            output_dir=str(self.run_dir / "tmp"),
            learning_rate=1e-5,
            num_train_epochs=5,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=128,
            save_strategy="no",
            logging_strategy="no",
            bf16=True,
            report_to="none",
            seed=seed,
            disable_tqdm=True,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_ds.map(self.tokenize, batched=True, remove_columns=["text"]),
            data_collator=DataCollatorWithPadding(self.tokenizer),
        )
        start = time.perf_counter()
        trainer.train()
        seconds = time.perf_counter() - start
        test = test_ds.map(self.tokenize, batched=True, remove_columns=["text"])
        logits = torch.tensor(trainer.predict(test).predictions, dtype=torch.float32)
        return torch.softmax(logits, dim=-1)[:, 1].numpy(), seconds

    def setfit(self, sample: pd.DataFrame, seed: int) -> tuple[np.ndarray, float]:
        """SetFit with the paper's settings: batch 16, body lr 1e-5, 20 pair iterations, 1 epoch (fp32)."""
        import setfit.logging
        from datasets import Dataset
        from setfit import SetFitModel
        from setfit import Trainer as SetFitTrainer
        from setfit import TrainingArguments as SetFitArguments

        setfit.logging.set_verbosity_error()
        model = SetFitModel.from_pretrained(str(self.model_dir))
        assert model.model_body is not None
        model.model_body.max_seq_length = self.c["MAX_LEN"]  # a hub BASE_MODEL would otherwise use its own limit
        args = SetFitArguments(
            output_dir=str(self.run_dir / "tmp"),
            batch_size=16,
            body_learning_rate=1e-5,
            num_iterations=20,
            num_epochs=1,
            max_length=self.c["MAX_LEN"],
            seed=seed,
            save_strategy="no",
            logging_strategy="no",
            report_to="none",
            show_progress_bar=False,
        )
        train_ds = Dataset.from_dict({"text": sample["text"].tolist(), "label": sample["label"].tolist()})
        trainer = SetFitTrainer(model=model, args=args, train_dataset=train_ds)
        start = time.perf_counter()
        trainer.train()
        seconds = time.perf_counter() - start
        scores = model.predict_proba(self.test_set["text"].tolist(), batch_size=128, as_numpy=True)
        return np.asarray(scores)[:, 1], seconds


def few_shot_sample(train_pool: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """n train windows per class (nested across n for one seed)."""
    return train_pool.groupby("label").sample(n=n, random_state=seed)


def save_run(metrics_path, preds_dir, test_set, method, n, seed, y_score, seconds) -> dict:
    """Precision, recall and F1 (abnormal positive, threshold 0.5) -> a row of metrics.csv; test scores -> preds/."""
    from sklearn.metrics import precision_recall_fscore_support

    y_true = test_set["label"].to_numpy()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_score >= 0.5, average="binary", pos_label=1, zero_division=0
    )
    preds = pd.DataFrame(
        {"id": test_set["id"], "method": method, "n": n, "seed": seed, "y_true": y_true, "y_score": y_score}
    )
    preds.to_parquet(Path(preds_dir) / f"{method}_{n}_{seed}.parquet", index=False)
    row = {"method": method, "n": n, "seed": seed, "precision": precision, "recall": recall, "f1": f1}
    row["train_seconds"] = round(seconds, 1)
    pd.DataFrame([row]).to_csv(metrics_path, mode="a", header=not Path(metrics_path).exists(), index=False)
    return row


def length_features(frame: pd.DataFrame) -> np.ndarray:
    return np.column_stack([np.log1p(frame["text"].str.len()), frame["n_commands"]])


def auroc(y_true, y_score) -> float:
    from sklearn.metrics import roc_auc_score

    return roc_auc_score(y_true, y_score) if len(set(y_true)) == 2 else np.nan  # smoke test sets can have one class


def split_hash(run_dir: Path) -> str | None:
    path = Path(run_dir) / "windows.parquet"
    if not path.exists():
        return None
    frame = pd.read_parquet(path, columns=["id", "text", "label", "split"]).sort_values("id")
    return pd.util.hash_pandas_object(frame.astype(str), index=False).sum().astype("uint64").astype(str)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def git_commit() -> str | None:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=configs.ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip() or None


def run_dir_of(run: str | None) -> Path:
    if run is None:
        return RUNS / datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    path = Path(run)
    return path if path.is_absolute() or path.parent != Path(".") else RUNS / run


def train(config: dict, run: str | None = None, stages: list[str] | None = None) -> Path:
    from rogue_authorship.pipeline import refuse_release

    run_dir = run_dir_of(run)
    refuse_release(run_dir, "train")
    return Replication(config, run_dir).run(stages)


# ----- results (read-only; notebook 01)
def table2(windows: pd.DataFrame) -> pd.DataFrame:
    """Class counts and shares next to the paper's Table 2."""
    paper = pd.Series(PAPER_TABLE2)
    ours = windows["class"].value_counts().reindex(CLASSES, fill_value=0)
    return pd.DataFrame(
        {"paper": paper, "paper %": 100 * paper / paper.sum(), "ours": ours, "ours %": 100 * ours / ours.sum()}
    )


def class_balance(windows: pd.DataFrame, by: str) -> pd.DataFrame:
    table = pd.crosstab(windows[by], windows["class"]).reindex(columns=CLASSES, fill_value=0)
    table["abnormal % of labelled"] = (100 * table["abnormal"] / (table["normal"] + table["abnormal"])).round(1)
    return table


def table3(run_dir: Path) -> pd.DataFrame:
    """Mean and std over seeds of precision, recall and F1 per (n, method), with precision and F1 rescaled to the
    paper's base rate (P' = P k / (P k + 1 - P), k = pi (1 - b) / (b (1 - pi))), next to the paper's Table 3."""
    metrics = pd.read_csv(Path(run_dir) / "metrics.csv")
    labelled = pd.read_parquet(Path(run_dir) / "windows.parquet", columns=["split", "label"])
    base_rate = labelled.loc[labelled["split"] == "test", "label"].mean()
    k = PAPER_RATE * (1 - base_rate) / (base_rate * (1 - PAPER_RATE))
    p = metrics["precision"] * k / (metrics["precision"] * k + 1 - metrics["precision"])
    r = metrics["recall"]
    metrics["precision_at_paper_rate"] = p
    metrics["f1_at_paper_rate"] = (2 * p * r / (p + r)).fillna(0)
    paper = pd.DataFrame(
        [(n, method, *prf) for method, by_n in PAPER_TABLE3.items() for n, prf in by_n.items()],
        columns=["n", "method", "paper_precision", "paper_recall", "paper_f1"],
    ).set_index(["n", "method"])
    return (
        metrics.groupby(["n", "method"])
        .agg(
            seeds=("seed", "nunique"),
            precision=("precision", "mean"),
            precision_std=("precision", "std"),
            recall=("recall", "mean"),
            recall_std=("recall", "std"),
            f1=("f1", "mean"),
            f1_std=("f1", "std"),
            precision_at_paper_rate=("precision_at_paper_rate", "mean"),
            f1_at_paper_rate=("f1_at_paper_rate", "mean"),
        )
        .join(paper)
        .reindex(list(PAPER_TABLE3), level="method")
    )


def length_table(run_dir: Path) -> pd.DataFrame:
    """The length-only baseline per n (mean over seeds), in table3's shape."""
    length = pd.read_csv(Path(run_dir) / "length_metrics.csv")
    return length.groupby(["n", "method"]).agg(
        seeds=("seed", "nunique"),
        precision=("precision", "mean"),
        recall=("recall", "mean"),
        f1=("f1", "mean"),
        f1_std=("f1", "std"),
        auroc=("auroc", "mean"),
    )


def best_predictions(run_dir: Path) -> tuple[str, int, pd.DataFrame]:
    """The best method at the largest n (mean F1 over seeds), its n and its test predictions over all seeds, with each
    window's source and text."""
    run_dir = Path(run_dir)
    metrics = pd.read_csv(run_dir / "metrics.csv")
    top_n = int(metrics["n"].max())
    best = metrics[metrics["n"] == top_n].groupby("method")["f1"].mean().idxmax()
    seeds = sorted(metrics.loc[(metrics["method"] == best) & (metrics["n"] == top_n), "seed"])
    preds = pd.concat([pd.read_parquet(run_dir / "preds" / f"{best}_{top_n}_{seed}.parquet") for seed in seeds])
    labelled = pd.read_parquet(run_dir / "windows.parquet", columns=["id", "source", "text"])
    return best, top_n, preds.merge(labelled, on="id", validate="many_to_one")


def _scores(frame: pd.DataFrame) -> pd.Series:
    from sklearn.metrics import precision_recall_fscore_support

    y_true, y_pred = frame["y_true"], frame["y_score"] >= 0.5
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=np.nan
    )
    return pd.Series(
        {
            "flagged": y_pred.mean(),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auroc": auroc(y_true, frame["y_score"]),
        }
    )


def by_source(run_dir: Path, preds: pd.DataFrame) -> pd.DataFrame:
    """Test windows, groups and abnormal rate per source, the train abnormal rate, and preds' metrics (mean over
    seeds; NaN where undefined)."""
    labelled = pd.read_parquet(Path(run_dir) / "windows.parquet")
    train_pool, test_set = labelled[labelled["split"] == "train"], labelled[labelled["split"] == "test"]
    table = test_set.groupby("source").agg(
        test_windows=("id", "size"), test_groups=("group", "nunique"), abnormal_rate=("label", "mean")
    )
    table["train_abnormal_rate"] = train_pool.groupby("source")["label"].mean()
    per_seed = preds.groupby(["source", "seed"])[["y_true", "y_score"]].apply(_scores)
    return table.join(per_seed.groupby("source").mean())


def source_auroc(run_dir: Path) -> float:
    """Test AUROC of scoring each window by its source's train abnormal rate (all train labels)."""
    labelled = pd.read_parquet(Path(run_dir) / "windows.parquet")
    train_pool, test_set = labelled[labelled["split"] == "train"], labelled[labelled["split"] == "test"]
    rate = train_pool.groupby("source")["label"].mean()
    return auroc(test_set["label"], test_set["source"].map(rate).fillna(train_pool["label"].mean()))
