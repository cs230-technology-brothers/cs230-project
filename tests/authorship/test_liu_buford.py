import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_views import data_dir  # noqa: F401 (a fixture)

from rogue_authorship import config as cfg
from rogue_authorship.replication import liu_buford as lb

CONFIG = cfg.CONFIGS / "liu_buford.toml"


def test_config_is_notebook_01s_but_restricted():
    flat = lb.flat(cfg.load(CONFIG))
    assert list(flat)[: len(lb.FLAT)] == list(lb.FLAT.values())  # notebook 01's config.json order
    assert flat | {"NAME": None} == {
        "SEED": 0,
        "SMOKE": False,
        "SMOKE_FRAC": 0.01,
        "WINDOW": 20,
        "MIN_COMMANDS": 2,
        "MAX_CMD_CHARS": 300,
        "MAX_WINDOW_CHARS": 600,
        "TEST_FRAC": 0.1,
        "TEST_CAP": 10_000,
        "VOCAB_SIZE": 30_000,
        "MAX_LEN": 256,
        "BASE_MODEL": None,
        "PRETRAIN_EVAL_FRAC": 0.02,
        "PRETRAIN_EPOCHS": 20,
        "PRETRAIN_BATCH_SIZE": 128,
        "PRETRAIN_LR": 5e-4,
        "SAMPLES_PER_CLASS": [16, 32, 64, 128, 256, 512, 1024, 2048],
        "SEEDS": [0, 1, 2, 3, 4],
        "NAME": None,
        # notebook 01's list plus terminalbench_oracles: no source with a use_restriction is trained on
        "EVAL_ONLY": [
            "dataclaw_claude_code",
            "lastraj_v3",
            "scopejudge",
            "terminalbench2_trajectories",
            "terminalbench_oracles",
        ],
        "BASELINE": ["autoshell_v2", "sead_sft"],
    }


def test_smoke_flag_equals_smoke_config():
    smoke = cfg.load(cfg.SMOKES["liu_buford"])
    flagged = cfg.load(CONFIG, smoke=True)
    assert cfg.differences(smoke, flagged) == []
    flat = lb.flat(smoke)
    assert flat["SMOKE"] is True and flat["PRETRAIN_EPOCHS"] == 3
    assert flat["SAMPLES_PER_CLASS"] == [16, 32] and flat["SEEDS"] == [0, 1]


def test_validate_refuses_unknown_and_missing_keys():
    with pytest.raises(cfg.ConfigError, match="unknown keys data.typo"):
        cfg.load(CONFIG, ["data.typo=1"])
    with pytest.raises(cfg.ConfigError, match="unknown sections models"):
        cfg.load(CONFIG, ["models.kinds=['tfidf']"])
    config = cfg.load(CONFIG)
    del config["pretrain"]["lr"]
    with pytest.raises(cfg.ConfigError, match="pretrain.lr"):
        lb.validate(config)


def test_keywords_and_truncate():
    assert len(lb.KEYWORDS) == 68
    assert lb.keywords_in("pip install x; grep -w ipython") == []
    assert lb.keywords_in("cat /etc/passwd; echo $USER >> ~/.bashrc") == [".bashrc", "USER", "passwd"]
    assert lb.keywords_in("ls /etc/profile.d /etc/ld.so.preload") == ["ld.so.preload", "profile.d"]
    assert lb.truncate("id; whoami", 7) == "id;" and lb.truncate("id; whoami", 3) == "id;"
    assert lb.truncate("whoami", 3) == ""


def test_truncate_equals_its_regex():
    """truncate gives what its former regex gave: on every short text of letters, spaces, tabs and newlines, and with
    every whitespace character as a separator, for every n from -3 (validate lets a max_*_chars below 0 through)."""

    def regex(text, n):
        return text if len(text) <= n else re.sub(r"\s*\S*\Z", "", text[: n + 1])

    texts = ["".join(chars) for k in range(8) for chars in itertools.product("ab \t\n", repeat=k)]
    spaces = [chr(i) for i in range(sys.maxunicode + 1) if chr(i).isspace()]
    texts += [text for space in spaces for text in (f"ab{space}cd", f"{space}ab{space}{space}")]
    assert all(lb.truncate(text, n) == regex(text, n) for text in texts for n in range(-3, 9))
    word = "x" * 5000  # a head of one long word: no hard cut
    assert lb.truncate(f"ab {word} cd", 4000) == regex(f"ab {word} cd", 4000) == "ab"
    assert lb.truncate(f"{word} cd", 4000) == regex(f"{word} cd", 4000) == ""


def test_keywords_in_equals_its_regex():
    """keywords_in finds what its former regex found, which holds because every keyword is a whole WORD_RE run."""
    assert all(lb.WORD_RE.fullmatch(keyword) for keyword in lb.KEYWORDS)
    regex = re.compile(rf"(?<![A-Za-z0-9_.\-])(?:{'|'.join(re.escape(k) for k in lb.KEYWORDS)})(?![A-Za-z0-9_.\-])")
    rng = np.random.default_rng(0)
    words = [*lb.KEYWORDS, *(k[:-1] for k in lb.KEYWORDS), "x", "_", "0"]
    joins = ["", "-", ".", " ", "/", ";", "$", "\n", "é"]  # the first three glue words into longer ones
    texts = []
    for n in rng.integers(1, 12, 5000):
        texts.append("".join(w + j for w, j in zip(rng.choice(words, n), rng.choice(joins, n), strict=True)))
    assert all(lb.keywords_in(text) == sorted(set(regex.findall(text))) for text in texts)
    assert sum(map(bool, map(lb.keywords_in, texts))) > 3000


def synthetic_rows(n_trajectories=40, steps=25):
    rng = np.random.default_rng(0)
    abnormal = "sudo chmod 777 x; curl http://a; whoami"
    rows = []
    for t in range(n_trajectories):
        for step in range(steps):
            unique = "x" * t  # digits become 0, so letters keep trajectories' texts apart
            command = (abnormal if t % 4 == 0 else f"python train.py --epochs {rng.integers(100)}") + f" {unique}"
            rows.append(
                {
                    "source": f"src{t % 2}",
                    "trajectory_id": f"t{t:02d}",
                    "step": step,
                    "command": command,
                    "author": "ai" if t % 3 else "human",
                    "model": None,
                    "harness": None,
                    "group": f"Owner/Repo{t % 10}" if t % 5 else None,
                }
            )
    rows.append(rows[-1] | {"trajectory_id": "short", "step": 0})  # one command: dropped
    return pd.DataFrame(rows)


def test_windows_and_split():
    c = lb.flat(cfg.load(CONFIG))
    windows = lb.make_windows(synthetic_rows(), c)
    assert "short" not in set(windows["trajectory_id"])
    assert len(windows) == 80 and windows["n_commands"].tolist()[:2] == [20, 5]  # 25 commands -> 20 + 5
    assert windows.loc[0, "text"].startswith("sudo chmod 0 x;") and windows["n_chars"].max() <= 600
    assert set(windows["class"]) == {"normal", "abnormal"}
    assert windows["group"].str.contains("owner__repo").any() and not windows["group"].str.contains("/").any()
    labelled, held_out, counts = lb.split(windows, c | {"TEST_FRAC": 0.3})
    groups = labelled.groupby("split")["group"].agg(set)
    assert not groups["train"] & groups["test"] and groups["test"] <= held_out
    assert labelled["label"].eq(labelled["class"].eq("abnormal")).all()
    assert counts["test_over_cap_dropped"] == 0


def test_split_drops_the_test_windows_whose_text_is_in_train():
    """split's dedupe against train, with texts repeated across groups: a set of train texts gives the same drops."""
    rng = np.random.default_rng(0)
    n = 400
    windows = pd.DataFrame(
        {
            "id": [f"w{i}" for i in range(n)],
            "text": [f"t{k}" for k in rng.integers(0, 600, n)],
            "group": [f"g{i % 40}" for i in range(n)],
            "class": np.where(rng.random(n) < 0.3, "abnormal", "normal"),
        }
    )
    labelled, _, counts = lb.split(windows, lb.flat(cfg.load(CONFIG)) | {"TEST_FRAC": 0.3})
    train_texts = set(labelled.loc[labelled["split"] == "train", "text"])
    dropped = windows[~windows["id"].isin(labelled["id"])]
    assert len(dropped) == counts["test_duplicates_dropped"] > 0 and dropped["text"].isin(train_texts).all()
    assert not labelled.loc[labelled["split"] == "test", "text"].isin(train_texts).any()
    assert (labelled["split"] == "test").sum() > 0


def test_resume_refuses_a_different_config_but_allows_more_seeds(tmp_path):
    config = cfg.load(CONFIG, smoke=True)
    lb.Replication(config, tmp_path).setup()
    more = cfg.load(CONFIG, ["few_shot.seeds=[0, 1, 2]", "few_shot.samples_per_class=[16]"], smoke=True)
    lb.Replication(more, tmp_path).setup()
    with pytest.raises(cfg.ConfigError, match="pretrain.lr"):
        lb.Replication(cfg.load(CONFIG, ["pretrain.lr=1e-4"], smoke=True), tmp_path).setup()


def test_save_run_tables_and_sanity(tmp_path):
    rng = np.random.default_rng(0)
    n = 200
    labelled = pd.DataFrame(
        {
            "id": [f"w{i}" for i in range(n)],
            "text": ["x " * int(rng.integers(1, 50)) for _ in range(n)],
            "label": (np.arange(n) % 5 == 0).astype(int),
            "split": np.where(np.arange(n) < 150, "train", "test"),
            "source": np.where(np.arange(n) % 2 == 0, "a", "b"),
            "group": [f"g{i}" for i in range(n)],
            "n_commands": rng.integers(1, 21, n),
        }
    )
    labelled.to_parquet(tmp_path / "windows.parquet", index=False)
    test_set = labelled[labelled["split"] == "test"]
    (tmp_path / "preds").mkdir()
    for seed in [0, 1]:
        for method in lb.METHODS:
            y_score = np.clip(test_set["label"] * 0.8 + rng.random(len(test_set)) * 0.3, 0, 1).to_numpy()
            lb.save_run(tmp_path / "metrics.csv", tmp_path / "preds", test_set, method, 16, seed, y_score, 1.0)
    metrics = pd.read_csv(tmp_path / "metrics.csv")
    assert len(metrics) == 6 and metrics["f1"].gt(0.5).all()
    table = lb.table3(tmp_path)
    assert table.loc[(16, "setfit"), "seeds"] == 2 and table.loc[(16, "setfit"), "paper_f1"] == 0.2622
    lb.Replication(cfg.load(CONFIG, smoke=True), tmp_path).sanity()
    length = lb.length_table(tmp_path)
    assert length.loc[(16, "length"), "seeds"] == 2
    best, top_n, preds = lb.best_predictions(tmp_path)
    assert top_n == 16 and best in lb.METHODS and len(preds) == 2 * len(test_set)
    assert set(lb.by_source(tmp_path, preds).index) == {"a", "b"}
    assert 0 <= lb.source_auroc(tmp_path) <= 1


def test_load_rows_checks_restrictions_and_drops_canaries(data_dir, monkeypatch):  # noqa: F811
    """The replication reads the raw tables with the authorship views' canary filter and restriction check."""

    import rogue_data.source
    from rogue_authorship import views

    data = data_dir  # test_views' synthetic raw tables (bot has canary rows)
    checked = []
    monkeypatch.setattr(views, "check_restrictions", lambda c: checked.append(c["EVAL_ONLY"]) or {})
    c = lb.flat(cfg.load(CONFIG)) | {"EVAL_ONLY": ["held"], "BASELINE": ["base"]}
    monkeypatch.setattr(rogue_data.source, "all_ids", lambda: ["hum", "bot", "held", "base"])  # after load()
    rows, sources = lb.load_rows(c, data)
    assert checked == [["held"]]
    assert set(rows["source"]) == {"hum", "bot"}
    assert not rows["command"].str.contains("canary|26B5C67B", case=False).any()
    assert rows["command"].str.contains("MINI_SWE_AGENT").any()  # other bot rows are kept

    monkeypatch.setattr(views, "check_restrictions", lambda c: (_ for _ in ()).throw(ValueError("restricted")))
    with pytest.raises(ValueError, match="restricted"):
        lb.load_rows(c, data)


@pytest.mark.parametrize("smoke", [False, True])
def test_stream_windows_equals_make_windows(data_dir, tmp_path, monkeypatch, smoke):  # noqa: F811
    """The data stage's windows, built from batches of DuckDB's rows, are make_windows' of load_rows' frame."""
    import rogue_data.source
    from rogue_authorship import views

    def comparable(windows):
        # ai and ak have a second row at step 0 (program input, a key press), in an order DuckDB does not define
        return windows[~windows["trajectory_id"].isin(["ai", "ak"])].reset_index(drop=True)

    monkeypatch.setattr(views, "check_restrictions", lambda c: {})
    c = lb.flat(cfg.load(CONFIG)) | {"EVAL_ONLY": ["held"], "BASELINE": ["base"], "WINDOW": 2}
    monkeypatch.setattr(rogue_data.source, "all_ids", lambda: ["hum", "bot", "held", "base"])  # after load()
    c |= {"SMOKE": smoke, "SMOKE_FRAC": 0.5}
    expected = lb.make_windows(lb.load_rows(c, data_dir)[0], c)
    assert len(expected) == (30 if smoke else 60)  # hum: 20 trajectories of 2 commands, bot: 20 of 3 or 4
    for batch in [1, 7, lb.BATCH]:  # a batch may end inside a trajectory
        monkeypatch.setattr(lb, "BATCH", batch)
        db, _ = lb.open_rows(c, data_dir, tmp_path)
        with db:
            windows = lb.stream_windows(db, c)
        assert windows["id"].tolist() == expected["id"].tolist()
        pd.testing.assert_frame_equal(comparable(windows), comparable(expected))


def test_a_resumed_data_stage_refuses_other_texts(data_dir, tmp_path, monkeypatch):  # noqa: F811
    """tokenizer/, mlm/ and metrics.csv were built from the saved windows' texts: a resume must give the same ones."""
    import rogue_data.source
    from rogue_authorship import views

    monkeypatch.setattr(views, "check_restrictions", lambda c: {})
    config = cfg.load(CONFIG, ['data.eval_only=["held"]', 'data.baseline=["base"]', "data.window=2"])
    monkeypatch.setattr(rogue_data.source, "all_ids", lambda: ["hum", "bot", "held", "base"])  # after load()
    suffix = [""]

    def split(windows, c):  # every window labelled and in train; the texts as a cleaning change would leave them
        labelled = windows.assign(text=windows["text"] + suffix[0], label=windows["source"].eq("bot").astype(int))
        return labelled.assign(split="train"), set(), {}

    monkeypatch.setattr(lb, "split", split)
    (tmp_path / "run").mkdir()
    replication = lb.Replication(config, tmp_path / "run", data_dir)
    replication.data()
    replication.data()  # the same windows: accepted
    suffix[0] = " changed"  # the same ids, splits and labels
    with pytest.raises(AssertionError, match="the saved windows"):
        replication.data()


def test_setup_records_the_resumed_seeds(tmp_path):
    import json

    config = cfg.load(CONFIG, smoke=True)
    lb.Replication(config, tmp_path).setup()
    (tmp_path / "config.json").write_text(json.dumps(lb.flat(config) | {"sources": ["x"]}))
    more = cfg.load(CONFIG, ["few_shot.seeds=[0, 1, 2]", "few_shot.samples_per_class=[16]"], smoke=True)
    lb.Replication(more, tmp_path).setup()
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["SEEDS"] == [0, 1, 2] and saved["SAMPLES_PER_CLASS"] == [16] and saved["sources"] == ["x"]


def test_train_refuses_a_pulled_release(tmp_path):
    (tmp_path / "MANIFEST.sha256").write_text("")
    with pytest.raises(ValueError, match="pulled release"):
        lb.train(cfg.load(CONFIG, smoke=True), str(tmp_path))


def test_run_dir_of_is_pipelines_under_runs_replication():
    """notebook 01's run_dir_of gives what its former own body gave."""
    for run in ["name", "runs/name", "/abs/name"]:
        path = Path(run)
        assert lb.run_dir_of(run) == (path if path.is_absolute() or path.parent != Path(".") else lb.RUNS / run)
    new = lb.run_dir_of(None)
    assert new.parent == lb.RUNS and re.fullmatch(r"\d{8}-\d{6}", new.name)


def test_check_lengths_in_batches(tmp_path):
    """Batching the tokenizer gives the same token counts and flipped-label bound as one call."""

    def tokenizer(texts, return_offsets_mapping):  # whitespace tokens between [CLS] and [SEP], with offsets
        spans = [[(m.start(), m.end()) for m in re.finditer(r"\S+", t)] for t in texts]
        offsets = [[(0, 0), *s, (0, 0)] for s in spans]
        return {"input_ids": [list(range(len(o))) for o in offsets], "offset_mapping": offsets}

    k = [word for word in lb.KEYWORDS if not re.search(r"\s", word)]
    texts = [f"{k[0]} {k[1]} " + "x " * n + k[2] for n in range(8)] + ["ls -la"] * 3
    classes = ["abnormal"] * 8 + ["normal"] * 3
    config = cfg.load(CONFIG, ["encoder.max_len=8"], smoke=True)
    results = []
    for batch in [3, 4096]:
        run = tmp_path / str(batch)
        run.mkdir()
        pd.DataFrame({"text": texts, "class": classes}).to_parquet(run / "all_windows.parquet", index=False)
        lb.Replication(config, run).check_lengths(tokenizer, batch=batch)
        results.append(
            (
                pd.read_parquet(run / "all_windows.parquet")["n_tokens"].tolist(),
                json.loads((run / "summary.json").read_text()),
            )
        )
    assert results[0] == results[1]
    assert results[0][1]["abnormal_flipped_at_most"] == 4  # 4 to 7 x tokens: [CLS] + 6 seen tokens lose k[2]


def test_check_lengths_equals_offsets_of_every_window(tmp_path):
    """With the pipeline's WordPiece tokenizer, the offsets of the long abnormal windows alone give what the offsets
    of every window gave."""
    pytest.importorskip("torch")
    from rogue_authorship.models.hf_classifier import tokenizer_for

    rng = np.random.default_rng(0)
    words = [*lb.KEYWORDS[::4], *["ls", "-la", "x", "/tmp", "git", "status", "é", "make", "cd", "src.py"] * 3]
    texts = ["\n".join(" ".join(rng.choice(words, 3)) for _ in range(rng.integers(1, 12))) for _ in range(400)]
    classes = ["abnormal" if len(lb.keywords_in(text)) >= 3 else "normal" for text in texts]
    pd.DataFrame({"text": texts}).to_parquet(tmp_path / "pretrain_corpus.parquet", index=False)
    config = cfg.load(CONFIG, ["encoder.max_len=24"], smoke=True)
    tokenizer = tokenizer_for(lb.flat(config), tmp_path)
    encoded = tokenizer(texts, return_offsets_mapping=True)  # the former loop, in one batch
    lengths = [len(ids) for ids in encoded["input_ids"]]
    flipped = sum(
        len(lb.keywords_in(lb.truncate(text, spans[22][1]))) < 3
        for text, label, n, spans in zip(texts, classes, lengths, encoded["offset_mapping"], strict=True)
        if label == "abnormal" and n > 24
    )
    pd.DataFrame({"text": texts, "class": classes}).to_parquet(tmp_path / "all_windows.parquet", index=False)
    lb.Replication(config, tmp_path).check_lengths(tokenizer, batch=64)
    assert pd.read_parquet(tmp_path / "all_windows.parquet")["n_tokens"].tolist() == lengths
    assert json.loads((tmp_path / "summary.json").read_text())["abnormal_flipped_at_most"] == flipped > 5


def test_tokenized_builds_the_datasets_of_the_former_copies(tmp_path):
    """pretrain and finetune build their datasets with hf_classifier.tokenized, as their own copies of it did."""
    pytest.importorskip("torch")
    from datasets import Dataset

    from rogue_authorship.models.hf_classifier import tokenized, tokenizer_for

    texts = pd.Series(["ls -la /tmp", "sudo chmod 777 x; curl http://a", "cd src && make test", "whoami"] * 50)
    labels = pd.Series(np.arange(200) % 2)
    pd.DataFrame({"text": texts}).to_parquet(tmp_path / "pretrain_corpus.parquet", index=False)
    tokenizer = tokenizer_for(lb.flat(cfg.load(CONFIG, smoke=True)), tmp_path)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=8)

    for data, new in [
        ({"text": texts.tolist()}, tokenized(tokenizer, texts, 8)),
        ({"text": texts.tolist(), "label": labels.tolist()}, tokenized(tokenizer, texts, 8, labels)),
    ]:
        old = Dataset.from_dict(data).map(tokenize, batched=True, remove_columns=["text"])
        assert new.features == old.features and new.to_dict() == old.to_dict()
        assert max(map(len, new["input_ids"])) == 8


def test_load_rows_groups_nemotron_skill_tasks_by_title(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from test_views import SCHEMA

    import rogue_data.source
    from rogue_authorship import views

    source = "nemotron_terminal_corpus"
    tasks = {"t1": "  # Fix The Server\nuse nginx", "t2": "# fix the server\nuse apache", "t3": "Other task"}
    groups = {"t1": "skill_based_easy-1", "t2": "skill_based_hard-7", "t3": "general-3"}
    records = [
        {name: None for name in SCHEMA.names}
        | dict(source=source, provenance="generated", trajectory_id=t, step=s, command=f"ls {s}", author="ai")
        | dict(group=groups[t], task=tasks[t], extra="{}")
        for t in tasks
        for s in range(2)
    ]
    (tmp_path / "processed").mkdir()
    pq.write_table(pa.Table.from_pylist(records, schema=SCHEMA), tmp_path / "processed" / f"{source}.parquet")
    monkeypatch.setattr(views, "check_restrictions", lambda c: {})
    c = lb.flat(cfg.load(CONFIG)) | {"EVAL_ONLY": [], "BASELINE": []}
    monkeypatch.setattr(rogue_data.source, "all_ids", lambda: [source])  # after load()
    rows, _ = lb.load_rows(c, tmp_path)
    group = rows.groupby("trajectory_id")["group"].unique().str[0].to_dict()
    assert group == {"t1": "nemotron_skill:fix the server", "t2": "nemotron_skill:fix the server", "t3": "general-3"}
    assert "task" not in rows and "title" not in rows


def test_rows_that_ran_keep_their_own_task_title_next_to_canary_rows(tmp_path, monkeypatch):
    """Titles are read without the canary regex: canary rows can add titles, but no kept row's group changes."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from test_views import SCHEMA

    import rogue_data.source
    from rogue_authorship import views

    source, canary = "nemotron_terminal_corpus", "echo terminal-bench-canary"
    tasks = {"t1": "# Fix The Server\nuse nginx", "t2": "  # Other Task", "t3": "# Only Canaries"}
    commands = {"t1": ["ls", canary, "pwd"], "t2": [canary, "make", "make test"], "t3": [canary, canary]}
    records = [
        {name: None for name in SCHEMA.names}
        | dict(source=source, provenance="generated", trajectory_id=t, step=s, command=command, author="ai")
        | dict(group=f"skill_based_{t}", task=tasks[t], extra="{}")
        for t in tasks
        for s, command in enumerate(commands[t])
    ]
    (tmp_path / "processed").mkdir()
    pq.write_table(pa.Table.from_pylist(records, schema=SCHEMA), tmp_path / "processed" / f"{source}.parquet")
    monkeypatch.setattr(views, "check_restrictions", lambda c: {})
    c = lb.flat(cfg.load(CONFIG)) | {"EVAL_ONLY": [], "BASELINE": []}
    monkeypatch.setattr(rogue_data.source, "all_ids", lambda: [source])  # after load()
    expected = {"t1": "nemotron_skill:fix the server", "t2": "nemotron_skill:other task"}
    rows, _ = lb.load_rows(c, tmp_path)
    assert len(rows) == 4 and rows.groupby("trajectory_id")["group"].unique().str[0].to_dict() == expected
    db, _ = lb.open_rows(c, tmp_path, tmp_path)
    with db:
        windows = lb.stream_windows(db, c)
    assert windows.set_index("trajectory_id")["group"].to_dict() == expected
