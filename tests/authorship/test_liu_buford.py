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
    monkeypatch.setattr(rogue_data.source, "all_ids", lambda: ["hum", "bot", "held", "base"])
    c = lb.flat(cfg.load(CONFIG)) | {"EVAL_ONLY": ["held"], "BASELINE": ["base"]}
    rows, sources = lb.load_rows(c, data)
    assert checked == [["held"]]
    assert set(rows["source"]) == {"hum", "bot"}
    assert not rows["command"].str.contains("canary|26B5C67B", case=False).any()
    assert rows["command"].str.contains("MINI_SWE_AGENT").any()  # other bot rows are kept

    monkeypatch.setattr(views, "check_restrictions", lambda c: (_ for _ in ()).throw(ValueError("restricted")))
    with pytest.raises(ValueError, match="restricted"):
        lb.load_rows(c, data)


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
