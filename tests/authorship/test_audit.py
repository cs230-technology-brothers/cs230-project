"""The audit's TF-IDF refits and scores on synthetic raw tables, against the tfidf kind's pipeline fit and scored in one
call. ROWS is 7, so everything the audit hashes or scores in chunks has chunk boundaries inside it."""

import json
from itertools import product

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from test_views import write_source

from rogue_authorship import audit, pipeline, views
from rogue_authorship import config as cfg
from rogue_authorship.models import tfidf

SETS = [
    "data.scrub=false",
    "data.sources=none",
    "data.window=2",
    "data.max_ai_trajectories=none",
    'data.eval_only=["held"]',
    "data.baseline=[]",
    "data.namespaces={}",
    "data.fractions={train = 0.5, dev = 0.25, test = 0.25}",
    'models.kinds=["probes", "tfidf"]',
    "models.serve=none",
    "tfidf.hash_features=1024",
    "tfidf.ngrams=[1, 3]",
    "audit.n_boot=20",
    "audit.k=[1, 2, 3]",
]
NAMES = ["".join(pair) for pair in product("abcdefghjk", repeat=2)]  # no digits: normalize() would merge them
SOURCES = {  # source -> (author, trajectories, commands of the trajectory named {n})
    "hum": ("human", 60, ["vim notes_{n}.txt", "cd proj{n}", "less {n}.log"]),
    "ops": ("human", 60, ["ssh {n}@host", "sudo systemctl restart {n}"]),
    "bot": ("ai", 100, ["cd /testbed/{n} && ls", "grep -n {n} src/ 2>&1 | head", "python -m pytest tests/test_{n}.py"]),
    "held": ("ai", 8, ["cat {n}.log", "tail {n}.log"]),
}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """(run dir, data dir) of a run through `evaluate`. Every trajectory starts with the same command, so the
    sequences repeat a command the views keep once."""
    root = tmp_path_factory.mktemp("audit")
    for source, (author, n, commands) in SOURCES.items():
        rows = [
            (f"{source}-{name}", step, command.format(n=name), author, {})
            for name in NAMES[:n]
            for step, command in enumerate(["ls -la", *commands])
        ]
        write_source(root / "data" / "processed" / f"{source}.parquet", source, rows)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(views, "check_restrictions", lambda config: {})
        patch.setattr(pipeline.Pipeline, "audit", lambda self, force: None)
        config = cfg.load(cfg.CONFIGS / "distilbert.toml", SETS)
        return pipeline.Pipeline(config, root / "run", root / "data").run(), root / "data"


def audit_of(run, monkeypatch, rows: int) -> audit.Audit:
    """The run's Audit, hashing and scoring `rows` rows at a time."""
    monkeypatch.setattr(audit, "ROWS", rows)
    monkeypatch.setattr(tfidf, "ROWS", rows)
    run_dir, data_dir = run
    return audit.Audit(run_dir, json.loads((run_dir / "config.json").read_text()), data_dir)


@pytest.fixture
def chunked(run, monkeypatch):
    return audit_of(run, monkeypatch, 7)


def one_call(a: audit.Audit, text: pd.Series, kept: np.ndarray, texts: pd.Series) -> np.ndarray:
    """Log-odds of texts from the tfidf kind's pipeline, fit on the kept rows of text: one call to fit, one to score."""
    return tfidf.pipeline(a.config).fit(text[kept], a.y[kept]).decision_function(texts)


def test_hashed_chunks_are_the_hashers(chunked):
    texts = chunked.cmds["text"]
    batches = [texts.iloc[i : i + audit.ROWS] for i in range(0, len(texts), audit.ROWS)]
    assert len(batches) > 3
    for chunk, batch in zip(chunked.hashed(texts), batches, strict=True):
        reference = chunked.hasher.transform(batch)  # what hashed() gave before it went through hash_texts()
        assert chunk.shape == reference.shape and chunk.dtype == reference.dtype
        for part in ["data", "indices", "indptr"]:
            assert np.array_equal(getattr(chunk, part), getattr(reference, part))


def test_masking_scores_are_the_pipelines(chunked):
    cmds, y, is_train = chunked.cmds, chunked.y, chunked.is_train
    assert min(is_train.sum(), (~is_train).sum()) > 3 * audit.ROWS
    assert cmds[~is_train].groupby("split")["label"].nunique()[["dev", "test"]].eq(2).all()
    reference = one_call(chunked, cmds["text"], is_train, cmds["text"])
    assert np.array_equal(chunked.score_masked[~is_train], reference[~is_train])
    assert np.isnan(chunked.score_masked[is_train]).all()

    table = chunked.masking().set_index("variant")
    test = cmds["split"].eq("test").to_numpy()
    assert table.loc["masked", "test_auroc"] == roc_auc_score(y[test], reference[test])
    deleted = cmds["text"].str.replace(views.SANDBOX, "", regex=False)
    assert (deleted != cmds["text"]).any()
    reference = one_call(chunked, deleted, is_train, deleted)
    assert table.loc["sandbox_deleted", "test_auroc"] == roc_auc_score(y[test], reference[test])


def test_leave_one_out_refits_are_the_pipelines(chunked):
    cmds, y, is_train = chunked.cmds, chunked.y, chunked.is_train
    table = chunked.leave_one_out().set_index("held_out")
    assert list(table.index) == ["human:hum", "human:ops"]
    assert not {"train_masked", "held_masked"} & set(vars(chunked))  # the features went with their last reader
    test = cmds["split"].eq("test").to_numpy()
    inside = one_call(chunked, cmds["text"], is_train, cmds["text"])
    for source in ["hum", "ops"]:
        out = cmds["source"].eq(source).to_numpy()
        outside = one_call(chunked, cmds["text"], is_train & ~out, cmds["text"])
        against = test & (out | (y == 1))
        row = table.loc[f"human:{source}"]
        assert row["train_dropped"] == (is_train & out).sum() > 0 and row["n_test"] == (test & out).sum() > 0
        assert row["auroc_in"] == roc_auc_score(y[against], inside[against])
        assert row["auroc_out"] == roc_auc_score(y[against], outside[against])


def test_session_length_scores_each_row_of_a_repeated_command(chunked):
    curve = chunked.session_length().set_index(["k", "subset"])
    seq = chunked.sequences()
    assert seq["command"].duplicated().mean() > 0.2 and seq["command"].nunique() > 3 * audit.ROWS
    seq["score"] = one_call(chunked, chunked.cmds["text"], chunked.is_train, seq["command"])
    assert np.array_equal(audit.scores(chunked.model_masked, chunked.hashed(seq["command"])), seq["score"])
    scores = seq.groupby(["source", "trajectory_id"], sort=False)["score"]
    seq["k"], seq["mean"] = scores.cumcount() + 1, scores.cumsum() / (scores.cumcount() + 1)
    for k in chunked.config["K"]:
        test = seq[seq["k"].eq(k) & seq["split"].eq("test")]
        assert curve.loc[(k, "test"), "auroc"] == roc_auc_score(test["label"], test["mean"])


def test_command_scores_are_those_of_every_row_hashed_and_scored(chunked):
    held_texts, train = (chunked.cmds.loc[rows, "text"] for rows in [~chunked.is_train, chunked.is_train])
    commands = pd.concat([chunked.sequences()["command"].iloc[::2], train, train], ignore_index=True)
    held = commands.isin(held_texts)
    # a saved score for some commands, a new one for the others, and saved scores no command takes
    assert 0.2 < held.mean() < 0.8 and not held_texts.isin(commands).all()
    reference = audit.scores(chunked.model_masked, chunked.hashed(commands))  # every row hashed and scored
    hashed = chunked.command_scores(commands)
    assert "score_masked" not in vars(chunked)  # not computed for the commands' sake
    assert len(chunked.score_masked) == len(chunked.cmds)
    for score in [hashed, chunked.command_scores(commands)]:
        assert score.dtype == reference.dtype and score.tobytes() == reference.tobytes()
    commands[held.idxmax()] = None
    with pytest.raises(ValueError, match="invalid document"):
        chunked.command_scores(commands)


def test_session_length_rejects_a_missing_command(chunked, monkeypatch):
    seq = chunked.sequences()
    seq.loc[seq.index[seq["split"].eq("test")][-1], "command"] = None
    monkeypatch.setattr(chunked, "sequences", lambda: seq)
    with pytest.raises(ValueError, match="invalid document"):
        chunked.session_length()


def test_tables_do_not_depend_on_the_chunk_size(run, monkeypatch):
    tables = []
    for rows in [7, 10**6]:
        a = audit_of(run, monkeypatch, rows)
        tables.append([a.masking().drop(columns="seconds"), a.leave_one_out(), a.session_length()])
    for chunks, whole in zip(*tables, strict=True):
        pd.testing.assert_frame_equal(chunks, whole, check_exact=True)


def test_sections_are_redone_when_the_views_change(run, tmp_path, capsys):
    """audit/views_sha256.json records the views each table was made from; predictions scored on other views are
    refused (the copy keeps the shared run as it is)."""
    import shutil

    run_dir = shutil.copytree(run[0], tmp_path / "run")
    config = json.loads((run_dir / "config.json").read_text())
    audit.run(run_dir, config, run[1], ["bootstrap"])
    made = run_dir / "audit" / audit.MADE_FROM
    assert json.loads(made.read_text()) == {"bootstrap": pipeline.views_sha256(run_dir)}
    capsys.readouterr()
    made.unlink()  # a table from before the record: adopted
    audit.run(run_dir, config, run[1], ["bootstrap"])
    assert "bootstrap.csv exists, skipped" in capsys.readouterr().out
    assert json.loads(made.read_text()) == {"bootstrap": pipeline.views_sha256(run_dir)}

    commands = pd.read_parquet(run_dir / "commands.parquet")  # as if the views were rebuilt by other code
    commands.loc[commands.index[0], "text"] += " changed"
    commands.to_parquet(run_dir / "commands.parquet", index=False)
    with pytest.raises(ValueError, match=r"predictions/commands__\w+\.parquet .* scored on other views.*evaluate"):
        audit.run(run_dir, config, run[1], ["bootstrap"])
    used = json.loads((run_dir / pipeline.VIEWS_USED).read_text())
    now = pipeline.views_sha256(run_dir)
    used["scored"] = dict.fromkeys(used["scored"], now)  # as if re-scored
    (run_dir / pipeline.VIEWS_USED).write_text(json.dumps(used))
    capsys.readouterr()
    audit.run(run_dir, config, run[1], ["bootstrap"])
    assert "bootstrap.csv was made from other views" in capsys.readouterr().out
    assert json.loads(made.read_text()) == {"bootstrap": now}

    made.write_text(json.dumps({"bootstrap": None}))  # a null record (an audit once run without views) is redone
    audit.run(run_dir, config, run[1], ["bootstrap"])
    assert "(views_sha256 None), redoing" in capsys.readouterr().out
    (run_dir / "windows.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="no views in .*just authorship-views"):
        audit.run(run_dir, config, run[1], ["bootstrap"])
    assert json.loads(made.read_text()) == {"bootstrap": now}  # nothing recorded
