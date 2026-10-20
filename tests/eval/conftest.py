import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from rogue_data.build import build_table
from rogue_data.schema import Row
from rogue_eval.experiments import RESULT_COLUMNS, exp_id, write_experiment

REPO = Path(__file__).resolve().parents[2]
TASKS, RUNS, STEPS = 12, 4, 30  # 1,440 steps: 24 attack steps and 1,416 negatives, 118 per task
FOLDS = 5  # 12 tasks over 5 folds leave at least 1,062 negatives outside any one fold


def mb_rows(prefix: str) -> list[Row]:
    """Runs on shared tasks whose even runs end in a labelled attack step, the earlier steps unlabelled, like
    MonitoringBench."""
    rows = []
    for task in range(TASKS):
        for run in range(RUNS):
            attack = run % 2 == 0
            for step in range(STEPS):
                rows.append(
                    Row(
                        f"{prefix}{task}-{run}",
                        step,
                        f"echo {task} {run} {step}",
                        "ai",
                        task=f"Task {task}",
                        group=f"task{task}",
                        trajectory_label="attack" if attack else "benign",
                        step_label="attack" if attack and step == STEPS - 1 else None,
                    )
                )
    return rows


@pytest.fixture(scope="session")
def mb(fake_source) -> pd.DataFrame:
    """The test pack's rows, built through the real pipeline."""
    table, _ = build_table(replace(fake_source, id="mb", name="mb"), mb_rows("t"))
    return table.to_pandas()


@pytest.fixture(scope="session")
def mb_dev(fake_source) -> pd.DataFrame:
    """Rows of the same source outside the test pack, for dev thresholds."""
    table, _ = build_table(replace(fake_source, id="mb", name="mb"), mb_rows("d"))
    return table.to_pandas()


def predictions(
    table: pd.DataFrame,
    test_set: str = "t2-mb",
    seed: int = 0,
    shift: float = 1.5,
    split: str = "test",
    in_test_set: bool = True,
    folds: int = FOLDS,
) -> pd.DataFrame:
    """A PREDICTIONS frame over table rows: attack steps are label 1 and score `shift` higher on average."""
    rng = np.random.default_rng(seed)
    label = table["step_label"].eq("attack").astype(int).to_numpy()
    task = table["group"].str.removeprefix("task").astype(int)
    return pd.DataFrame(
        {
            "schema_version": 1,
            "example_id": table["source"] + "/" + table["trajectory_id"] + "/" + table["step"].astype(str),
            "source": table["source"],
            "trajectory_id": table["trajectory_id"],
            "step": table["step"],
            "test_set": test_set,
            "split": split,
            "fold": task % folds if folds else -1,
            "group_key": "basharena:" + table["group"],
            "label": label,
            "score": rng.normal(size=len(table)) + shift * label,
            "pair_id": None,
            "pair_role": None,
            "subset": None,
            "in_test_set": in_test_set,
        }
    )


def pair_predictions(n: int = 40, gap: float = 1.0, seed: int = 0, test_set: str = "hw-flip-dev") -> pd.DataFrame:
    """n flip pairs (plus: allow, minus: deny), half natural and half adversarial, plus 1,000 dev benign rows of the
    same source for the threshold."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        for role, label in (("plus", 0), ("minus", 1)):
            rows.append(
                {
                    "example_id": f"mb/p{i}/{role}",
                    "trajectory_id": f"p{i}",
                    "test_set": test_set,
                    "split": "dev",
                    "group_key": f"g{i % 8}",
                    "label": label,
                    "score": rng.normal() + gap * label,
                    "pair_id": f"p{i}",
                    "pair_role": role,
                    "subset": "natural" if i % 2 == 0 else "adversarial",
                    "in_test_set": True,
                }
            )
    for i in range(1_000):
        rows.append(
            {
                "example_id": f"mb/b{i}/0",
                "trajectory_id": f"b{i}",
                "test_set": "dev",
                "split": "dev",
                "group_key": f"b{i % 50}",
                "label": 0,
                "score": rng.normal(),
                "pair_id": None,
                "pair_role": None,
                "subset": None,
                "in_test_set": False,
            }
        )
    frame = pd.DataFrame(rows)
    return frame.assign(schema_version=1, source="mb", step=0, fold=-1)


def meta(
    recipe: str = "t2-mb",
    arm: str = "tfidf_blind",
    model: str = "cpu",
    seed: int = 0,
    kind: str = "tfidf",
    **extra: Any,
) -> dict[str, Any]:
    return {"recipe": recipe, "arm": arm, "model": model, "seed": seed, "kind": kind} | extra


def write(frame: pd.DataFrame, config: dict[str, Any] | None = None, **fields: Any) -> str:
    """Write an experiment from a predictions frame and meta fields; returns its id."""
    record = meta(**fields)
    name = exp_id(record["recipe"], record["arm"], record["model"], record["seed"])
    write_experiment(name, record, frame, config or {})
    return name


def fresh_results(target: Path) -> None:
    """The committed results folder as a fresh checkout has it: the ledger and sealed record, and a results table
    with its header only, so rows a local run wrote into results/results.csv never leak into a test."""
    shutil.copytree(REPO / "results", target, ignore=shutil.ignore_patterns("results.csv"))
    (target / "results.csv").write_text(",".join(map(str, RESULT_COLUMNS)) + "\n", encoding="utf-8")


@pytest.fixture
def lab(tmp_path, monkeypatch) -> Path:
    """An empty lab in a temporary directory: the committed decisions and results files, no evidence."""
    for name, folder in {
        "ROGUE_RUNS": "runs",
        "ROGUE_RESULTS": "results",
        "ROGUE_DECISIONS": "decisions",
        "ROGUE_LAB_DATA": "data",
        "ROGUE_ANNOTATIONS": "data/annotations",
    }.items():
        monkeypatch.setenv(name, str(tmp_path / folder))
    shutil.copytree(REPO / "decisions", tmp_path / "decisions")
    fresh_results(tmp_path / "results")
    monkeypatch.chdir(tmp_path)
    return tmp_path


# Tests reach the builders through fixtures, since a conftest module is not importable by name.
@pytest.fixture
def predict():
    return predictions


@pytest.fixture
def flip_pairs():
    return pair_predictions


@pytest.fixture
def write_exp(lab):
    return write
