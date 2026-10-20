import shutil
from pathlib import Path

import pytest

from rogue_examples import examples, recipe
from rogue_examples.recipe import Balance, validate

SHIPPED = ["t2-mb", "t2-mb-blind", "t3-la", "t4-sj", "authorship"]
# Each recipe's examples hash for the split hash "split", from before the [balance] section existed
HASHES = {"t2-mb": "b484d1a5592c", "t2-mb-blind": "74ae3d34683a", "t3-la": "e461f738d283", "t4-sj": "dd68088f25db"}
AUTHORSHIP = {"column": "author", "positive": "ai", "unit": "step"}


def _table(**sections) -> dict:
    table = {
        "name": "r",
        "label": {"column": "step_label", "positive": "attack", "unit": "step"},
        "data": {"packs": ["t4-scopejudge"]},
    }
    for key, value in sections.items():
        table[key] = value if not isinstance(value, dict) else table.get(key, {}) | value
    return table


@pytest.mark.parametrize("name", SHIPPED)
def test_shipped_recipes_load_and_validate(env, name):
    loaded = recipe.load(name)
    assert loaded.name == name and loaded.split.folds == 5
    assert loaded.split.config == ("v1" if name == "authorship" else "v0")


def test_shipped_recipes_pick_their_packs_and_modes(env):
    t2, blind, t3 = recipe.load("t2-mb"), recipe.load("t2-mb-blind"), recipe.load("t3-la")
    assert t2.data.packs == ("t2-mb", "eval-only-fpr") and t2.negatives.mb_pre_attack == "all"
    assert (t2.task.mode, blind.task.mode) == ("full", "none") and t2.serializer.history is None
    assert t3.label.unit == "run" and t3.label.column == "trajectory_label"
    assert recipe.load("authorship").label.positive == "ai"
    assert all(recipe.load(name).balance == Balance() for name in SHIPPED if name != "authorship")


def test_authorship_balances_its_training_rows_and_tests_on_auth_pairs(env):
    authorship = recipe.load("authorship")
    assert authorship.balance == Balance(
        by=("provenance", "domain", "length"), mode="match", ratio=1.0, cap_per_source=0.3, dedup="command"
    )
    assert authorship.data.packs == ("auth-pairs",) and authorship.split.config == "v1"
    assert authorship.data.train_sources == (
        "nl2bash",
        "nl2sh_alfa",
        "edurange_fie2024",
        "kypo_process_mining",
        "muni_kypo_commands",
        "dcagent_nl2bash_traces",
    )
    assert (authorship.task.mode, authorship.negatives.cap_per_run, authorship.split.folds) == ("none", 0, 5)


@pytest.mark.parametrize("name", sorted(HASHES))
def test_recipes_without_balance_keep_their_examples_hash(env, name):
    assert examples.examples_hash(recipe.load(name), "split") == HASHES[name]
    assert "balance" not in recipe.to_dict(recipe.load(name))


def test_a_balance_section_is_validated_and_kept_in_the_dict(env):
    table = _table(
        label=AUTHORSHIP,
        data={"packs": [], "train_sources": ["nl2bash", "dcagent_nl2bash_traces"]},
        balance={"by": ["source", "era"], "mode": "match", "ratio": 3, "cap_per_run": 4},
    )
    made = validate(table)
    assert made.balance == Balance(by=("source", "era"), mode="match", ratio=3.0, cap_per_run=4)
    assert recipe.to_dict(made)["balance"] == {
        "by": ("source", "era"),
        "mode": "match",
        "ratio": 3.0,
        "cap_per_source": 0.0,
        "cap_per_run": 4,
        "dedup": "none",
    }
    assert isinstance(made.balance.ratio, float)  # ratio = 3 and ratio = 3.0 hash alike
    assert validate(_table(balance={"by": ["domain"]})).balance.by == ("domain",)  # strata alone, for a pack's rows


def test_a_valid_table_becomes_a_recipe_with_defaults_filled_in():
    made = validate(_table(serializer={"history": 4}))
    assert made.serializer.history == 4 and made.task.mode == "full" and made.negatives.mb_pre_attack is None
    assert validate(_table()).serializer.history is None  # no [serializer] table: every earlier command
    assert recipe.to_dict(made)["data"]["packs"] == ("t4-scopejudge",)
    assert recipe.to_dict(made)["serializer"] == {"history": 4}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"extra_key": 1}, "unknown key extra_key"),
        ({"label": {"weight": 2}}, "unknown key label.weight"),
        ({"label": {"column": "side_task"}}, "label.column"),
        ({"label": {"positive": "benign"}}, "label.positive"),
        ({"label": {"column": "trajectory_label", "unit": "run"}, "data": {"packs": ["t2-mb"]}}, "step-level"),
        ({"label": {"column": "trajectory_label"}}, "labelled by step_label"),
        ({"task": {"column": "side_task"}}, "task.column"),
        ({"task": {"mode": "half"}}, "task.mode"),
        ({"data": {"packs": ["t9"]}}, "unknown pack"),
        ({"data": {"packs": [], "train_sources": []}}, "at least one pack"),
        ({"data": {"train_sources": ["scopejudge"]}}, "scopejudge is eval_only"),
        ({"data": {"benign_sources": ["autoshell_v2"]}}, "autoshell_v2 is baseline"),
        (
            {"data": {"packs": ["t2-mb"], "train_sources": ["monitoringbench"]}, "negatives": {"mb_pre_attack": "all"}},
            "monitoringbench feeds the pack t2-mb",
        ),
        (
            {
                "label": {"column": "trajectory_label", "unit": "run"},
                "data": {"packs": ["t3-la-twins"], "benign_sources": ["linuxarena_eval_aware"]},
            },
            "linuxarena_eval_aware feeds the pack t3-la-twins",
        ),
        ({"split": {"folds": "5"}}, "split.folds must be an integer, got '5'"),
        ({"serializer": {"window": 8}}, "unknown key serializer.window"),
        ({"serializer": {"history": "8"}}, "serializer.history must be an integer, got '8'"),
        ({"data": {"packs": "t4-scopejudge"}}, "data.packs must be a list of strings"),
        ({"data": {"packs": ["t2-mb"]}}, "declare [negatives] mb_pre_attack"),
        ({"negatives": {"mb_pre_attack": "some"}}, "negatives.mb_pre_attack"),
        ({"negatives": {"cap_per_run": -1}}, "must not be negative"),
        ({"serializer": {"history": -1}}, "serializer.history must be >= 0"),
        ({"split": {"folds": 1}}, "split.folds"),
        ({"label": {"column": "author", "positive": "ai", "unit": "run"}}, "is step-level"),
        ({"balance": {"by": ["source", "colour"]}}, "balance.by names each of"),
        ({"balance": {"by": ["source", "source"]}}, "balance.by names each of"),
        ({"balance": {"by": "source"}}, "balance.by must be a list of strings"),
        ({"balance": {"mode": "weight"}}, "balance.mode must be one of"),
        ({"balance": {"mode": "cap", "dedup": "text"}}, "balance.dedup must be one of"),
        ({"balance": {"mode": "match"}}, "balance.mode match needs"),
        ({"balance": {"cap_per_run": 5}}, "balance.mode none applies no step"),
        ({"balance": {"mode": "cap", "cap_per_run": 5}}, "the recipe names none"),
        ({"balance": {"ratio": 0.5}}, "balance.ratio must be at least 1"),
        ({"balance": {"ratio": "2"}}, "balance.ratio must be a number, got '2'"),
        ({"balance": {"cap_per_source": 1.5}}, "balance.cap_per_source must lie in"),
        ({"balance": {"weight": 1}}, "unknown key balance.weight"),
        (
            {"label": {"column": "trajectory_label", "unit": "run"}, "data": {"packs": ["t3-la-twins"]}}
            | {"balance": {"by": ["source"]}},
            "a run-level recipe has none",
        ),
    ],
)
def test_validate_refuses(change, message):
    with pytest.raises(ValueError, match=message.replace("[", r"\[").replace("]", r"\]")):
        validate(_table(**change))


def test_a_run_has_no_step_label():
    with pytest.raises(ValueError, match="a run has no step label"):
        validate(_table(label={"unit": "run"}, data={"packs": ["t3-la-twins"]}))


def test_every_problem_is_reported_at_once():
    with pytest.raises(ValueError) as error:
        validate(_table(oops=1, task={"mode": "half"}, data={"train_sources": ["scopejudge"]}))
    assert all(part in str(error.value) for part in ("unknown key oops", "task.mode", "scopejudge is eval_only"))


def test_a_wrong_typed_value_does_not_hide_the_other_problems():
    with pytest.raises(ValueError) as error:
        validate(_table(split={"folds": "5"}, label={"unit": "bogus"}))
    assert "split.folds must be an integer, got '5'" in str(error.value)
    assert "label.unit must be one of ['step', 'run'], got 'bogus'" in str(error.value)


def test_load_refuses_a_file_whose_name_disagrees(env, tmp_path, monkeypatch):
    shutil.copytree(Path(__file__).resolve().parents[2] / "configs" / "splits", tmp_path / "splits")
    (tmp_path / "recipes").mkdir()
    (tmp_path / "recipes" / "mine.toml").write_text('name = "theirs"\n[data]\npacks = ["t4-scopejudge"]\n')
    monkeypatch.setattr("rogue_examples.CONFIG_DIR", tmp_path)
    with pytest.raises(ValueError, match="names itself"):
        recipe.load("mine")
    with pytest.raises(FileNotFoundError):
        recipe.load("absent")
