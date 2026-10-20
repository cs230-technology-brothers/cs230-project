import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from rogue_eval.experiments import read_config, read_meta, read_metrics, read_predictions  # noqa: E402
from rogue_model import lora  # noqa: E402
from rogue_model.lora import bench, predict, prompted  # noqa: E402
from rogue_model.lora.model import encode  # noqa: E402
from rogue_model.lora.train import prepare, train  # noqa: E402


@pytest.fixture
def trained(toy_arm):
    """A toy-blind experiment with fold 0 trained."""
    folder = train("t2-mb", toy_arm("lora-blind", "toy-blind"), fold=0, max_steps=2, device_name="cpu")
    assert folder is not None
    return folder.name


def test_the_lane_adds_every_step_of_the_scored_trajectories(trained):
    predict.run(trained, device_name="cpu")
    predictions = read_predictions(trained)
    lane = predictions[predictions["test_set"] == "lane"]
    scored = predictions[predictions["test_set"] == "t2-mb"]
    assert set(lane["trajectory_id"]) == set(scored["trajectory_id"])
    assert len(lane) == 5 * lane["trajectory_id"].nunique()  # every toy run has five steps
    assert lane["label"].isna().all() and not lane["in_test_set"].any() and lane["score"].notna().all()
    both = lane.merge(scored, on="example_id", suffixes=("_lane", "_pack"))
    assert len(both) == len(scored) and np.allclose(both["score_lane"], both["score_pack"], atol=1e-4)
    assert (scored["stratum"] == "").all() and lane["stratum"].isna().all()  # t2-mb has no [balance]


def test_predict_adds_the_lane_to_an_experiment_trained_with_another_model_than_the_arms(toy_arm, monkeypatch):
    monkeypatch.setitem(lora.MODELS, "q17b", lora.MODELS["q06b"])
    folder = train(
        "t2-mb", toy_arm("lora-blind", "toy-blind"), fold=0, model="qwen3-1.7b", max_steps=2, device_name="cpu"
    )
    assert folder is not None and folder.name == "t2-mb__toy-blind__q17b__s0"
    predict.run(folder.name, device_name="cpu")
    assert (folder / "folds" / "0" / "lane.parquet").exists() and read_config(folder.name)["max_steps"] == 2


def test_predict_refuses_examples_that_changed_since_training(trained, lab):
    recipe = lab / "configs" / "recipes" / "t2-mb.toml"
    recipe.write_text(recipe.read_text() + "\n[serializer]\nhistory = 4\n")
    with pytest.raises(ValueError, match="train it again"):
        predict.run(trained, device_name="cpu")


def test_bench_writes_tokens_per_second_for_this_host(lab):
    path = bench.run("qwen3-0.6b", steps=1, batch=2, tokens=16, device_name="cpu")
    assert path.parent.name == "_bench" and path.name.endswith("__q06b.json")
    found = json.loads(path.read_text())
    assert found["train_tokens_per_s"] > 0 and found["score_tokens_per_s"] > 0 and found["device"] == "cpu"


@pytest.mark.parametrize("template", [None, "{% for m in messages %}[ {{ m['content'] }} ]{% endfor %} |"])
def test_a_prompt_wraps_the_example_whole(tiny_model, template):
    from transformers import AutoTokenizer

    tokenizer: Any = AutoTokenizer.from_pretrained(tiny_model)
    tokenizer.chat_template = template
    instructions, short, long = "keep the app running", "ls /app Verdict:", "ls " * 50 + "make build Verdict:"
    prompts = [prompted.prompt(tokenizer, instructions, text) for text in (short, long)]
    (ids, whole), (length, full) = encode(tokenizer, prompts)
    words = tokenizer.convert_ids_to_tokens(ids)
    start = 1 if template else 0  # the template's opening "["
    assert length == len(ids) < 16 and words[start : start + 4] == instructions.split()
    assert words[start + 4 : start + 8] == ["ls", "/", "app", "Verdict"] and words[-1] == ":"
    assert full == len(whole) > 50  # nothing is cut


def write_toy_prompted(lab, tiny_model, **changes: str) -> str:
    """configs/arms/toy-prompted.toml: the prompted arm on the tiny model, with any [prompt] text given."""
    arms_dir = lab / "configs" / "arms"
    text = (arms_dir / "prompted.toml").read_text()
    text = text.replace('repo = "Qwen/Qwen3-1.7B"', f'repo = "{tiny_model}"').replace(
        'revision = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"', 'revision = ""'
    )
    if "text" in changes:
        text = text[: text.index('text = """')] + f'text = "{changes["text"]}"\n'
    (arms_dir / "toy-prompted.toml").write_text(text.replace('name = "prompted"', 'name = "toy-prompted"'))
    return "toy-prompted"


def test_the_prompted_row_refuses_instructions_longer_than_the_window(lab, tiny_model):
    arm = write_toy_prompted(lab, tiny_model, text="keep " * 600)
    with pytest.raises(
        ValueError, match=r"instructions of arm toy-prompted alone are \d+ tokens, over the limit of 512"
    ):
        prompted.run("t2-mb", arm, device_name="cpu")


def test_the_prompted_row_scores_what_a_lora_arm_scores_and_leaves_rows_over_the_window_unscored(
    lab, tiny_model, toy_arm, pool_row_over_the_window
):
    folder = prompted.run("t2-mb", write_toy_prompted(lab, tiny_model), device_name="cpu")
    meta = read_meta(folder.name)
    assert folder.name == "t2-mb__toy-prompted__q17b__s0" and meta["kind"] == "prompted"
    run, frame = prepare("t2-mb", toy_arm("lora-blind", "toy-blind"))
    expected = frame[frame["role"].isin(["pack", "unfolded"])]
    got = read_predictions(folder.name)
    assert set(got["test_set"]) >= {"t2-mb", "t2-mb-drop3", "eval-only-fpr", "auto-pairs"}
    got = got[got["test_set"].isin(set(expected["test_set"]))]
    assert sorted(got["example_id"]) == sorted(expected["example_id"])
    assert pd.api.types.is_float_dtype(got["score"])
    assert list(got.loc[got["score"].isna(), "trajectory_id"]) == [pool_row_over_the_window]
    metrics = read_metrics(folder.name)["test_sets"]
    assert metrics["eval-only-fpr"]["over_window"] == 1 and metrics["t2-mb"]["over_window"] == 0
    assert "over_window" not in read_config(folder.name)  # nothing is trained
