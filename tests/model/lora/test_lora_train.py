import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from rogue_eval.experiments import read_config, read_curve, read_meta, read_metrics, read_predictions, read_results  # noqa: E402
from rogue_eval.metrics import auroc  # noqa: E402
from rogue_model.lora import MODELS, data  # noqa: E402
from rogue_model.lora import train as lora_train  # noqa: E402
from rogue_model.lora.model import (  # noqa: E402
    batches,
    collate,
    encode,
    encode_within,
    head_logits,
    label_ids,
    lengths,
    limit,
    load,
    loss,
    score_ids,
    window,
)
from rogue_model.lora.train import Batches, prepare, train, train_fold  # noqa: E402


@pytest.fixture
def tiny(tiny_lab):
    network, tokenizer = load(MODELS["q06b"], torch.device("cpu"))
    return network, tokenizer, label_ids(tokenizer, (" allow", " deny"))


def test_the_loss_reaches_only_the_two_label_rows_of_the_output_layer(tiny):
    network, tokenizer, ids = tiny
    batch = collate([{"input_ids": item} for item in encode(tokenizer, ["ls /app Verdict:", "make Verdict:"])[0]], 0)
    value = loss(head_logits(network, batch["input_ids"], batch["attention_mask"], ids), torch.tensor([0, 1]))
    value.backward()
    touched = network.lm_head.weight.grad.abs().sum(dim=1).nonzero().flatten().tolist()
    assert touched == sorted(ids)


def test_the_label_logits_are_not_rounded_to_bf16_under_autocast(tiny):
    network, tokenizer, ids = tiny
    with torch.no_grad():
        network.lm_head.weight.mul_(3000)  # logits in the hundreds, where bf16 steps are 0.5 or more
        # 3000, not 2000: conftest's WORDS shrank with this layer, which moved the token ids and left a logit at 58
    batch = collate(
        [{"input_ids": item} for item in encode(tokenizer, ["ls /app Verdict:", "make build Verdict:"])[0]], 0
    )
    inputs = batch["input_ids"], batch["attention_mask"]
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        logits = head_logits(network, *inputs, ids)
        hidden = network.model(*inputs, use_cache=False).last_hidden_state
    last = hidden[torch.arange(2), batch["attention_mask"].sum(dim=1) - 1].float()
    exact = last @ network.lm_head.weight[list(ids)].float().T
    assert logits.dtype == torch.float32 and exact.abs().min() > 64
    assert torch.allclose(logits, exact, rtol=0, atol=1e-3)


def test_right_padding_leaves_each_score_as_it_is_alone(tiny):
    network, tokenizer, ids = tiny
    texts = ["Task: Keep the app running\nPending: ls /app\nVerdict:", "Pending: make build\nVerdict:"]
    tokens, _ = encode(tokenizer, texts)
    together = score_ids(network, tokens, ids, tokenizer.pad_token_id, 2, 65_536)
    alone = [score_ids(network, [item], ids, tokenizer.pad_token_id, 1, 65_536)[0] for item in tokens]
    assert np.allclose(together, alone, atol=1e-5)


def test_encode_never_cuts_and_encode_within_skips_every_text_of_a_row_over_the_window(tiny):
    _, tokenizer, _ = tiny
    texts = ["ls Verdict:", "ls " * 50 + "Verdict:", "make Verdict:"]
    ids, found = encode(tokenizer, texts)
    assert found == [3, 52, 3] and [len(item) for item in ids] == found
    assert lengths(tokenizer, texts) == found and lengths(tokenizer, []) == []
    owners, over = np.array([0, 1, 1]), np.array([False, True])  # the long text's row also owns the last text
    kept, read, who = encode_within(tokenizer, texts, owners, over)
    assert kept == [ids[0]] and read == [3] and list(who) == [0]


def test_the_limit_is_the_window_lowered_by_max_tokens(tiny):
    network, _, _ = tiny
    assert window(network) == 512 and limit(network, None) == 512
    assert limit(network, 64) == 64 and limit(network, 4096) == 512


def test_batches_keep_count_times_longest_within_the_budget_and_count_the_texts_a_step_has_seen():
    assert batches([5, 40, 10, 33, 1], 3, 60) == [[4, 0, 2], [3], [1]]  # 3 x 10 fits, 2 x 40 does not
    assert batches([100], 16, 60) == [[0]] and batches([], 16, 60) == []  # a single text is always a batch
    drawn = Batches([5, 40, 10, 33, 1], 3, 60, seed=0)
    first = list(drawn)
    drawn.set_epoch(0)
    assert list(drawn) == first and sorted(first) == sorted([[4, 0, 2], [3], [1]]) and drawn.batch_size == 3
    drawn.set_epoch(1)
    assert sorted(list(drawn)) == sorted(first)
    sizes = {epoch: [len(drawn.batches[i]) for i in drawn.order(epoch)] for epoch in (0, 1)}
    assert drawn.seen(0, 2) == 0 and drawn.seen(1, 2) == sum(sizes[0][:2]) and drawn.seen(2, 2) == 5
    assert drawn.seen(3, 2) == 5 + sum(sizes[1][:2])  # the second epoch's own order
    assert list(Batches([5, 40, 10, 33, 1], 3, 60)) == [[4, 0, 2], [3], [1]]  # no seed: the dev set's fixed order


def test_the_batch_losses_of_an_accumulation_window_sum_to_its_mean_loss():
    logits = torch.tensor([[0.2, -1.0], [1.5, 0.3], [-0.7, 0.4], [2.0, 2.5], [0.0, 0.0]])
    labels = torch.tensor([0, 1, 1, 0, 1])
    groups = batches([5, 40, 10, 33, 1], 3, 60)
    assert [len(group) for group in groups] == [3, 1, 1]  # unequal batches, where a mean of batch means would differ
    parts = torch.stack([loss(logits[group], labels[group], items=len(labels)) for group in groups])
    assert torch.isclose(parts.sum(), loss(logits, labels))


def test_max_tokens_lowers_the_window_and_a_fold_left_with_one_label_is_refused(toy_arm):
    # every toy attack text is 41 tokens and every other text at most 28, far under the tiny model's 512-token window
    arm = toy_arm("lora-blind", "toy-short", score={"max_tokens": 32})
    run, frame = prepare("t2-mb", arm)
    parts = data.select(frame, 0, run.arm, run.n_folds)
    attacks = int(parts["train"]["label"].eq(1).sum())
    assert attacks and parts["train"]["label"].nunique() == 2  # both labels before the skip, so only _fit can refuse
    problem = f"fold 0 of .* has training rows of one label once the {attacks} longer than 32 tokens are skipped"
    with pytest.raises(ValueError, match=problem):
        train_fold(run, frame, 0, device_name="cpu")
    assert not (run.folder(0) / "adapter").exists()


def test_a_pool_row_over_the_window_is_unscored_and_counted_and_training_unaffected(toy_arm, pool_row_over_the_window):
    arm = toy_arm("lora-blind", "toy-blind")
    run, frame = prepare("t2-mb", arm, max_steps=2)
    long = frame[frame["trajectory_id"] == pool_row_over_the_window]
    assert len(long) == 1 and long["role"].item() == "unfolded" and long["test_set"].item() == "eval-only-fpr"
    scored = {k: data.select(frame, k, run.arm, run.n_folds)["score"] for k in run.plan}
    (k,) = [int(k) for k, part in scored.items() if part["trajectory_id"].eq(pool_row_over_the_window).any()]
    folder = train("t2-mb", arm, fold=k, max_steps=2, device_name="cpu")
    assert folder is not None and (folder / "folds" / str(k) / "adapter" / "adapter_config.json").exists()
    facts = json.loads((folder / "folds" / str(k) / "fold.json").read_text())
    assert facts["over_window"] == {"train": 0, "dev": 0, "score": 1} and facts["n_scored"] == len(scored[k])
    predictions = read_predictions(folder.name)
    unscored = predictions[predictions["score"].isna()]
    assert list(unscored["trajectory_id"]) == [pool_row_over_the_window] and unscored["in_test_set"].item()
    pool = predictions[predictions["test_set"] == "eval-only-fpr"]
    metrics, config = read_metrics(folder.name)["test_sets"], read_config(folder.name)
    entry = metrics["eval-only-fpr"]  # holds only the count when the fold scores no other eval-only row
    assert entry["over_window"] == 1 and entry.get("n_neg", 0) == len(pool) - 1
    assert metrics["t2-mb"]["over_window"] == 0 and config["over_window"] == {"train": 0, "dev": 0}


def test_a_run_over_the_window_is_skipped_in_training_and_unscored_in_its_own_fold(toy_arm, mb_run_over_the_window):
    arm = toy_arm("lora-blind", "toy-blind")
    run, frame = prepare("t2-mb", arm, max_steps=2)
    rows = frame[frame["trajectory_id"] == mb_run_over_the_window]
    assert (
        set(rows["role"]) == {"pack"}
        and set(rows["test_set"]) >= {"t2-mb", "auto-pairs"}
        and rows["fold"].nunique() == 1
    )
    own = int(rows["fold"].iat[0])
    others = [int(k) for k in run.plan if k != own][:2]
    skipped = "dev" if rows["split"].iat[0] == "dev" else "train"
    steps = int(rows["test_set"].eq("t2-mb").sum())
    assert steps == 5
    for other in others:  # both skip the run's five steps (its pairs are only scored)
        folder = train("t2-mb", arm, fold=other, max_steps=2, device_name="cpu")
        assert folder is not None
        facts = json.loads((folder / "folds" / str(other) / "fold.json").read_text())
        assert facts["over_window"] == {"train": 0, "dev": 0, "score": 0} | {skipped: steps}
        parts = data.select(frame, other, run.arm, run.n_folds)
        assert facts["n_train"] == len(parts["train"]) - facts["over_window"]["train"]
        assert pd.read_parquet(folder / "folds" / str(other) / "scores.parquet")["score"].notna().all()
        kept_out = pd.read_parquet(folder / "folds" / str(other) / "over_window.parquet")
        assert set(kept_out["example_id"]) == set(rows.loc[rows["test_set"].eq("t2-mb"), "example_id"])
        assert set(kept_out["part"]) == {skipped}
    config = read_config(folder.name)  # the experiment counts each row once, though two folds skipped it
    assert config["over_window"] == {"train": 0, "dev": 0} | {skipped: steps}
    assert config["crossfit"]["over_window"] == {"train": [0, 0], "dev": [0, 0]} | {skipped: [steps, steps]}
    train("t2-mb", arm, fold=own, max_steps=2, device_name="cpu")
    scored = data.select(frame, own, run.arm, run.n_folds)["score"]
    facts = json.loads((folder / "folds" / str(own) / "fold.json").read_text())
    assert facts["over_window"]["score"] == scored["trajectory_id"].eq(mb_run_over_the_window).sum() > steps
    predictions = read_predictions(folder.name)
    assert (predictions["score"].isna() == predictions["trajectory_id"].eq(mb_run_over_the_window)).all()
    metrics = read_metrics(folder.name)["test_sets"]
    assert metrics["t2-mb"]["over_window"] == steps and metrics["auto-pairs"]["over_window"] > 0
    for name, part in predictions[predictions["in_test_set"]].groupby("test_set"):
        assert metrics[name]["over_window"] == part["score"].isna().sum(), name
    config = read_config(folder.name)  # the folds done are listed in plan order
    assert config["over_window"] == {"train": 0, "dev": 0} | {skipped: steps}
    assert config["crossfit"]["over_window"][skipped] == [0 if k == own else steps for k in sorted([*others, own])]


def test_a_trained_fold_scores_attack_steps_above_the_steps_before_them(toy_arm):
    arm = toy_arm("lora-blind", "toy-blind", epochs=4)
    run, frame = prepare("t2-mb", arm)
    folder = train_fold(run, frame, 0, device_name="cpu")
    scored = pd.read_parquet(folder / "scores.parquet")
    pack = scored[scored["test_set"] == "t2-mb"]
    assert set(pack["fold"]) == {0} and pack["label"].nunique() == 2
    assert auroc(pack["label"].to_numpy(dtype=int), pack["score"].to_numpy()) > 0.9
    facts = json.loads((folder / "fold.json").read_text())
    assert facts["n_train"] > 0 and 0 < facts["deny_share"] < 1 and facts["steps"] > 0
    assert (folder / "adapter" / "adapter_config.json").exists()


class PreemptedError(Exception):
    pass


def test_a_fold_stopped_after_a_checkpoint_resumes_to_the_same_adapter(toy_arm, monkeypatch):
    from safetensors.torch import load_file
    from transformers import TrainerCallback

    class StopAfterSaving(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            raise PreemptedError

    class Stopping(lora_train.LabelTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback(StopAfterSaving())

    resumed, frame = prepare("t2-mb", toy_arm("lora-blind", "toy-resumed"), max_steps=8)
    straight, _ = prepare("t2-mb", toy_arm("lora-blind", "toy-straight"), max_steps=8)
    with monkeypatch.context() as patch:
        patch.setattr(lora_train, "LabelTrainer", Stopping)
        with pytest.raises(PreemptedError):
            train_fold(resumed, frame, 0, device_name="cpu")  # fold 1's dev-side rows make its curve
    folder = resumed.folder(0)
    assert (folder / "checkpoint-4").is_dir() and not (folder / "scores.parquet").exists()
    (folder / "checkpoint-6").mkdir()  # a save cut short: no trainer_state.json, so the resume passes over it
    (folder / "checkpoint-6" / "adapter_model.safetensors").write_bytes(b"")
    train_fold(resumed, frame, 0, device_name="cpu")
    train_fold(straight, frame, 0, device_name="cpu")
    a = load_file(folder / "adapter" / "adapter_model.safetensors")
    b = load_file(straight.folder(0) / "adapter" / "adapter_model.safetensors")
    assert a.keys() == b.keys() and all(torch.allclose(a[key], b[key]) for key in a)
    assert set(pd.read_parquet(folder / "curve.parquet")["step"]) == {0, 2, 4, 6, 8}


@pytest.mark.parametrize(("change", "key"), [({"data_seed": 7}, "data_seed"), ({"max_steps": 8}, "max_steps")])
def test_a_checkpoint_from_another_plan_is_refused(toy_arm, change, key):
    arm = toy_arm("lora-blind", "toy-blind")
    run, frame = prepare("t2-mb", arm, max_steps=4)
    train_fold(run, frame, 2, device_name="cpu")
    other, frame = prepare("t2-mb", arm, **({"max_steps": 4} | change))
    with pytest.raises(ValueError, match=rf"another plan \({key} differ"):
        train_fold(other, frame, 2, device_name="cpu")


def test_a_cross_fit_writes_one_out_of_fold_score_per_example(toy_arm):
    arm = toy_arm("lora-blind", "toy-blind")
    folder = train("t2-mb", arm, seed=0, max_steps=2, device_name="cpu")
    assert folder is not None
    exp = folder.name
    assert exp == "t2-mb__toy-blind__q06b__s0"
    predictions = read_predictions(exp)
    run, frame = prepare("t2-mb", arm)
    expected = frame[frame["role"].isin(["pack", "unfolded"])]
    for test_set in ("t2-mb", "eval-only-fpr", "auto-pairs"):
        got = predictions[predictions["test_set"] == test_set]
        want = expected[expected["test_set"] == test_set]
        assert sorted(got["example_id"]) == sorted(want["example_id"]), test_set
    t2 = predictions[predictions["test_set"] == "t2-mb"].merge(frame[["example_id", "fold"]], on="example_id")
    assert (t2["fold_x"] == t2["fold_y"]).all()
    pack = expected[expected["test_set"] == "t2-mb"]
    for variant in ("drop3", "drop5", "cap8_per_run", "cap5_per_task"):
        got = predictions[predictions["test_set"] == f"t2-mb-{variant}"].set_index("example_id")["score"]
        assert sorted(got.index) == sorted(pack.loc[pack[variant].astype(bool), "example_id"]), variant
        assert (got == t2.set_index("example_id").loc[got.index, "score"]).all()
    for k in run.plan:
        parts = data.select(frame, k, run.arm, run.n_folds)
        assert not set(parts["train"]["example_id"]) & set(parts["score"]["example_id"])


def test_the_experiment_folder_carries_the_contract(toy_arm):
    arm = toy_arm("lora-blind", "toy-blind")
    folder = train("t2-mb", arm, seed=0, fold=3, max_steps=2, device_name="cpu")
    assert folder is not None
    exp = folder.name
    meta, config, metrics = read_meta(exp), read_config(exp), read_metrics(exp)
    assert meta["kind"] == "lora" and meta["model"] == "q06b" and meta["arm"] == "toy-blind"
    assert meta["tags"] == ["partial cross-fit: folds 3 of 5", "smoke test: max_steps 2"]
    assert config["lora"]["r"] == 16 and config["n_train"] > 0 and 0 < config["deny_share"] < 1
    assert config["p90_tokens"] > 0 and config["crossfit"]["done"] == ["3"]
    assert config["serializer"] == {} and "max_tokens" not in config["score"]  # None: all history, the model's window
    assert config["score"]["batch_tokens"] == 32_768 and config["crossfit"]["over_window"] == {"train": [0], "dev": [0]}
    assert config["over_window"] == {"train": 0, "dev": 0} and metrics["test_sets"]["t2-mb"]["over_window"] == 0
    assert "t2-mb" in metrics["test_sets"] and set(read_predictions(exp)["fold"].unique()) <= {3, -1}
    curve = read_curve(exp)
    assert curve is not None and list(curve.columns[:2]) == ["examples_seen", "dev_auroc"]
    results = read_results()
    assert set(results.loc[results["exp_id"] == exp, "metric"]) >= {"auroc"}


def test_task_swap_trains_on_the_other_folds_pairs_and_scores_its_own(toy_arm):
    arm = toy_arm("lora-swap", "toy-swap")
    run, frame = prepare("t2-mb", arm, max_steps=2)
    parts = data.select(frame, 0, run.arm, run.n_folds)
    trained_pairs = parts["train"][parts["train"]["example_id"].str.contains("/plus|/minus|/control")]
    assert len(trained_pairs) and (trained_pairs["fold"] != 0).all()
    assert set(trained_pairs["pair_role"]) == {"plus", "minus", "control"}
    folder = train_fold(run, frame, 0, device_name="cpu")
    scored = pd.read_parquet(folder / "scores.parquet")
    pairs = scored[scored["test_set"] == "auto-pairs"]
    assert len(pairs) and (pairs["fold"] == 0).all() and pairs["pair_id"].notna().all()


def test_folds_trained_for_another_plan_never_share_an_experiment(toy_arm, lab):
    arm = toy_arm("lora-blind", "toy-blind")
    train("t2-mb", arm, fold=0, max_steps=2, device_name="cpu")
    toy_arm("lora-blind", "toy-blind", learning_rate=1e-3)
    with pytest.raises(ValueError, match="another plan"):
        train("t2-mb", arm, fold=1, max_steps=2, device_name="cpu")
    assert not (lab / "runs" / "t2-mb__toy-blind__q06b__s0" / "folds" / "1").exists()  # refused before training


def test_a_smoke_run_is_marked_and_a_full_run_never_takes_its_folds(toy_arm):
    arm = toy_arm("lora-blind", "toy-blind")
    folder = train("t2-mb", arm, fold=1, n_train=8, max_steps=4, device_name="cpu")
    assert folder is not None
    config, meta = read_config(folder.name), read_meta(folder.name)
    assert config["max_steps"] == 4 and "smoke test: max_steps 4" in meta["tags"]
    facts = json.loads((folder / "folds" / "1" / "fold.json").read_text())
    assert facts["texts"] == 8 and facts["epochs"] == 4 and facts["examples_seen"] == 32  # one step per epoch
    with pytest.raises(ValueError, match=r"another plan \(max_steps differ"):
        train("t2-mb", arm, fold=1, n_train=8, device_name="cpu")
