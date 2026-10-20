import re
import shutil
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

import rogue_examples
from rogue_examples import examples, rank, recipe, serialize, strata
from rogue_examples.examples import balanced, source_cap, source_only_auroc
from rogue_examples.recipe import Balance

REPO = Path(__file__).resolve().parents[2]
CLASSES = {1: "ai", 0: "human"}
COLUMNS = ["source", "trajectory_id", "step", "label", "stratum", "command"]


@pytest.fixture(autouse=True)
def no_tokenizer(monkeypatch):
    monkeypatch.setattr(serialize, "_tokenizer", lambda: None)


def _frame(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=COLUMNS)


def _runs(source: str, label: int, runs: int, steps: int, stratum: str = "s") -> list[tuple]:
    return [
        (source, f"{source}-{run}", step, label, stratum, f"{source} {run} {step}")
        for run in range(runs)
        for step in range(steps)
    ]


def _kept(frame: pd.DataFrame, balance: Balance) -> tuple[set[tuple[str, str, int]], list[dict]]:
    keep, steps = balanced(frame, balance, CLASSES)
    rows = frame[keep]
    return set(zip(rows["source"], rows["trajectory_id"], rows["step"], strict=True)), steps


def test_cap_per_run_keeps_the_lowest_ranked_rows_of_each_run_of_either_class():
    frame = _frame(_runs("dcagent_nl2bash_traces", 1, 3, 5) + _runs("edurange_fie2024", 0, 2, 4))
    kept, steps = _kept(frame, Balance(mode="cap", cap_per_run=2))
    assert steps == [{"step": "cap_per_run", "kept": {"ai": 6, "human": 4}, "dropped": {"ai": 9, "human": 4}}]
    for source, run in frame[["source", "trajectory_id"]].drop_duplicates().itertuples(index=False):
        steps_of = frame.loc[(frame["source"] == source) & (frame["trajectory_id"] == run), "step"]
        lowest = sorted(steps_of, key=lambda step: rank(0, source, run, step))[:2]
        assert {(source, run, step) for step in lowest} == {key for key in kept if key[:2] == (source, run)}


def test_dedup_keeps_one_row_per_distinct_command_in_each_class():
    frame = _frame(
        [
            *[("dcagent_nl2bash_traces", f"dc-{i}", 0, 1, "s", "ls") for i in range(3)],
            ("dcagent_nl2bash_traces", "dc-9", 0, 1, "s", "pwd"),
            ("dcagent_nl2bash_traces", "dc-9", 1, 1, "s", "ls "),  # another text: whitespace is not folded
            *[("edurange_fie2024", "e1", step, 0, "s", "ls") for step in range(2)],
            ("edurange_fie2024", "e1", 2, 0, "s", "cd"),
        ]
    )
    keep, steps = balanced(frame, Balance(mode="cap", dedup="command"), CLASSES)
    assert steps == [{"step": "dedup", "kept": {"ai": 3, "human": 2}, "dropped": {"ai": 2, "human": 1}}]
    kept = frame[keep]
    assert sorted(kept.loc[kept["label"] == 1, "command"]) == ["ls", "ls ", "pwd"]
    assert sorted(kept.loc[kept["label"] == 0, "command"]) == ["cd", "ls"]  # "ls" survives in each class
    picked = frame[(frame["label"] == 1) & (frame["command"] == "ls")]
    first = min(picked.itertuples(), key=lambda row: rank(0, row.source, row.trajectory_id, row.step))
    assert kept.loc[(kept["label"] == 1) & (kept["command"] == "ls"), "trajectory_id"].tolist() == [first.trajectory_id]


@pytest.mark.parametrize(
    ("counts", "share", "cap"),
    [
        ([50, 30, 10, 10], 0.3, 15),  # 15 + 15 + 10 + 10 = 50, and 15 is 30% of it
        ([10141, 10170, 5668, 3411, 488], 0.3, 7175),  # the authorship human class's train rows
        ([100], 0.3, 100),  # one source holds its class whatever the share: left whole
        ([100, 10], 0.3, 10),  # two sources cannot go below half each: evened to the smaller
        ([5, 5, 5], 0.3, 5),  # three even sources hold a third each, the least they can
        ([40, 10], 0.9, 40),  # nothing to cap
    ],
)
def test_source_cap_is_the_largest_cap_that_keeps_every_source_within_its_share(counts, share, cap):
    assert source_cap(counts, share) == cap
    total = sum(min(n, cap) for n in counts)
    assert cap <= max(share, 1 / len(counts)) * total + 1e-9
    assert source_cap(counts, share) == source_cap(list(reversed(counts)), share)


def test_cap_per_source_caps_each_class_on_its_own():
    human = [*_runs("nl2bash", 0, 50, 1), *_runs("muni_kypo_commands", 0, 1, 30), *_runs("edurange_fie2024", 0, 2, 5)]
    frame = _frame(human + _runs("kypo_process_mining", 0, 1, 10) + _runs("dcagent_nl2bash_traces", 1, 4, 10))
    keep, steps = balanced(frame, Balance(mode="cap", cap_per_source=0.3), CLASSES)
    assert steps == [{"step": "cap_per_source", "kept": {"ai": 40, "human": 50}, "dropped": {"ai": 0, "human": 50}}]
    assert frame[keep & (frame["label"] == 0)]["source"].value_counts().to_dict() == {
        "nl2bash": 15,
        "muni_kypo_commands": 15,
        "edurange_fie2024": 10,
        "kypo_process_mining": 10,
    }  # 15 of 50 is the 30% share
    assert keep[frame["label"] == 1].all()  # the AI class has one source
    three = frame[frame["source"] != "kypo_process_mining"]  # three sources cannot go below a third each
    keep, _ = balanced(three, Balance(mode="cap", cap_per_source=0.3), CLASSES)
    assert three[keep & (three["label"] == 0)]["source"].value_counts().tolist() == [10, 10, 10]


def test_match_keeps_the_minority_whole_and_at_most_ratio_times_it_of_the_majority():
    frame = _frame(
        _runs("dcagent_nl2bash_traces", 1, 10, 1, "a")
        + _runs("edurange_fie2024", 0, 3, 1, "a")
        + _runs("nl2bash", 1, 2, 1, "b")
        + _runs("muni_kypo_commands", 0, 8, 1, "b")
        + _runs("termgrade", 1, 5, 1, "c")  # one class only: nothing to match it against
        + _runs("kypo_process_mining", 0, 4, 1, "d")
        + _runs("open_swe_traces", 1, 4, 1, "d")
    )
    keep, steps = balanced(frame, Balance(by=("source",), mode="match"), CLASSES)
    assert steps == [{"step": "match", "kept": {"ai": 12, "human": 11}, "dropped": {"ai": 9, "human": 4}}]
    kept = frame[keep].groupby(["stratum", "label"]).size().to_dict()
    assert kept == {("a", 0): 3, ("a", 1): 6, ("b", 0): 4, ("b", 1): 2, ("d", 0): 4, ("d", 1): 4}
    assert keep[(frame["stratum"] == "a") & (frame["label"] == 0)].all()
    assert keep[(frame["stratum"] == "b") & (frame["label"] == 1)].all()
    _, odd = balanced(frame, Balance(by=("source",), mode="match", ratio=1.5), CLASSES)
    assert odd[0]["kept"] == {"ai": 4 + 2 + 4, "human": 3 + 3 + 4}  # 1.5 x 3 = 4.5 keeps 4


def test_the_steps_run_in_order_each_on_what_the_one_before_kept():
    ai = [
        ("dcagent_nl2bash_traces", f"dc-{i}", step, 1, f"s{step % 2}", f"c{(i + step) % 5}")
        for i in range(4)
        for step in range(8)
    ]
    frame = _frame(
        ai
        + [("nl2bash", f"n{i}", 0, 0, f"s{i % 3}", f"h{i}") for i in range(9)]  # s2 holds no AI row
        + [("edurange_fie2024", "e1", step, 0, "s0", f"e{step % 4}") for step in range(8)]
    )
    full = Balance(by=("source",), mode="match", ratio=1.0, cap_per_run=4, dedup="command", cap_per_source=0.5)
    keep, steps = balanced(frame, full, CLASSES)
    names = [step["step"] for step in steps]
    assert names[:5] == ["cap_per_run", "dedup", "match", "cap_per_source", "rematch"]
    assert names[5:] == ["cap_per_source", "rematch"] * (len(names[5:]) // 2)  # later rounds: the cap and the rematch
    assert all(sum(step["dropped"].values()) for step in steps[:5])  # each step drops something here
    assert not any(sum(step["dropped"].values()) for step in steps[-2:])  # until a round drops nothing
    before = {"ai": int((frame["label"] == 1).sum()), "human": int((frame["label"] == 0).sum())}
    for step in steps:
        assert {name: step["kept"][name] + step["dropped"][name] for name in before} == before
        before = step["kept"]
    assert before == {"ai": int(frame[keep]["label"].sum()), "human": int((frame[keep]["label"] == 0).sum())}
    capped = [step["step"] for step in balanced(frame, replace(full, mode="cap"), CLASSES)[1]]
    assert capped == ["cap_per_run", "dedup", "cap_per_source"]
    uncapped = [step["step"] for step in balanced(frame, replace(full, cap_per_source=0.0), CLASSES)[1]]
    assert uncapped == ["cap_per_run", "dedup", "match"]  # no source cap, nothing for a rematch to restore


def test_match_runs_before_the_source_cap_and_again_after_it():
    frame = _frame(
        _runs("dcagent_nl2bash_traces", 1, 10, 1, "a")
        + [("dcagent_nl2bash_traces", f"b-{i}", 0, 1, "b", f"b {i}") for i in range(10)]
        + _runs("edurange_fie2024", 0, 10, 1, "a")
        + _runs("muni_kypo_commands", 0, 4, 1, "b")
        + _runs("kypo_process_mining", 0, 6, 1, "b")
        + _runs("nl2bash", 0, 30, 1, "r")  # a stratum no AI row shares, as NL2Bash's reference rows are
    )
    keep, steps = balanced(frame, Balance(by=("source",), mode="match", ratio=1.0, cap_per_source=0.4), CLASSES)
    assert steps == [
        {"step": "match", "kept": {"ai": 20, "human": 20}, "dropped": {"ai": 0, "human": 30}},
        {"step": "cap_per_source", "round": 1, "kept": {"ai": 20, "human": 16}, "dropped": {"ai": 0, "human": 4}},
        {"step": "rematch", "round": 1, "kept": {"ai": 16, "human": 16}, "dropped": {"ai": 4, "human": 0}},
        {"step": "cap_per_source", "round": 2, "kept": {"ai": 16, "human": 16}, "dropped": {"ai": 0, "human": 0}},
        {"step": "rematch", "round": 2, "kept": {"ai": 16, "human": 16}, "dropped": {"ai": 0, "human": 0}},
    ]  # the second round drops nothing: every source is within its share
    kept = frame[keep]
    assert kept.groupby(["stratum", "label"]).size().to_dict() == {("a", 0): 6, ("a", 1): 6, ("b", 0): 10, ("b", 1): 10}
    # the cap shares the three human sources left after matching, not the 30 NL2Bash rows matching drops: 6 of 16
    assert kept[kept["label"] == 0]["source"].value_counts().to_dict() == {
        "edurange_fie2024": 6,
        "kypo_process_mining": 6,
        "muni_kypo_commands": 4,
    }
    ai = (frame["stratum"] == "a") & (frame["label"] == 1)
    lowest = sorted(frame[ai].itertuples(), key=lambda row: rank(0, row.source, row.trajectory_id, row.step))[:6]
    assert set(frame.loc[keep & ai, "trajectory_id"]) == {row.trajectory_id for row in lowest}  # the lowest ranks


# Rows per stratum (source, label, rows): two AI sources and four human ones, each class trimmed by the source cap,
# and a stratum of each class alone
MIXED = {
    "s0": [("dcagent_nl2bash_traces", 1, 12), ("termgrade", 1, 3), ("edurange_fie2024", 0, 9)],
    "s1": [("dcagent_nl2bash_traces", 1, 4), ("muni_kypo_commands", 0, 10), ("kypo_process_mining", 0, 2)],
    "s2": [("termgrade", 1, 7), ("edurange_fie2024", 0, 6), ("muni_kypo_commands", 0, 6)],
    "s3": [("dcagent_nl2bash_traces", 1, 9), ("kypo_process_mining", 0, 8)],
    "s4": [("dcagent_nl2bash_traces", 1, 5)],
    "s5": [("nl2bash", 0, 7)],
}


def _laid_out(layout: dict[str, list[tuple[str, int, int]]]) -> pd.DataFrame:
    return _frame(
        [
            (source, f"{source}-{stratum}-{i}", 0, label, stratum, f"{source} {stratum} {i}")
            for stratum, parts in layout.items()
            for source, label, n in parts
            for i in range(n)
        ]
    )


def _sizes(rows: pd.DataFrame) -> dict[str, tuple[int, int]]:
    """(human, ai) rows per stratum."""
    return {
        str(stratum): (int((group["label"] == 0).sum()), int((group["label"] == 1).sum()))
        for stratum, group in rows.groupby("stratum")
    }


def _within_shares(rows: pd.DataFrame, share: float) -> bool:
    """Whether every source holds at most the share of its class, or 1/k of a class of k sources."""
    found = [group["source"].value_counts(normalize=True) for _, group in rows.groupby("label")]
    return all(shares.max() <= max(share, 1 / len(shares)) + 1e-9 for shares in found)


def _one_round(rows: pd.DataFrame, full: Balance) -> pd.DataFrame:
    """The rows one source cap and one rematch keep, each run on its own."""
    capped = rows[balanced(rows, Balance(mode="cap", cap_per_source=full.cap_per_source), CLASSES)[0]]
    return capped[balanced(capped, replace(full, cap_per_source=0.0, dedup="none"), CLASSES)[0]]


@pytest.mark.parametrize("ratio", [1.0, 1.5, 2.0])
def test_every_stratum_ends_at_ratio_times_its_minority_or_with_the_whole_of_a_short_majority(ratio):
    frame = _laid_out(MIXED)
    full = Balance(by=("source",), mode="match", ratio=ratio, cap_per_source=0.3, dedup="command")
    keep, steps = balanced(frame, full, CLASSES)
    assert [step["step"] for step in steps[:4]] == ["dedup", "match", "cap_per_source", "rematch"]
    assert sum(steps[3]["dropped"].values()) > 0  # the source cap left strata off the ratio, which the rematch fixes
    rows = frame[balanced(frame, replace(full, cap_per_source=0.0), CLASSES)[0]]
    while len(again := _one_round(rows, full)) < len(rows):  # the steps taken one at a time, round after round
        rows = again
    assert rows.index.equals(frame[keep].index)
    limits = {stratum: int(ratio * min(sizes) + 1e-9) for stratum, sizes in _sizes(rows).items()}
    expected = {
        stratum: tuple(min(n, limits[stratum]) for n in sizes)
        for stratum, sizes in _sizes(rows).items()
        if min(sizes)  # a stratum of one class has nothing to match it against
    }
    assert _sizes(frame[keep]) == expected
    assert set(expected) < set(MIXED)  # s4 and s5 hold one class and go whole
    short = [stratum for stratum, sizes in expected.items() if max(sizes) < limits[stratum]]
    assert short or ratio == 1  # with a ratio above 1, some stratum's majority is short of it


@pytest.mark.parametrize("ratio", [1.0, 1.5, 2.0])
@pytest.mark.parametrize("sources", [3, 4])
def test_no_source_exceeds_its_share_of_its_class_when_the_other_class_has_one_source(ratio, sources):
    human = {stratum: [part for part in parts if part[1] == 0] for stratum, parts in MIXED.items()}
    human["s3"] += [("nl2sh_alfa", 0, 6)] if sources == 4 else []
    layout = {
        stratum: parts + ([("dcagent_nl2bash_traces", 1, 20)] if stratum != "s5" else [])
        for stratum, parts in human.items()
    }  # authorship's shape: the AI class one source, the human class several, and a human stratum no AI row shares
    frame = _laid_out(layout)
    keep, steps = balanced(
        frame, Balance(by=("source",), mode="match", ratio=ratio, cap_per_source=0.3, dedup="command"), CLASSES
    )
    assert steps[2]["step"] == "cap_per_source" and steps[2]["dropped"]["human"] > 0
    assert steps[3]["step"] == "rematch" and steps[3]["dropped"]["human"] == 0  # it cuts only the AI class
    kept = frame[keep]
    assert _within_shares(kept, 0.3)
    shares = kept.loc[kept["label"] == 0, "source"].value_counts()
    assert len(shares) == sources  # nl2bash's stratum holds no AI row: matching drops it before the cap counts it
    if sources == 3:
        assert shares.nunique() == 1  # three sources cannot go below a third each: evened to the smallest
    else:
        assert shares.max() <= 0.3 * shares.sum()


def test_cap_and_rematch_repeat_until_a_round_drops_nothing_when_one_rematch_leaves_a_source_over_its_share():
    frame = _laid_out(MIXED)  # two AI sources and three human ones in the strata both classes share, both capped
    full = Balance(by=("source",), mode="match", ratio=1.0, cap_per_source=0.3, dedup="command")
    matched = frame[balanced(frame, replace(full, cap_per_source=0.0), CLASSES)[0]]
    assert not _within_shares(_one_round(matched, full), 0.3)  # one cap and one rematch are not enough here
    keep, steps = balanced(frame, full, CLASSES)
    assert [step["step"] for step in steps if "round" not in step] == ["dedup", "match"]
    rounds = [step for step in steps if "round" in step]
    assert [(step["step"], step["round"]) for step in rounds] == [
        (name, number) for number in range(1, 6) for name in ("cap_per_source", "rematch")
    ]
    dropped = [sum(step["dropped"].values()) for step in rounds]
    assert all(dropped[i] + dropped[i + 1] for i in range(0, 8, 2)) and dropped[8:] == [0, 0]
    kept = frame[keep]
    assert _within_shares(kept, 0.3) and all(human == ai for human, ai in _sizes(kept).values())
    assert kept.groupby("label")["source"].value_counts().to_dict() == {
        (0, "edurange_fie2024"): 2,
        (0, "kypo_process_mining"): 2,
        (0, "muni_kypo_commands"): 2,
        (1, "dcagent_nl2bash_traces"): 3,
        (1, "termgrade"): 3,
    }


def test_rounds_past_the_bound_are_an_error(monkeypatch):
    frame = _laid_out(MIXED)  # five rounds, the last dropping nothing
    full = Balance(by=("source",), mode="match", ratio=1.0, cap_per_source=0.3, dedup="command")
    monkeypatch.setattr(examples, "ROUNDS", 4)
    with pytest.raises(ValueError, match="cap_per_source and rematch still drop rows after 4 rounds"):
        balanced(frame, full, CLASSES)
    monkeypatch.setattr(examples, "ROUNDS", 5)
    assert balanced(frame, full, CLASSES)[1][-1]["round"] == 5


def test_steps_that_are_off_are_skipped_and_mode_none_keeps_everything():
    frame = _frame(_runs("dcagent_nl2bash_traces", 1, 2, 3) + _runs("nl2bash", 0, 3, 1))
    keep, steps = balanced(frame, Balance(by=("source",)), CLASSES)
    assert keep.all() and steps == []
    assert [step["step"] for step in balanced(frame, Balance(mode="cap", cap_per_run=1), CLASSES)[1]] == ["cap_per_run"]
    keep, steps = balanced(frame.iloc[:0], Balance(by=("source",), mode="match", dedup="command"), CLASSES)
    assert keep.empty and steps[0] == {"step": "dedup", "kept": {"ai": 0, "human": 0}, "dropped": {"ai": 0, "human": 0}}


def test_selection_does_not_depend_on_the_input_order():
    frame = _frame(
        _runs("dcagent_nl2bash_traces", 1, 6, 4, "a")
        + _runs("nl2bash", 0, 5, 1, "a")
        + _runs("edurange_fie2024", 0, 2, 6, "b")
        + _runs("termgrade", 1, 3, 3, "b")
    )
    chosen = Balance(by=("source",), mode="match", cap_per_run=3, dedup="command", cap_per_source=0.5)
    kept, steps = _kept(frame, chosen)
    assert [step["step"] for step in steps][:5] == ["cap_per_run", "dedup", "match", "cap_per_source", "rematch"]
    shuffled = frame.sample(frac=1, random_state=7).reset_index(drop=True)
    assert _kept(shuffled, chosen) == (kept, steps)
    assert _kept(frame, chosen) == (kept, steps)  # and the same on every run


# The authorship recipe built end to end on the fixture tables


def _build(chosen: recipe.Recipe) -> tuple[pd.DataFrame, dict]:
    stats = examples.build(chosen)
    return pd.read_parquet(Path(stats["path"]) / "examples.parquet"), stats


@pytest.fixture
def authorship(auth_env) -> recipe.Recipe:
    return recipe.load("authorship")


def _ids(frame: pd.DataFrame) -> set[tuple[str, str]]:
    return set(zip(frame["test_set"].fillna("train"), frame["example_id"], strict=True))


def test_balance_selects_only_the_pools_train_rows(authorship):
    unbalanced = replace(authorship, balance=Balance(by=authorship.balance.by))
    natural, natural_stats = _build(unbalanced)
    frame, stats = _build(authorship)
    held = frame["test_set"].notna()
    assert _ids(frame[held]) == _ids(natural[natural["test_set"].notna()])  # dev, test and auth-pairs untouched
    assert set(frame["test_set"].dropna()) == {"dev", "test", "auth-pairs"}
    pd.testing.assert_frame_equal(
        frame[held].reset_index(drop=True), natural[natural["test_set"].notna()].reset_index(drop=True)
    )
    train, natural_train = frame[~held], natural[natural["test_set"].isna()]
    assert 0 < len(train) < len(natural_train) and _ids(train) <= _ids(natural_train)
    steps = stats["balance"]["steps"]
    named = [(step["step"], step.get("round")) for step in steps]
    assert named[:4] == [("dedup", None), ("match", None), ("cap_per_source", 1), ("rematch", 1)]
    assert named[-2:] == [("cap_per_source", len(named) // 2 - 1), ("rematch", len(named) // 2 - 1)]
    assert not any(sum(step["dropped"].values()) for step in steps[-2:])  # the last round drops nothing
    first, last = steps[0], steps[-1]
    whole = {name: first["kept"][name] + first["dropped"][name] for name in ("ai", "human")}
    assert whole == {"ai": int(natural_train["label"].sum()), "human": int((natural_train["label"] == 0).sum())}
    assert last["kept"] == {"ai": int(train["label"].sum()), "human": int((train["label"] == 0).sum())}
    assert natural_stats["balance"]["steps"] == [] and natural_stats["recipe"]["balance"]["mode"] == "none"
    assert stats["balance"] | {"steps": [], "strata": []} == {
        "by": ["provenance", "domain", "length"],
        "mode": "match",
        "ratio": 1.0,
        "steps": [],
        "strata": [],
    }


def test_every_train_stratum_ends_one_to_one_and_no_source_over_its_share(authorship):
    natural, _ = _build(replace(authorship, balance=Balance(by=authorship.balance.by)))
    frame, stats = _build(authorship)
    before, train = natural[natural["test_set"].isna()], frame[frame["test_set"].isna()]
    sizes = _sizes(train)
    assert len(sizes) >= 2 and all(human == ai > 0 for human, ai in sizes.values())
    assert stats["stratum_only_auroc"]["train"] == 0.5  # every stratum half AI
    reference = ["nl2bash", "nl2sh_alfa"]  # no AI row is reference, so matching drops their training rows
    assert before["source"].isin(reference).any() and not train["source"].isin(reference).any()
    assert frame["source"].isin(reference).any()  # their dev and test rows stay
    human = train.loc[train["label"] == 0, "source"].value_counts()
    assert len(human) >= 2 and human.max() <= max(0.3, 1 / len(human)) * human.sum() + 1e-9
    assert set(train.loc[train["label"] == 1, "source"]) == {"dcagent_nl2bash_traces"}


def test_examples_carry_their_stratum_and_stats_the_stratum_only_auroc(authorship):
    frame, stats = _build(authorship)
    lengths = "|".join(re.escape(name) for name in ("0-9", "10-19", "20-39", "40-79", "80-159", "160-399", "400+"))
    shape = rf"provenance=(logged|reference|scripted|synthetic)\|domain=(security|developer|other)\|length=({lengths})"
    assert frame["stratum"].str.fullmatch(shape).all() and frame["stratum"].dtype == "string"
    natural, _ = _build(replace(authorship, balance=Balance(by=authorship.balance.by)))
    pool = natural[natural["test_set"].isna() | natural["test_set"].isin(["dev", "test"])]
    train = frame[frame["test_set"].isna()]

    def by_stratum(rows: pd.DataFrame) -> dict[str, tuple[int, int]]:
        return {str(s): (int(g["label"].sum()), int((g["label"] == 0).sum())) for s, g in rows.groupby("stratum")}

    assert stats["stratum_only_auroc"] == {
        "pool": source_only_auroc(by_stratum(pool)),
        "train": source_only_auroc(by_stratum(train)),
    }
    assert stats["stratum_only_auroc"]["train"] < stats["stratum_only_auroc"]["pool"]
    listed = stats["balance"]["strata"]
    assert sum(entry["ai"] + entry["human"] for entry in listed) == len(frame)
    sides = {entry["side"] for entry in listed}
    assert sides == {"train", "dev", "test", "auth-pairs"}
    for entry in listed:
        rows = frame[(frame["test_set"].fillna("train") == entry["side"]) & (frame["stratum"] == entry["stratum"])]
        assert (entry["ai"], entry["human"]) == (int(rows["label"].sum()), int((rows["label"] == 0).sum()))


def test_auth_pairs_rows_are_never_training_rows(authorship):
    frame, stats = _build(authorship)
    pairs, train = frame[frame["test_set"] == "auth-pairs"], frame[frame["test_set"].isna()]
    entry = stats["test_sets"]["auth-pairs"]
    assert (entry["n_pos"], entry["n_neg"], entry["groups"], len(pairs)) == (21, 7, 3, 28)
    assert entry["variants"] == {"cap5": {"n_pos": 17, "n_neg": 7}} and "folds" not in entry
    assert not set(pairs["example_id"]) & set(train["example_id"]) and (pairs["fold"] == -1).all()
    assert set(train["source"]) <= set(authorship.data.train_sources)
    assert (pairs["stratum"].str.len() > 0).all()


def test_a_balanced_build_is_the_same_every_time(authorship):
    first, _ = _build(authorship)
    second, _ = _build(authorship)
    pd.testing.assert_frame_equal(first, second)


def test_recipes_without_balance_have_an_empty_stratum_and_no_balance_stats(env):
    frame, stats = _build(recipe.load("t2-mb"))
    assert (frame["stratum"] == "").all() and frame["stratum"].dtype == "string"
    assert stats["balance"] is None and stats["stratum_only_auroc"] is None and "balance" not in stats["recipe"]


def test_the_strata_config_is_in_a_balanced_recipes_hash_only(authorship, tmp_path, monkeypatch):
    others = {name: examples.examples_hash(recipe.load(name), "split") for name in ("t2-mb", "t3-la")}
    before = examples.examples_hash(authorship, "split")
    shutil.copytree(REPO / "configs", tmp_path / "configs")
    config = tmp_path / "configs" / "strata" / "v1.toml"
    config.write_text(config.read_text().replace('cutoff = "2022-11-30"', 'cutoff = "2023-03-14"'))
    monkeypatch.setattr(rogue_examples, "CONFIG_DIR", tmp_path / "configs")
    assert strata.load_config()["cutoff"] == "2023-03-14"
    assert examples.examples_hash(authorship, "split") != before
    assert {name: examples.examples_hash(recipe.load(name), "split") for name in others} == others
