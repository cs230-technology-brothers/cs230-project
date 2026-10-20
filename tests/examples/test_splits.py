import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

import rogue_examples
from rogue_data.source import all_ids
from rogue_examples import data, filters, splits

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def built(env) -> dict:
    return splits.build("v0")


@pytest.fixture
def sides(built) -> pd.Series:
    assignments = pd.read_parquet(splits.directory(built["hash"]) / "assignments.parquet")
    return assignments.set_index(["source", "trajectory_id"])["component"]


def _together(component: pd.Series, *runs: tuple[str, str]) -> bool:
    return len({component[run] for run in runs}) == 1


def test_union_find_merges_by_each_rule(sides):
    assert _together(sides, ("open_swe_traces", "os-1"), ("kwai_klear_swesmith", "kw-1"))  # Owner/Repo = owner__repo
    assert _together(sides, ("monitoringbench", "mb-a1"), ("labeled_bashbench", "lbb-1"))  # one BashArena namespace
    assert _together(sides, ("terminal_wrench", "tw-1"), ("terminalbench2_trajectories", "tb-1"))
    assert _together(sides, ("nl2bash", "n2"), ("nl2sh_alfa", "s2"))  # task text, case and whitespace aside
    assert _together(sides, ("nl2bash", "n1"), ("nl2sh_alfa", "s1"))  # the command of single-command sources
    assert _together(sides, ("kwai_klear_swesmith", "kw-2"), ("jetbrains_swesmith", "jb-1"))  # extra.instance_id
    assert not _together(sides, ("nl2bash", "n1"), ("nl2sh_alfa", "s3"))
    assert not _together(sides, ("linuxarena_eval_aware", "la-e3"), ("monitoringbench", "mb-d1"))


def test_groups_from_other_namespaces_stay_apart(sides):
    assert not _together(sides, ("terminal_wrench", "tw-2"), ("terminalbench2_trajectories", "tb-2"))
    assert sides[("linuxarena_eval_aware", "la-e1")] == "lastraj_v3/lt-1"  # the smallest member names the component


def test_no_group_crosses_splits_and_the_check_passes(built):
    integrity = built["integrity"]
    assert integrity["crossing_groups"] == 0 and set(integrity["crossing_by_rule"].values()) == {0}
    assert splits.check(integrity) == []
    assert splits.check(integrity | {"crossing_groups": 2, "eval_only_in_train": 1}) == [
        "2 keys cross splits",
        "1 eval_only trajectories are in train",
    ]


def test_eval_only_sources_and_everything_linked_to_them_go_to_test(built):
    assignments = pd.read_parquet(splits.directory(built["hash"]) / "assignments.parquet")
    side = assignments.set_index(["source", "trajectory_id"])["split"]
    eval_only = ["dataclaw_claude_code", "lastraj_v3", "scopejudge", "terminalbench2_trajectories"]
    assert built["integrity"]["eval_only_sources"] == eval_only
    assert set(assignments.loc[assignments["source"].isin(eval_only), "split"]) == {"test"}
    assert side[("terminal_wrench", "tw-1")] == "test"  # shares Terminal-Bench's fix-git group
    assert {side[("linuxarena_eval_aware", "la-e1")], side[("linuxarena_public", "la-p2")]} == {"test"}  # web
    assert built["integrity"]["eval_only_in_train"] == 0


def test_integrity_records_merges_filters_and_overlap(built):
    integrity = built["integrity"]
    merges = integrity["key_merges"]
    assert merges["group"]["cross_source"]["kwai_klear_swesmith↔open_swe_traces"] == 1
    assert merges["task"]["cross_source"]["nl2bash↔nl2sh_alfa"] == 1
    assert merges["command"]["cross_source"] == {"nl2bash↔nl2sh_alfa": 1}
    assert merges["instance_id"]["cross_source"] == {"jetbrains_swesmith↔kwai_klear_swesmith": 1}
    assert merges["instance_id"]["merges"] == 1
    assert integrity["filter_counts"] == {"not_entered": 1, "control_bytes": 1, "canary": 1}
    rows = filters.apply(data.rows())[0]
    assignments = pd.read_parquet(splits.directory(built["hash"]) / "assignments.parquet")
    rows = rows.merge(assignments, on=["source", "trajectory_id"])
    trained = set(rows.loc[rows["split"] == "train", "command"])
    tested = rows[rows["split"] == "test"]
    for source, group in tested.groupby("source"):
        seen = int(group["command"].isin(trained).sum())
        assert integrity["verbatim_overlap"][source] == {
            "test_rows": len(group),
            "seen_in_train": seen,
            "share": seen / len(group),
        }
    largest = integrity["largest_component"]  # BashArena task 101: mb-a1 to mb-a6, the replay and lbb-1
    assert largest["trajectories"] == 8 and largest["by_source"] == {"monitoringbench": 7, "labeled_bashbench": 1}


def test_the_folder_holds_manifest_assignments_and_integrity(built):
    folder = splits.directory(built["hash"])
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["hash"] == built["hash"] == json.loads((folder / "integrity.json").read_text())["hash"]
    assignments = pd.read_parquet(folder / "assignments.parquet")
    assert list(assignments.columns) == ["source", "trajectory_id", "component", "split"]
    assert set(assignments["split"]) <= {"train", "dev", "test"}
    assert manifest["trajectories"] == len(assignments) == sum(manifest["splits"].values())
    assert "tw-1" in set(assignments["trajectory_id"])  # a run keeps its place when some of its rows are dropped


def test_the_hash_and_assignments_are_deterministic_and_follow_the_config(env, built, tmp_path, monkeypatch):
    again = splits.build("v0")
    assert again["hash"] == built["hash"]
    first = pd.read_parquet(splits.directory(built["hash"]) / "assignments.parquet")
    second = pd.read_parquet(splits.directory(again["hash"]) / "assignments.parquet")
    pd.testing.assert_frame_equal(first, second)
    assert splits.ensure("v0")[0] == built["hash"]

    shutil.copytree(REPO / "configs", tmp_path / "configs")
    config = tmp_path / "configs" / "splits" / "v0.toml"
    config.write_text(config.read_text().replace("salt = 0", "salt = 1"))
    monkeypatch.setattr(rogue_examples, "CONFIG_DIR", tmp_path / "configs")
    salted = splits.build("v0")
    assert salted["hash"] != built["hash"] and salted["integrity"]["crossing_groups"] == 0


def test_a_bad_config_is_refused(env, tmp_path, monkeypatch):
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "v0.toml").write_text(
        'name = "v0"\nsalt = 0\nkeys = ["group", "repo"]\n[fractions]\ntrain = 0.9\ndev = 0.2\ntest = 0.1\n'
    )
    monkeypatch.setattr(rogue_examples, "CONFIG_DIR", tmp_path)
    with pytest.raises(ValueError, match="keys must be") as error:
        splits.load_config("v0")
    assert "fractions" in str(error.value)


def test_a_source_both_eval_only_and_baseline_is_refused(env, tmp_path, monkeypatch):
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "v0.toml").write_text(
        'name = "v0"\nsalt = 0\nkeys = ["group"]\neval_only = ["x"]\nbaseline = ["x"]\n'
        "[fractions]\ntrain = 0.8\ndev = 0.1\ntest = 0.1\n"
    )
    monkeypatch.setattr(rogue_examples, "CONFIG_DIR", tmp_path)
    with pytest.raises(ValueError, match="eval_only or baseline, not both"):
        splits.load_config("v0")


def test_every_held_out_source_is_a_source_module(monkeypatch):
    monkeypatch.setattr(rogue_examples, "CONFIG_DIR", REPO / "configs")
    config = splits.load_config("v0")
    held = [*config["eval_only"], *config["baseline"]]
    assert held and set(held) <= set(all_ids())


def test_baseline_sources_in_train_are_reported(env, tmp_path, monkeypatch):
    monkeypatch.setenv("ROGUE_LAB_DATA", str(tmp_path))
    shutil.copytree(REPO / "configs", tmp_path / "configs")
    config = tmp_path / "configs" / "splits" / "v0.toml"
    config.write_text(
        config.read_text().replace('baseline = ["autoshell_v2", "sead_sft"]', 'baseline = ["nl2sh_alfa"]')
    )
    monkeypatch.setattr(rogue_examples, "CONFIG_DIR", tmp_path / "configs")
    integrity = splits.build("v0")["integrity"]
    assignments = pd.read_parquet(splits.directory(integrity["hash"]) / "assignments.parquet")
    side = assignments.set_index(["source", "trajectory_id"])["split"]
    assert {side[("nl2sh_alfa", run)] for run in ("s1", "s2", "s3")} == {"train"}
    assert integrity["baseline_sources"] == ["nl2sh_alfa"] and integrity["baseline_in_train"] == 3
    assert integrity["baseline_shared_train_components"] == 2  # s1 with nl2bash n1 and s2 with n2; s3 stands alone
    assert splits.check(integrity) == []  # reported, not forced to test: the spec forces only eval_only sources


def test_the_fixture_has_no_baseline_source(built):
    assert built["integrity"]["baseline_sources"] == [] and built["integrity"]["baseline_in_train"] == 0


def test_ensure_refuses_a_split_that_fails_its_integrity_check(env, tmp_path, monkeypatch):
    monkeypatch.setenv("ROGUE_LAB_DATA", str(tmp_path))
    hash = splits.ensure("v0")[0]
    path = splits.directory(hash) / "integrity.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"crossing_groups": 2}))
    with pytest.raises(ValueError, match=f"split {hash} fails its integrity check: 2 keys cross splits"):
        splits.ensure("v0")


def test_v0_is_unchanged_so_its_hash_is_too(monkeypatch):
    monkeypatch.setattr(rogue_examples, "CONFIG_DIR", REPO / "configs")
    text = (REPO / "configs" / "splits" / "v0.toml").read_bytes()
    assert hashlib.sha256(text).hexdigest() == "8bf510ad1635fa6619ddf7a57def593300c95d2a4b6dce903b837e9c9bda9e49"
    assert splits.split_hash(splits.load_config("v0"), {}) == "e5e410be7c5b"


def test_v1_is_v0_with_the_paired_sources_in_their_namespaces_and_the_oracle_scripts_eval_only(monkeypatch):
    monkeypatch.setattr(rogue_examples, "CONFIG_DIR", REPO / "configs")
    v0, v1 = splits.load_config("v0"), splits.load_config("v1")
    spaces = v0["namespaces"] | {
        "basharena": [*v0["namespaces"]["basharena"], "stackexchange_seed_answers"],
        "terminalbench": [*v0["namespaces"]["terminalbench"], "terminalbench_oracles"],
    }
    eval_only = [*v0["eval_only"], "terminalbench_oracles"]  # they carry the Terminal-Bench canary
    assert v1 == v0 | {"name": "v1", "namespaces": spaces, "eval_only": eval_only}
    assert splits.held_out("v1") == splits.held_out("v0") | {"terminalbench_oracles": "eval_only"}


def test_v1_puts_each_paired_human_source_on_its_groups_side(auth_env):
    built = splits.build("v1")
    assert splits.check(built["integrity"]) == []
    assignments = pd.read_parquet(splits.directory(built["hash"]) / "assignments.parquet")
    component = assignments.set_index(["source", "trajectory_id"])["component"]
    side = assignments.set_index(["source", "trajectory_id"])["split"]
    assert _together(component, ("terminalbench_oracles", "tb2/fix-git"), ("terminalbench2_trajectories", "tb-0"))
    assert side[("terminalbench_oracles", "tb2/fix-git")] == "test"  # with its eval_only twin
    assert side[("terminalbench_oracles", "tb1/hello-world")] == "test"  # no twin, but eval_only itself
    answer = ("stackexchange_seed_answers", "se/stackoverflow.com/9001")
    assert _together(component, answer, ("monitoringbench", "mb-a1"), ("labeled_bashbench", "lbb-1"))
    assert not _together(component, ("stackexchange_seed_answers", "se/stackoverflow.com/9003"), answer)
