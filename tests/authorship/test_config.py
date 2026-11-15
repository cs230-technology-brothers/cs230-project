import json
import tomllib

import pytest

from rogue_authorship import config as cfg
from rogue_authorship import models

DISTILBERT = cfg.CONFIGS / "distilbert.toml"
RELEASE = cfg.CONFIGS / "release-20261114-153013.toml"


def write(path, text):
    path.write_text(text)
    return path


def test_extends_merges_tables_and_replaces_values(tmp_path):
    write(tmp_path / "base.toml", 'name = "b"\nseed = 0\n[a]\nx = 1\ny = [1, 2]\n[a.t]\np = 1\nq = 2\n')
    child = write(tmp_path / "child.toml", 'extends = "base.toml"\nname = "c"\n[a]\ny = [3]\n[a.t]\nq = 5\n')
    assert cfg.read(child) == {"name": "c", "seed": 0, "a": {"x": 1, "y": [3], "t": {"p": 1, "q": 5}}}


def test_set_parses_toml_values():
    config = {"a": {"x": 1}}
    assert cfg.apply_set(config, "a.x=2")["a"]["x"] == 2
    assert cfg.apply_set(config, "a.lr=1e-5")["a"]["lr"] == 1e-5
    assert cfg.apply_set(config, "a.n=[16, 64]")["a"]["n"] == [16, 64]
    assert cfg.apply_set(config, "a.on=true")["a"]["on"] is True
    assert cfg.apply_set(config, "a.model=bert-base-uncased")["a"]["model"] == "bert-base-uncased"
    assert cfg.apply_set(config, "b.c.d=1")["b"] == {"c": {"d": 1}}
    assert cfg.apply_set(config, "seed=3")["seed"] == 3
    assert config == {"a": {"x": 1}}  # not modified
    with pytest.raises(cfg.ConfigError, match="section.key=value"):
        cfg.apply_set(config, "a.x")

    """distilbert.toml has run 20261114-153013's settings; release-20261114-153013.toml adds the tables it read."""


def test_distilbert_matches_the_release_run_config():
    """configs/authorship/distilbert.toml is run 20261114-153013's config (the old notebook's config.json keys)."""
    flat = json.loads(json.dumps(cfg.flat(cfg.load(DISTILBERT))))
    legacy = list(cfg.FLAT.values())
    assert list(flat)[: len(legacy)] == legacy
    assert {k: flat[k] for k in ["SEED", "WINDOW", "MAX_CMD_CHARS", "MAX_WINDOW_CHARS", "MAX_LEN", "MASK"]} == {
        "SEED": 0,
        "WINDOW": 20,
        "MAX_CMD_CHARS": 300,
        "MAX_WINDOW_CHARS": 600,
        "MAX_LEN": 256,
        "MASK": True,
    }
    assert flat["BASE_MODEL"] == "distilbert-base-cased" and flat["MAX_AI_TRAJECTORIES"] == 20000
    assert flat["FRACTIONS"] == {"train": 0.8, "dev": 0.1, "test": 0.1} and flat["NGRAMS"] == [1, 5]
    assert flat["K"] == [*range(1, 21), 30, 50, 100, 200] and flat["SETFIT_N"] == [64]
    assert flat["MODELS_KINDS"] == ["probes", "tfidf", "hf_classifier", "setfit"]
    assert "sources" not in flat and "DATA_SOURCES" not in flat  # config.json's `sources` is computed (COMPUTED)
    # the template reads every table; the release's config pins the tables the release read
    assert cfg.sources(cfg.load(DISTILBERT)) is None and cfg.sources(cfg.load(cfg.SMOKE)) is None
    release = cfg.load(RELEASE)
    assert cfg.sources(release) == RELEASE_SOURCES  # the release's views on a clone with more tables
    assert cfg.differences(cfg.load(DISTILBERT), release) == ["data.sources"]


def test_sources_must_be_a_list_of_strings():
    with pytest.raises(cfg.ConfigError, match=r'data\.sources must be a list of strings or "none", got \[1\]'):
        cfg.load(DISTILBERT, ["data.sources=[1]"])
    with pytest.raises(cfg.ConfigError, match=r"data\.sources must be a list of strings"):
        cfg.load(DISTILBERT, ['data.sources="nl2bash"'])


RELEASE_SOURCES = [  # run 20261114-153013's config.json `sources`
    *[
        "dataclaw_claude_code",
        "dcagent_nl2bash_traces",
        "edurange_fie2024",
        "jetbrains_swesmith",
        "kwai_klear_swesmith",
    ],
    *["kypo_process_mining", "labeled_bashbench", "linuxarena_eval_aware", "linuxarena_public"],
    *["litecoder_terminal_sft", "monitoringbench", "muni_kypo_commands", "nemotron_terminal_corpus", "nl2bash"],
    *["nl2sh_alfa", "open_swe_traces", "scopejudge", "stackexchange_seed_answers", "termgrade", "terminal_wrench"],
    *["terminalbench2_trajectories", "terminalbench_oracles"],
]


def test_smoke_flag_equals_smoke_config():
    smoke = cfg.load(cfg.SMOKE)
    flagged = cfg.load(DISTILBERT, smoke=True)
    assert cfg.differences(smoke, flagged) == []
    assert smoke["name"] == flagged["name"] == "distilbert-smoke"
    flat = cfg.flat(smoke)
    assert flat["SMOKE"] is True and flat["MAX_STEPS"] == 20 and flat["SETFIT_N"] == [16] and flat["N_BOOT"] == 100
    assert flat["FINETUNE_EPOCHS"] == flat["PRETRAIN_EPOCHS"] == 1


def test_nullable_and_new_sections():
    config = cfg.load(DISTILBERT, ["encoder.base_model=none", "data.max_ai_trajectories=none", "data.sources=none"])
    flat = cfg.flat(config)
    assert flat["BASE_MODEL"] is None and flat["MAX_AI_TRAJECTORIES"] is None and cfg.sources(config) is None
    assert "base_model" not in cfg.normalized(config)["encoder"]  # TOML has no null
    config = cfg.load(DISTILBERT, ["probes.cutoff=3"])  # a kind's own table becomes SECTION_KEY
    assert cfg.flat(config)["PROBES_CUTOFF"] == 3


@pytest.mark.parametrize(
    ("sets", "error"),
    [
        (["bogus.x=1"], "unknown sections bogus"),
        (["finetune.epoch=3"], "unknown keys finetune.epoch"),
        (['models.kinds=["probes", "cnn"]'], "unknown model kinds cnn"),
        (['models.serve="setfit"', 'models.kinds=["tfidf"]'], "serve"),
        (["seed=1.5"], "seed must be an integer"),
        (['pipeline="other"'], "pipeline must be"),
        (['data.sources=["nl2bash", "nl2bash"]'], "distinct sources"),
        (["data.sources=[]"], "distinct sources"),
        (['data.sources=["nl2bash", "sead_sft"]'], "baseline sources, which are never read: sead_sft"),
    ],
)
def test_validation_errors(sets, error):
    with pytest.raises(cfg.ConfigError, match=error):
        cfg.load(DISTILBERT, sets)


def test_missing_key(tmp_path):
    text = DISTILBERT.read_text().replace("max_len = 256", "")
    with pytest.raises(cfg.ConfigError, match="lacks encoder.max_len"):
        cfg.load(write(tmp_path / "x.toml", text))


def test_resolved_toml_round_trips(tmp_path):
    config = cfg.load(cfg.SMOKE)
    cfg.write_resolved(tmp_path, config)
    again = tomllib.loads((tmp_path / "config.resolved.toml").read_text())
    assert again == cfg.normalized(config)
    assert cfg.differences(again, config) == []
    assert cfg.load(tmp_path / "config.resolved.toml", []) == again  # a resolved config is a config


def test_resume_refuses_a_different_config(tmp_path):
    config = cfg.load(cfg.SMOKE)
    cfg.write_resolved(tmp_path, config)
    cfg.check_resume(tmp_path, config)  # same: fine
    cfg.check_resume(tmp_path, cfg.apply_set(config, 'description="other words"'))  # descriptions may change
    with pytest.raises(cfg.ConfigError, match=r"finetune\.lr"):
        cfg.check_resume(tmp_path, cfg.apply_set(config, "finetune.lr=1e-4"))


def test_resume_of_a_notebook_run_compares_flat_keys(tmp_path):
    config = cfg.load(cfg.SMOKE)
    (tmp_path / "config.json").write_text(json.dumps(cfg.flat(config) | {"git": "old", "masks": []}))
    cfg.check_resume(tmp_path, config)
    with pytest.raises(cfg.ConfigError, match="MAX_LEN"):
        cfg.check_resume(tmp_path, cfg.apply_set(config, "encoder.max_len=128"))
    with pytest.raises(cfg.ConfigError, match="masks"):
        cfg.check_computed(tmp_path, {"masks": [["x", None]], "git": "new"})


def test_resume_reads_a_missing_scrubber_or_cap_as_off(tmp_path):
    config = cfg.load(cfg.SMOKE)
    old = cfg.flat(config) | {"masks": []}
    del old["MAX_AI_TRAJECTORIES"]
    (tmp_path / "config.json").write_text(json.dumps(old))
    with pytest.raises(cfg.ConfigError, match="MAX_AI_TRAJECTORIES"):
        cfg.check_resume(tmp_path, config)
    cfg.check_resume(tmp_path, cfg.apply_set(config, "data.max_ai_trajectories=none"))
    with pytest.raises(cfg.ConfigError, match="SCRUBBER_VERSION"):
        cfg.check_computed(tmp_path, {"SCRUBBER_VERSION": "scrub-1d306be4c3ac", "masks": []})
    cfg.check_computed(tmp_path, {"SCRUBBER_VERSION": None, "masks": []})


def test_flat_reads_an_absent_serve_as_none():
    config = cfg.load(cfg.SMOKE)
    del config["models"]["serve"]
    assert cfg.flat(config)["MODELS_SERVE"] is None


def test_registry():
    assert set(models.KINDS) == {"probes", "tfidf", "hf_classifier", "setfit"}
    for kind in models.KINDS:
        assert models.get(kind).kind == kind
    with pytest.raises(ValueError, match="unknown model kind"):
        models.get("cnn")
    flat = cfg.flat(cfg.load(DISTILBERT))
    names = [(m.kind, m.unit, m.name) for m in models.instances(flat, flat["MODELS_KINDS"])]
    assert ("tfidf", "commands", "tfidf") in names and ("probes", "windows", "length") in names
    assert ("hf_classifier", "windows", models.get("hf_classifier").names(flat)[1][1]) in names
    assert ("hf_classifier", "commands", "distilbert_distilbert-base-cased") in names
    assert ("setfit", "windows", "setfit64_distilbert-base-cased") in names
    assert len(names) == 2 * 5 + 2 + 2 + 1


@pytest.mark.parametrize(
    ("assignment", "error"),
    [
        ("data.smoke=False", r"data\.smoke must be a boolean \(TOML booleans are lowercase"),
        ("data.mask=1", r"data\.mask must be a boolean"),
        ("encoder.max_len=1.5", r"encoder\.max_len must be an integer"),
        ("finetune.lr=fast", r"finetune\.lr must be a number, got 'fast'; --set values are TOML"),
        ("setfit.n=64", r"setfit\.n must be a list of integers"),
        ('setfit.n=["64"]', r"setfit\.n must be a list of integers"),
        ("data.eval_only=[1]", r"data\.eval_only must be a list of strings"),
        ("data.max_ai_trajectories=lots", r'must be an integer or "none"'),
        ("data.fractions.train=yes", r"data\.fractions\.train must be a number"),
    ],
)
def test_set_values_are_type_checked(assignment, error):
    with pytest.raises(cfg.ConfigError, match=error):
        cfg.load(DISTILBERT, [assignment])


@pytest.mark.parametrize(
    ("assignment", "error"),
    [
        ("data.fractions.train=0.9", r"data\.fractions must sum to 1, not 1\.1"),
        ("data.fractions={train = 0.9, test = 0.1}", r"must give train, dev and test"),
        ("data.fractions={train = 1.2, dev = -0.1, test = -0.1}", r"none below 0"),
        ("data.window=1", r"data\.window must be at least 2"),
        ("data.max_ai_trajectories=-5", r"data\.max_ai_trajectories must be at least 1"),
        ("data.max_cmd_chars=0", r"data\.max_cmd_chars must be at least 1"),
        ("data.smoke_frac=7", r"data\.smoke_frac must be in"),
        ("eval.max_fpr=5", r"eval\.max_fpr must be in"),
    ],
)
def test_values_out_of_range_are_refused(assignment, error):
    with pytest.raises(cfg.ConfigError, match=error):
        cfg.load(DISTILBERT, [assignment])


@pytest.mark.parametrize("assignment", ["data.max_ai_trajectories=none", "models.serve=none", "data.sources=none"])
def test_range_checks_accept_a_resolved_config_without_nulls(tmp_path, assignment):
    """config.resolved.toml drops null keys; loading it back must not trip over the missing ones."""
    config = cfg.load(DISTILBERT, [assignment])
    cfg.write_resolved(tmp_path, config)
    assert cfg.load(tmp_path / "config.resolved.toml", []) == cfg.normalized(config)


def test_type_check_allows_numbers_none_and_new_keys():
    config = cfg.load(
        DISTILBERT,
        ["finetune.lr=1", "data.max_ai_trajectories=none", "models.serve=none", "probes.cutoff=3", "data.smoke=true"],
    )
    assert config["finetune"]["lr"] == 1 and config["data"]["smoke"] is True
    lb = cfg.CONFIGS / "liu_buford.toml"
    assert cfg.load(lb, ["encoder.base_model=none"])["encoder"]["base_model"] == "none"
    with pytest.raises(cfg.ConfigError, match=r"few_shot\.seeds must be a list of integers"):
        cfg.load(lb, ["few_shot.seeds=0"])


def test_extends_cycle_is_refused(tmp_path):
    write(tmp_path / "a.toml", 'extends = "b.toml"\nname = "a"\n')
    write(tmp_path / "b.toml", 'extends = "a.toml"\nname = "b"\n')
    with pytest.raises(cfg.ConfigError, match=r"`extends` cycle: a\.toml -> b\.toml -> a\.toml"):
        cfg.read(tmp_path / "a.toml")
    write(tmp_path / "self.toml", 'extends = "self.toml"\n')
    with pytest.raises(cfg.ConfigError, match="cycle"):
        cfg.read(tmp_path / "self.toml")


@pytest.mark.parametrize("kind", ["setfit", "probes"])
def test_served_kind_must_ship_a_model_per_unit(kind):
    """setfit has windows models only and no files() (its head is a pickle); probes save nothing."""
    with pytest.raises(cfg.ConfigError, match=f"serve = '{kind}' must give each of commands, windows exactly one"):
        cfg.load(DISTILBERT, [f"models.serve={kind}"])
    assert cfg.load(DISTILBERT, ["models.serve=tfidf"])["models"]["serve"] == "tfidf"


def test_pickle_free_kinds():
    assert {k for k in models.KINDS if models.get(k).pickle_free} == {"hf_classifier"}


def test_config_json_keeps_the_first_sessions_provenance(tmp_path):
    config = cfg.load(cfg.SMOKE)
    cfg.write_flat(tmp_path, config, {"git": "first", "code_sha256": {"views": "a"}, "masks": []})
    flat = cfg.write_flat(tmp_path, config, {"git": "second", "code_sha256": {"views": "b"}, "masks": []})
    assert flat["git"] == "first" and flat["code_sha256"] == {"views": "a"}
    assert json.loads((tmp_path / "config.json").read_text())["git"] == "first"
