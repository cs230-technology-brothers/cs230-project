import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # What's in our networks?

    This notebook pretty-prints our neural networks so you can ensure that our report is correct.
    """)


@app.cell
def _():
    import rogue_authorship.config
    import rogue_authorship.config as config
    import rogue_authorship.models.char_cnn

    return config, rogue_authorship


@app.cell
def _():
    from rogue_authorship.release import ensure_run

    return (ensure_run,)


@app.cell
def _():
    import torch

    return (torch,)


@app.cell
def _():
    from rogue_authorship.models import nets

    return (nets,)


@app.cell
def _():
    import copy

    return (copy,)


@app.cell
def _():
    from rogue_authorship.config import CONFIGS

    return (CONFIGS,)


@app.cell
def _():
    from torchview import draw_graph

    return (draw_graph,)


@app.cell
def _():
    import transformers

    return (transformers,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Plot ByteClassifier
    """)


@app.cell
def _(config, rogue_authorship):
    def load_spec(spec_path):
        flat = config.flat(config.load(spec_path))
        spec = rogue_authorship.models.char_cnn.spec_of(flat)
        return spec

    return (load_spec,)


@app.cell
def _(nets):
    def load_classifier(spec: dict) -> nets.ByteClassifier:
        return nets.ByteClassifier(spec)

    return (load_classifier,)


@app.cell
def _(CONFIGS, load_classifier, load_spec):
    char_cnn_spec = load_spec(CONFIGS / "char_cnn.toml")
    char_cnn = load_classifier(char_cnn_spec)
    char_cnn
    return (char_cnn,)


@app.cell
def _(CONFIGS, load_classifier, load_spec):
    char_cnn_slim_spec = load_spec(CONFIGS / "cnn_rnn" / "slim.toml")
    char_cnn_slim = load_classifier(char_cnn_slim_spec)
    char_cnn_slim
    return char_cnn_slim, char_cnn_slim_spec


@app.cell
def _(char_cnn, char_cnn_slim_spec, nets):
    ids, mask = nets.encode(["cd", "ls -l", "pwd"], max_bytes=char_cnn_slim_spec["embed_dim"])
    char_cnn(ids, mask)
    return ids, mask


@app.cell
def _(torch):
    emb = torch.nn.Embedding(257, 4, padding_idx=0)
    return (emb,)


@app.cell
def _(emb, torch):
    emb(torch.tensor([0, 1, 2, 3, 4, 5, 6]))


@app.cell
def _(ids, mask):
    ids, mask


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## char-cnn
    """)


@app.cell
def _(char_cnn, copy, draw_graph, ids, mask):
    _model_graph = draw_graph(copy.deepcopy(char_cnn), input_data=(ids, mask), device="cpu", expand_nested=True)
    _model_graph.visual_graph


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## char-cnn-slim
    """)


@app.cell
def _(char_cnn_slim, copy, draw_graph, ids, mask):
    _model_graph = draw_graph(
        copy.deepcopy(char_cnn_slim),
        input_data=(ids, mask),
        device="cpu",
        expand_nested=True,
    )
    _model_graph.visual_graph


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Plot DistilBERT
    """)


@app.cell
def _(CONFIGS, config):
    distilbert_spec_flat = config.flat(config.load(CONFIGS / "distilbert.toml"))
    return (distilbert_spec_flat,)


@app.cell
def _(ensure_run):
    distilbert_run = "20261127-135749"
    distilbert_run_dir = ensure_run(f"authorship-{distilbert_run}")
    return (distilbert_run_dir,)


@app.cell
def _(distilbert_run_dir, transformers):
    _run_dir = distilbert_run_dir / "commands__distilbert_distilbert-base-cased"
    tokenizer = transformers.AutoTokenizer.from_pretrained(_run_dir)
    distilbert = transformers.AutoModelForSequenceClassification.from_pretrained(_run_dir, use_safetensors=True)
    return distilbert, tokenizer


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## pytorch model
    """)


@app.cell
def _(distilbert):
    distilbert


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Num parameters
    """)


@app.cell
def _(distilbert):
    params = [p.numel() for p in distilbert.parameters() if p.requires_grad]
    print("Num parameters:", distilbert.num_parameters())
    print("Trainable parameters:", sum(params))


@app.cell
def _(distilbert_spec_flat, tokenizer):
    enc = tokenizer(
        ["cd", "ls", "pwd"],
        padding=True,
        max_length=distilbert_spec_flat["MAX_LEN"],
        truncation=True,
        return_tensors="pt",
    )
    enc
    return (enc,)


@app.cell
def _(mo):
    mo.md(r"""
    ## What the model looks like
    """)


@app.cell
def _(copy, distilbert, draw_graph, enc):
    _model_graph = draw_graph(
        copy.deepcopy(distilbert),
        input_data=(enc["input_ids"], enc["attention_mask"]),
        device="cpu",
        expand_nested=True,
    )
    _model_graph.visual_graph


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
