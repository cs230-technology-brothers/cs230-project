import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import rogue_authorship.models.char_cnn
    import rogue_authorship.config
    import rogue_authorship.config as config

    return config, rogue_authorship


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
    from pathlib import Path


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
    import tomllib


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
    char_cnn_spec = load_spec(CONFIGS / 'char_cnn.toml')
    char_cnn = load_classifier(char_cnn_spec)
    char_cnn
    return (char_cnn,)


@app.cell
def _(CONFIGS, load_classifier, load_spec):
    char_cnn_slim_spec = load_spec(CONFIGS / 'cnn_rnn' / 'slim.toml')
    char_cnn_slim = load_classifier(char_cnn_slim_spec)
    char_cnn_slim
    return (char_cnn_slim_spec,)


@app.cell
def _(char_cnn, char_cnn_slim_spec, nets):
    ids, mask = nets.encode(['cd asdf', 'ls'], max_bytes=char_cnn_slim_spec["embed_dim"])
    char_cnn(ids, mask)
    return ids, mask


@app.cell
def _(torch):
    emb = torch.nn.Embedding(257, 4, padding_idx=0)
    return (emb,)


@app.cell
def _(emb, torch):
    emb(torch.tensor([0,1,2,3,4,5,6]))


@app.cell
def _(ids, mask):
    ids, mask


@app.cell
def _(char_cnn, copy, draw_graph, ids, mask):
    model_graph = draw_graph(
        copy.deepcopy(char_cnn), 
        input_data=(ids, mask), 
        device="cpu",
        expand_nested=True,
        save_graph=True
    )
    model_graph.visual_graph


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
