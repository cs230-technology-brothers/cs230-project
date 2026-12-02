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


@app.cell
def _():
    from rogue_authorship.models import nets

    return (nets,)


@app.cell
def _():
    from pathlib import Path

    return (Path,)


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
def _(Path, config, nets, rogue_authorship):
    def load_classifier(spec_path: Path) -> nets.ByteClassifier:
        flat = config.flat(config.load(spec_path))
        spec = rogue_authorship.models.char_cnn.spec_of(flat)
        return nets.ByteClassifier(spec)

    return (load_classifier,)


@app.cell
def _(CONFIGS, load_classifier):
    char_cnn = load_classifier(CONFIGS / 'char_cnn.toml').to_empty(device='cpu')
    char_cnn
    return (char_cnn,)


@app.cell
def _(CONFIGS, load_classifier):
    char_cnn_slim = load_classifier(CONFIGS / 'cnn_rnn' / 'slim.toml')
    char_cnn_slim


@app.cell
def _(char_cnn, nets):
    ids, mask = nets.encode(['cd', 'ls'], max_bytes=1024)
    char_cnn(ids, mask)
    return ids, mask


@app.cell
def _(char_cnn, draw_graph, ids, mask):
    model_graph = draw_graph(
        char_cnn, 
        input_data=(ids, mask), 
        device="meta",
        hide_inner_tensors=True,
        hide_module_functions=True
    )
    model_graph.visual_graph


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
