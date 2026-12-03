import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Make figures for the report

    Just getting the general look and feel of the figures out there.

    It is useful to do this in a Marimo notebook so you can micromanage
    the crap out of how a plot looks and hit ctrl+enter (cmd+enter on mac) repeatedly to see it update.
    """)


@app.cell
def _():
    import pandas as pd
    import plotly.express as px

    return pd, px


@app.cell
def _():
    import plotly.graph_objects as go

    return (go,)


@app.cell
def _():
    from rogue_authorship.release import ROOT, RUNS_DIR, ensure_run

    return ROOT, RUNS_DIR, ensure_run


@app.cell
def _(ROOT):
    final_report_dir = ROOT.parent / "cs230-final-report"
    if final_report_dir.is_dir():
        figure_output_dir = final_report_dir / "figures"
        figure_output_dir.mkdir(exist_ok=True)
    else:
        figure_output_dir = ROOT / "notebooks"
    assert figure_output_dir.is_dir(), (
        f"This notebook is supposed to save figures to {figure_output_dir}, which doesn't exist"
    )
    return (figure_output_dir,)


@app.cell
def _():
    runs_to_download = ["authorship-20261127-135749", "authorship-char_cnn-20261128-s0", "authorship-cnn_rnn-slim-s0"]
    return (runs_to_download,)


@app.cell
def _(ensure_run, runs_to_download):
    for run in runs_to_download:
        print(ensure_run(run))


@app.cell
def _(RUNS_DIR, pd):
    df_distilbert = pd.read_csv(RUNS_DIR / "20261127-135749" / "results.csv")
    return (df_distilbert,)


@app.cell
def _(RUNS_DIR, pd):
    df_cnn = pd.read_csv(RUNS_DIR / "char_cnn-20261128-s0" / "results.csv")
    return (df_cnn,)


@app.cell
def _(RUNS_DIR, pd):
    df_cnn_slim = pd.read_csv(RUNS_DIR / "cnn_rnn-slim-s0" / "results.csv")
    return (df_cnn_slim,)


@app.cell
def _(df_cnn, df_cnn_slim, df_distilbert, pd):
    df = pd.concat([df_distilbert, df_cnn, df_cnn_slim], axis=0)
    df = df[df["subset"].isin(["dev", "test", "test_matched"])]
    df = df[df["unit"] == "commands"]
    df = df.drop_duplicates()  # tfidf, length, string models are deterministic and duplicated
    return (df,)


@app.cell
def _(df):
    df


@app.cell
def _(df):
    df_models = df[df["model"].isin(["tfidf", "distilbert_distilbert-base-cased", "char_cnn", "cnn_slim"])]
    return (df_models,)


@app.cell
def _(df_models):
    df_models


@app.cell
def _():
    color_map = {
        "dev": "#a1dab4",
        "test": "#41b6c4",
        "eval_only": "#2c7fb8",
        "test_matched": "#253494",
    }

    bar_orders = {
        # Put the 'hardest' dataset bar first
        "subset": ["test_matched", "eval_only", "test", "dev"],
        "model": ["tfidf", "distilbert_distilbert-base-cased", "char_cnn", "cnn_slim"],
    }

    readable_column_labels = {
        "subset": "",
        "auroc": "AUROC",
        "model": "",
        "f1_ai": "F1",
        "f1_human": "F1",
        "fpr@fpr": "False positive rate",
        "tpr@fpr": "True positive rate",
        "tpr@f1": "True positive rate",
    }
    readable_bar_labels = {
        "tfidf": "TF-IDF",
        "distilbert_distilbert-base-cased": "DistilBERT",
        "cnn_slim": "char-cnn-slim",
        "char_cnn": "char-cnn",
    }
    return bar_orders, color_map, readable_bar_labels, readable_column_labels


@app.cell
def _(go):
    def update_layout(fig: go.Figure):
        fig.update_layout(
            width=600, legend=dict(orientation="h", yanchor="bottom", y=1.02), margin=dict(r=10), font=dict(size=17)
        )

    return (update_layout,)


@app.cell
def _(
    color_map,
    df,
    px,
    readable_bar_labels,
    readable_column_labels,
    update_layout,
):
    _fig = px.bar(
        df.sort_values(by="auroc"),
        x="model",
        y="auroc",
        color="subset",
        barmode="group",
        range_y=(0.5, 1.0),
        # category_orders=bar_orders,
        color_discrete_map=color_map,
        labels=readable_column_labels,
    )
    _fig.update_xaxes(labelalias=readable_bar_labels)
    # _fig.update_layout(title="Model performance (AUROC)")
    update_layout(_fig)
    # _fig.write_image(figure_output_dir / "auroc.pdf")
    print(_fig.__class__)
    _fig


@app.cell
def _(
    bar_orders,
    color_map,
    df_models,
    figure_output_dir,
    px,
    readable_bar_labels,
    readable_column_labels,
    update_layout,
):
    _fig = px.bar(
        df_models.sort_values(by="auroc"),
        x="model",
        y="auroc",
        color="subset",
        barmode="group",
        range_y=(0.5, 1.0),
        category_orders=bar_orders,
        color_discrete_map=color_map,
        labels=readable_column_labels,
    )
    _fig.update_xaxes(labelalias=readable_bar_labels)
    # _fig.update_layout(title="Model performance (AUROC)")
    update_layout(_fig)
    _fig.write_image(figure_output_dir / "auroc.pdf")
    print(_fig.__class__)
    _fig


@app.cell
def _(
    bar_orders,
    color_map,
    df_models,
    figure_output_dir,
    px,
    readable_bar_labels,
    readable_column_labels,
):
    _metric = "f1_ai"
    _fig = px.bar(
        df_models.sort_values(by=_metric),
        x="model",
        y=_metric,
        color="subset",
        barmode="group",
        range_y=(0.5, 1),
        category_orders=bar_orders,
        color_discrete_map=color_map,
        labels=readable_column_labels,
    )
    _fig.update_xaxes(labelalias=readable_bar_labels)
    _fig.update_layout(title="Model performance (F1)")
    _fig.update_layout(width=600)
    _fig.write_image(figure_output_dir / "f1_ai.pdf")
    _fig


@app.cell(hide_code=True)
def _(
    bar_orders,
    color_map,
    df_models,
    figure_output_dir,
    px,
    readable_bar_labels,
    readable_column_labels,
):
    _metric = "f1_human"
    _fig = px.bar(
        df_models.sort_values(by=_metric),
        x="model",
        y=_metric,
        color="subset",
        barmode="group",
        range_y=(0.5, 1),
        category_orders=bar_orders,
        color_discrete_map=color_map,
        labels=readable_column_labels,
    )
    _fig.update_xaxes(labelalias=readable_bar_labels)
    _fig.update_layout(title="Model performance (F1), but human is the positive class")
    _fig.update_layout(width=600)
    _fig.write_image(figure_output_dir / "f1_human.pdf")
    _fig


@app.cell
def _(
    bar_orders,
    color_map,
    df_models,
    figure_output_dir,
    px,
    readable_bar_labels,
    readable_column_labels,
    update_layout,
):
    _metric = "fpr@fpr"
    _fig = px.bar(
        df_models.sort_values(by=_metric, ascending=False),
        x="model",
        y=_metric,
        color="subset",
        barmode="group",
        category_orders=bar_orders,
        color_discrete_map=color_map,
        labels=readable_column_labels,
    )
    _fig.update_xaxes(labelalias=readable_bar_labels)
    # _fig.update_layout(title="False positive rate, decision threshold is set for <1% FPR")
    update_layout(_fig)
    _fig.update_yaxes(tickformat=".1%")
    _fig.write_image(figure_output_dir / "fpr_at_fpr.pdf")
    _fig


@app.cell
def _(
    bar_orders,
    color_map,
    df_models,
    figure_output_dir,
    px,
    readable_bar_labels,
    readable_column_labels,
    update_layout,
):
    _metric = "tpr@fpr"
    _fig = px.bar(
        df_models.sort_values(by=_metric, ascending=True),
        x="model",
        y=_metric,
        color="subset",
        barmode="group",
        range_y=(0.5, 1),
        category_orders=bar_orders,
        color_discrete_map=color_map,
        labels=readable_column_labels,
    )
    _fig.update_xaxes(labelalias=readable_bar_labels)
    # _fig.update_layout(title="True positive rate, decision threshold is set for <1% FPR")
    update_layout(_fig)
    _fig.update_yaxes(tickformat=".0%")
    _fig.write_image(figure_output_dir / "tpr_at_fpr.pdf")
    _fig


@app.cell(hide_code=True)
def _(
    bar_orders,
    color_map,
    df_models,
    figure_output_dir,
    px,
    readable_bar_labels,
    readable_column_labels,
):
    _metric = "tpr@f1"
    _fig = px.bar(
        df_models.sort_values(by=_metric, ascending=True),
        x="model",
        y=_metric,
        color="subset",
        barmode="group",
        range_y=(0.5, 1),
        category_orders=bar_orders,
        color_discrete_map=color_map,
        labels=readable_column_labels,
    )
    _fig.update_xaxes(labelalias=readable_bar_labels)
    _fig.update_layout(title="True positive rate, decision threshold maximizes F1")
    _fig.update_layout(width=600)
    _fig.write_image(figure_output_dir / "tpr_at_f1.pdf")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Dataset sizes

    How long are the commands? The release's `length` probe scores each held-out command by its length in characters,
    so this needs no dataset tables.
    """)


@app.cell
def _(RUNS_DIR, pd):
    df_length = pd.read_parquet(RUNS_DIR / "20261127-135749" / "predictions" / "commands__length.parquet")
    df_length = df_length[df_length["split"] == "test"]
    return (df_length,)


@app.cell
def _(df_distilbert, df_length, pd):
    from rogue_authorship.views import NL2BASH_PAIR

    _auroc = df_distilbert.query("unit == 'commands' and model == 'length'").set_index("subset")["auroc"]
    _subsets = {
        "test": ("All test commands", df_length),
        "test_matched": ("Matched subset", df_length[df_length["source"].isin(NL2BASH_PAIR)]),
    }
    _bars = []
    for _subset, (_title, _rows) in _subsets.items():
        for _label, _author in [(0, "Human"), (1, "AI")]:
            _scores = _rows.loc[_rows["label"] == _label, "score"]
            _share = pd.cut(_scores, range(0, 301, 20)).value_counts(normalize=True, sort=False)
            _bars.append(
                pd.DataFrame(
                    {
                        "panel": f"{_title}<br>AUROC of length alone: {_auroc[_subset]:.3f}",
                        "author": _author,
                        "length": [_bin.mid for _bin in _share.index],
                        "share": _share.to_numpy(),
                    }
                )
            )
    df_length_bars = pd.concat(_bars)
    return (df_length_bars,)


@app.cell
def _(df_length_bars, px):
    _fig = px.bar(
        df_length_bars,
        x="length",
        y="share",
        color="author",
        facet_col="panel",
        facet_col_spacing=0.06,
        barmode="group",
        color_discrete_map={"Human": "#0072B2", "AI": "#D55E00"},
        labels={"length": "Length (characters)", "share": "Share of commands", "author": "Author"},
    )
    _fig.for_each_annotation(lambda a: a.update(text=a.text.removeprefix("panel=")))
    _fig.update_yaxes(tickformat=".0%")
    _fig.update_layout(width=800, height=350, margin={"t": 45, "b": 60, "l": 55, "r": 10})
    _fig.write_image("lengths.pdf")
    _fig


if __name__ == "__main__":
    app.run()
