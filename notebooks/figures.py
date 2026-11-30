import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import plotly.express as px
    import pandas as pd

    return pd, px


@app.cell
def _():
    import numpy as np


@app.cell
def _():
    import matplotlib.pyplot as plt


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    from rogue_authorship.release import RUNS_DIR, ensure_run

    return RUNS_DIR, ensure_run


@app.cell
def _():
    runs_to_download = [
        'authorship-20261127-135749',
        'authorship-char_cnn-20261128-s0',
        'authorship-cnn_rnn-slim-s0'
    ]
    return (runs_to_download,)


@app.cell
def _(ensure_run, runs_to_download):
    for run in runs_to_download:
        print(ensure_run(run))


@app.cell
def _(RUNS_DIR):
    RUNS_DIR


@app.cell
def _(RUNS_DIR):
    RUNS_DIR / '20261127-135749' / 'results.csv'


@app.cell
def _(RUNS_DIR, pd):
    df_distilbert = pd.read_csv(RUNS_DIR / '20261127-135749' / 'results.csv')
    return (df_distilbert,)


@app.cell
def _(df_distilbert):
    df_distilbert


@app.cell
def _(df_distilbert):
    df_distilbert['model'].drop_duplicates()


@app.cell
def _(RUNS_DIR, pd):
    df_cnn = pd.read_csv(RUNS_DIR / 'char_cnn-20261128-s0' / 'results.csv')
    return (df_cnn,)


@app.cell
def _(df_cnn):
    df_cnn


@app.cell
def _(RUNS_DIR, pd):
    df_cnn_slim = pd.read_csv(RUNS_DIR / 'cnn_rnn-slim-s0' / 'results.csv')
    return (df_cnn_slim,)


@app.cell
def _(df_cnn_slim):
    df_cnn_slim


@app.cell
def _(df_cnn, df_cnn_slim, df_distilbert, pd):
    df = pd.concat([df_distilbert, df_cnn, df_cnn_slim], axis=0)
    df = df[df['subset'].isin(['dev', 'test', 'test_matched', 'eval_only'])]
    df = df[df['unit'] == 'commands']
    df = df.drop_duplicates()    # tfidf, length, string models are deterministic and duplicated
    return (df,)


@app.cell
def _(df):
    df


@app.cell
def _(df):
    df['model'].drop_duplicates()


@app.cell
def _(df):
    df_models = df[df['model'].isin(['tfidf', 'distilbert_distilbert-base-cased', 'char_cnn', 'cnn_slim'])]
    return (df_models,)


@app.cell
def _():
    color_map = {
        "dev":          "#a1dab4",
        "test":         "#41b6c4",
        "eval_only":    "#2c7fb8",
        "test_matched": "#253494",
    }
    bar_orders = {'subset': ['test_matched', 'eval_only', 'test', 'dev']}
    return bar_orders, color_map


@app.cell
def _(bar_orders, color_map, df_models, px):
    px.bar(
        df_models.sort_values(by='auroc'), 
        x='model', 
        y='auroc', 
        color='subset', 
        barmode='group', 
        range_y=(0.5, 1.0),
        category_orders=bar_orders,
        color_discrete_map=color_map
    )


@app.cell
def _(bar_orders, color_map, df_models, px):
    _metric = 'f1_human'
    px.bar(
        df_models.sort_values(by=_metric), 
        x='model', 
        y=_metric, 
        color='subset', 
        barmode='group',
        range_y=(0.5, 1),
        category_orders=bar_orders,
        color_discrete_map=color_map
    )


@app.cell
def _(bar_orders, color_map, df_models, px):
    _metric = 'fpr@fpr'
    px.bar(
        df_models.sort_values(by=_metric, ascending=False), 
        x='model', 
        y=_metric, 
        color='subset', 
        barmode='group',
        category_orders=bar_orders,
        color_discrete_map=color_map
    )


@app.cell
def _(bar_orders, color_map, df_models, px):
    _metric = 'tpr@fpr'
    px.bar(
        df_models.sort_values(by=_metric, ascending=True), 
        x='model', 
        y=_metric, 
        color='subset', 
        barmode='group',
        range_y=(0.5, 1),
        category_orders=bar_orders,
        color_discrete_map=color_map
    )


@app.cell
def _(bar_orders, color_map, df_models, px):
    _metric = 'tpr@f1'
    px.bar(
        df_models.sort_values(by=_metric, ascending=True), 
        x='model', 
        y=_metric, 
        color='subset', 
        barmode='group',
        range_y=(0.5, 1),
        category_orders=bar_orders,
        color_discrete_map=color_map
    )


@app.cell
def _(bar_orders, color_map, df_models, px):
    _metric = 'f1_ai'
    px.bar(
        df_models.sort_values(by=_metric), 
        x='model', 
        y=_metric, 
        color='subset', 
        barmode='group',
        range_y=(0.5, 1),
        category_orders=bar_orders,
        color_discrete_map=color_map
    )


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
