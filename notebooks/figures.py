import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import plotly.express as px
    import pandas as pd


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    You need these releases for this notebook to work:

    ```bash
    just models-pull authorship-20261127-135749
    just models-pull authorship-char_cnn-20261128-s0
    just models-pull authorship-cnn_rnn-slim-s0
    ```
    """)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
