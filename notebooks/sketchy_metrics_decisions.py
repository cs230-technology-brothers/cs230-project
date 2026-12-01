import marimo

__generated_with = "0.26.0"
app = marimo.App()


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # `evaluate` makes sketchy decisions about missing rows

    `eval_only` isn't actually "evaluation-only" datasets because `evaluate` silently borrows from other datasets when it feels like it.

    Here's a magic trick:
    * Create a dataset where the `eval_only` subset has 2 rows (y=0, y=1) scored perfectly ($\hat{y}=0, \hat{y}=1$)
    * Add in a test set with all wrong answers
    * Notice that AUROC is 1.0 for `eval_only`, 0 for `test`
    * Now drop the y=0 row from `eval_only`
    * AUROC for `eval_only` magically goes to 0.5
    """)


@app.cell
def _():
    from rogue_authorship.metrics import evaluate

    return (evaluate,)


@app.cell
def _():
    from pathlib import Path

    return (Path,)


@app.cell
def _():
    import pandas as pd

    return (pd,)


@app.cell
def _():
    import numpy as np

    return (np,)


@app.cell
def _():
    import uuid


@app.cell
def _():
    from sklearn.metrics import roc_auc_score


@app.cell
def _(Path):
    tmp_path = Path('/tmp/my-tmp-dir')
    tmp_path.mkdir(exist_ok=True)
    return (tmp_path,)


@app.cell
def _(np):
    rng = np.random.default_rng(0)


@app.cell
def _(pd):
    dev = pd.DataFrame(
        {
            "id": ["d0", "d1"],
            "label": [0,1],
            "split": ["dev"]*2,
            "source": ["devsource"]*2,
            "score": [0.1, 0.9]
        }
    )
    return (dev,)


@app.cell
def _(pd):
    testset = pd.DataFrame(
        {
            "id": ["test0", "test1"],
            "label": [0,1],
            "split": ["test"]*2,
            "source": ["testsource"]*2,
            "score": [1, 0]  # all wrong
        }
    )
    return (testset,)


@app.cell
def _(pd):
    eval_set = pd.DataFrame(
        {
            "id": ["e0", "e1"],
            "label": [0,1],
            "split": ["eval_only"]*2,
            "source": ["evalsource"]*2,
            "score": [0,1]
        }
    )
    return (eval_set,)


@app.cell
def _():
    config = {"MAX_FPR": 0.05, "SEED": 0}
    return (config,)


@app.cell
def _(pd):
    def fill_other_columns(fake_df: pd.DataFrame):
        df = fake_df.copy()
        df["matched"] = False
        df["matched_set"] = None
        df["text"] = "cmd"
        return df

    return (fill_other_columns,)


@app.cell
def _(dev, eval_set, fill_other_columns, pd, testset):
    scored_full_eval = pd.concat([dev, testset, eval_set], axis=0)
    scored_full_eval = fill_other_columns(scored_full_eval)
    scored_full_eval
    return (scored_full_eval,)


@app.cell
def _(config, evaluate, scored_full_eval, tmp_path):
    eval_on_full_eval = evaluate(
        tmp_path,
        "commands",
        "tfidf",
        scored_full_eval,
        config
    )
    return (eval_on_full_eval,)


@app.cell
def _(eval_on_full_eval):
    eval_on_full_eval


@app.cell
def _(eval_on_full_eval, mo):
    _auroc = eval_on_full_eval.loc[eval_on_full_eval["subset"] == "eval_only", "auroc"]
    mo.md(f"AUROC score when the eval_only set has both human an AI rows: {list(_auroc)[0]}")


@app.cell
def _(eval_set):
    half_eval = eval_set.loc[eval_set["label"].eq(1)]
    return (half_eval,)


@app.cell
def _(dev, fill_other_columns, half_eval, pd, testset):
    scored_half_eval = pd.concat([dev, testset, half_eval], axis=0)
    scored_half_eval = fill_other_columns(scored_half_eval)
    scored_half_eval
    return (scored_half_eval,)


@app.cell
def _(config, evaluate, scored_half_eval, tmp_path):
    eval_on_half_eval = evaluate(
        tmp_path,
        "commands",
        "tfidf",
        scored_half_eval,
        config
    )
    return (eval_on_half_eval,)


@app.cell
def _(eval_on_half_eval):
    eval_on_half_eval


@app.cell
def _(eval_on_half_eval, mo):
    _auroc = eval_on_half_eval.loc[eval_on_half_eval["subset"] == "eval_only", "auroc"]
    mo.md(f"""
    AUROC score when the eval_only set has only AI rows: {list(_auroc)[0]}
    """)


if __name__ == "__main__":
    app.run()
