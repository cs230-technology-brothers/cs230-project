import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return


@app.cell
def _():
    import rogue_authorship

    return


@app.cell
def _():
    from rogue_authorship.__main__ import predict

    return


@app.cell
def _():
    from rogue_authorship import release

    return (release,)


@app.cell
def _():
    from rogue_authorship.predict import Predictor

    return (Predictor,)


@app.cell
def _():
    import pandas as pd

    return (pd,)


@app.cell
def _():
    import plotly.express as px

    return


@app.cell
def _():
    from rogue_data import LOCAL_DIR

    return (LOCAL_DIR,)


@app.cell
def _():
    import time

    return (time,)


@app.cell
def _(LOCAL_DIR, pd):
    df_human = pd.read_parquet(LOCAL_DIR / "terminalbench_oracles.parquet", columns=["command"])
    return (df_human,)


@app.cell
def _(LOCAL_DIR, pd):
    df_ai=pd.read_parquet(LOCAL_DIR / "terminalbench2_trajectories.parquet", columns=["command"])
    return (df_ai,)


@app.cell
def _(df_ai):
    df_ai
    return


@app.cell
def _(release):
    run_dir = release.ensure_run(None)
    return (run_dir,)


@app.cell
def _(Predictor, run_dir):
    predictor = Predictor(run_dir=run_dir, tfidf=False, device="cpu")
    return (predictor,)


@app.cell
def _():
    return


@app.cell
def _(predictor):
    predictor.models
    return


@app.cell
def _(df_human):
    df_human.sample(10)["command"]
    return


@app.cell
def _(df_ai, df_human, pd):
    df_both = pd.concat([df_ai, df_human], axis=0)
    return (df_both,)


@app.cell
def _(df_both):
    list(df_both["command"].sample(5))
    return


@app.cell
def _(df_both, predictor, time):
    def benchmark(num_samples):
        _t0 = time.perf_counter()
        predictor.logodds("commands", df_both["command"].sample(num_samples), batch_size=1)
        duration = time.perf_counter() - _t0
        return duration

    return (benchmark,)


@app.cell
def _(benchmark, pd):
    results = []
    n = 10
    trials = 100
    for trial in range(trials):
        results.append(benchmark(num_samples=n))
    duration_per_command_ms = 1000 * pd.Series(results) / n
    return (duration_per_command_ms,)


@app.cell
def _(duration_per_command_ms):
    print(f"Duration [ms] per command, mean/std/95: {duration_per_command_ms.mean():.1f}, {duration_per_command_ms.std():.1f}, {duration_per_command_ms.quantile(0.95):.1f}")

    return


@app.cell
def _(df_both):
    df_both.iloc[[11,12]]
    return


@app.cell
def _(df_both):
    df_sorted = df_both.iloc[df_both["command"].str.len().argsort()].reset_index(drop=True)
    return (df_sorted,)


@app.cell
def _(df_sorted):
    df_sorted.iloc[-10:]['command'].str.len()
    return


@app.cell
def _(df_sorted):
    list(df_sorted.iloc[-10:]['command'])
    return


@app.cell
def _(df_sorted, predictor, time):
    for long_command in df_sorted.iloc[-10:]['command']:
        _t0 = time.perf_counter()
        predictor.logodds("commands", [long_command], batch_size=1)
        _duration = time.perf_counter() - _t0
    
        print(f"len = {len(long_command)}, {1000*_duration:.1f}ms, {len(long_command) / _duration:.0f} chars / s")
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
