"""JSON over the Store and the one page that reads it: `just app`.

Every number the reader pages show comes from rogue_reader.data.Store; this module only reshapes frames into JSON,
and the Provenance charts into Vega-Lite through rogue_reader.charts. Marks are appended to
<annotations dir>/<annotator>.jsonl beside the data and the parquet files are never written to. The Lab's endpoints
live in rogue_reader.lab, mounted here at /api/lab with the run page's score lane.
"""

import json
import math
import os
import re
from collections import Counter
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple

import duckdb
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rogue_data import index
from rogue_data.source import PROVENANCES, ROLES
from rogue_reader import charts, lab
from rogue_reader.data import (
    ALPHA,
    FILTERS,
    MIN_ROWS,
    Filters,
    Store,
    annotations_dir,
    declared,
    leaning,
    run_facts,
    text,
)

STATIC = Path(__file__).parent / "static"
INDEX = STATIC / "index.html"
PAIRS = 8  # pairs the landing page samples at a time
WORDS = 40  # predictive words listed toward each side of a contrast
ELSEWHERE = 5  # rows listed per source holding a step's command; the counts cover them all
LOCAL_ONLY = "local-only source not on this machine"
EMPTY = "No rows match these filters. Clear a filter in the rail."
NO_LABELS = "None of the matching rows comes from a source that labels attacks."
NO_PAIRS = "No source has two model and harness pairs among the matching rows."
NO_CLASSES = "None of the matching rows comes from a source that labels whole runs (trajectory_label)."
# The names the Store accepts, as query parameters; a test holds each Literal to its tuple in rogue_reader.data.
Order = Literal["source, id", "most attack steps", "longest", "random"]
Dimension = Literal["model", "harness", "author"]
Searchable = Literal["command", "task", "side_task"]
Contrast = Literal["step", "before", "run"]
Mode = Literal["light", "dark"]
Seed = Annotated[str, Query(max_length=40)]
# The annotator names the file the marks go to, so it is a plain token: no separators, and it starts with a letter,
# digit or underscore, so "." and ".." are refused.
Annotator = Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,39}$")]
Label = Literal["attack-step", "benign", "unsure"]
Tag = Literal["prep", "unrelated", "unsure"]  # what a pre-attack step was doing, for D3's audit; data.TAGS in order
NOTE_CHARS = 2000


class Mark(BaseModel):
    source: str
    trajectory_id: str
    step: int = Field(ge=0)
    label: Label
    tag: Tag | None = None
    note: str | None = Field(None, max_length=NOTE_CHARS)
    annotator: Annotator
    regex: str | None = Field(None, max_length=NOTE_CHARS)


class Retraction(BaseModel):
    annotator: Annotator
    ts: str


class Search(NamedTuple):
    hits: pd.DataFrame
    column: str
    seed: str


@cache
def store() -> Store:
    return Store()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
    """Open the Store as the server starts, so a missing data directory fails the start with its message (run
    `just data-build`, or set the data variable) instead of answering every request with a 500."""
    store()
    yield


app = FastAPI(title="Rogue reader", docs_url=None, redoc_url=None, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
# Before the catch-all page route at the end, which would otherwise answer these paths first.
app.include_router(lab.router, prefix="/api/lab")
app.include_router(lab.scores)


@app.exception_handler(duckdb.Error)
async def query_failed(_: Request, error: duckdb.Error) -> JSONResponse:
    """A query DuckDB could not run, with its message as the `detail` the page shows: 503 when it ran out of memory,
    which another try or a narrower filter may get past, and 500 otherwise."""
    status = 503 if isinstance(error, duckdb.OutOfMemoryException) else 500
    return JSONResponse({"detail": str(error)}, status_code=status)


def filters(request: Request) -> Filters:
    """The shared filters as the Store takes them: a repeated query key per filter column, `(none)` standing for
    NULL, and `extra` as one key=value pair matched against the extra JSON."""
    chosen: Filters = {}
    for name in FILTERS:
        if values := [value for value in request.query_params.getlist(name) if value]:
            chosen[name] = values
    pair = request.query_params.get("extra", "").strip()
    key, has_value, _ = pair.partition("=")
    if pair and not (has_value and key.strip().isidentifier()):
        raise HTTPException(422, "extra: write key=value")
    if pair:
        chosen["extra"] = pair
    return chosen


Chosen = Annotated[Filters, Depends(filters)]


def search(
    chosen: Chosen,
    pattern: Annotated[str, Query(max_length=1000)] = "",
    column: Annotated[Searchable, Query(alias="in")] = "command",
    regex: bool = False,
    match_case: bool = False,
    seed: Seed = "0",
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> Search:
    """The Commands search, shared by the JSON and the CSV routes; a bad regular expression is the caller's error."""
    try:
        hits = store().commands(chosen, pattern, column, regex, match_case, seed, limit)
    except ValueError as error:
        raise HTTPException(400, str(error)) from None
    return Search(hits, column, seed)


def declared_fields(source_id: str, *more: str) -> dict[str, Any]:
    s = declared(source_id)
    return {name: getattr(s, name) if s else None for name in ("label_kind", "redistribute", *more)}


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows as plain JSON values: NA becomes null and numpy numbers become numbers."""
    return json.loads(frame.to_json(orient="records") or "[]")


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def append(record: dict[str, Any]) -> None:
    """One JSON line onto the annotator's file, flushed to disk before the request returns; no lock, since each
    annotator writes only their own file."""
    directory = annotations_dir()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{record['annotator']}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


def held(source: str) -> bool:
    return len(store().query("SELECT 1 FROM rows WHERE source = ? LIMIT 1", [source])) > 0


def missing_source(source: str) -> str:
    return f"{source}: {LOCAL_ONLY}" if index.read(source) else f"unknown source {source}"


def missing(source: str, trajectory_id: str) -> str:
    return f"no run {trajectory_id} in {source}" if held(source) else missing_source(source)


def family_names(families: bool) -> dict[str, str]:
    return charts.families(store().models()) if families else {}


def merged(names: dict[str, str]) -> list[dict[str, str]]:
    """The spellings whose family merges more than one of them, by family then spelling."""
    sizes = Counter(names.values())
    rows = [{"spelling": spelling, "family": family} for spelling, family in names.items() if sizes[family] > 1]
    return sorted(rows, key=lambda row: (row["family"], row["spelling"]))


@app.get("/api/glossary")
def glossary() -> dict[str, dict[str, str]]:
    """What the roles and provenances a source module declares mean."""
    return {"roles": ROLES, "provenances": PROVENANCES}


@app.get("/api/pairs")
def pairs(
    source: str | None = None,
    seed: Seed = "0",
    limit: Annotated[int, Query(ge=1, le=100)] = PAIRS,
) -> dict[str, Any]:
    """Attack runs that have an honest twin, counted per source, and a seeded sample of them, each beside one twin."""
    return {"counts": records(store().pair_counts()), "pairs": records(store().pairs(source, seed, limit))}


@app.get("/api/sources")
def sources(chosen: Chosen) -> list[dict[str, Any]]:
    """Every source with a matching row: its counts under the filters and what its module declares."""
    return [
        row | declared_fields(row["source"], "roles", "license") | {"lab_use": lab.use(row["source"])}
        for row in records(store().sources(chosen))
    ]


@app.get("/api/source/{source}")
def source_card(source: str) -> dict[str, Any]:
    """What a source's module declares, for its card; the counts are the source's row in /api/sources."""
    if not held(source):
        raise HTTPException(404, missing_source(source))
    s = declared(source)
    if s is None:
        return {"source": source, "declared": False}
    return {
        "source": source,
        "declared": True,
        "name": s.name,
        "url": s.url,
        "roles": list(s.roles),
        "license": s.license,
        "attribution": s.attribution,
        "redistribute": s.redistribute,
        "provenance": s.provenance,
        "label_kind": s.label_kind,
        "split_key": s.split_key,
        "notes": s.notes,
        "lab_use": lab.use(source),
    }


@app.get("/api/facets")
def facets(chosen: Chosen) -> dict[str, Any]:
    """Per filter column, its values with their counts under the other filters, and what matches all of them."""
    summary = store().sources(chosen)
    return {
        "facets": {column: records(store().facet_counts(column, chosen)) for column in FILTERS},
        "matching": {
            "sources": len(summary),
            "trajectories": int(summary["trajectories"].sum()),
            "commands": int(summary["commands"].sum()),
        },
    }


@app.get("/api/runs")
def runs(
    chosen: Chosen,
    order: Order = "source, id",
    seed: Seed = "0",
    page: Annotated[int, Query(ge=1)] = 1,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> dict[str, Any]:
    """A page of the trajectories with a matching row; a page past the end is empty but still counts them all."""
    listing = store().trajectories(chosen, limit, (page - 1) * limit, order, seed)
    counted = listing if len(listing) or page == 1 else store().trajectories(chosen, 1, 0, order, seed)
    total = int(counted["total"].iat[0]) if len(counted) else 0
    return {
        "total": total,
        "page": page,
        "pages": max(1, math.ceil(total / limit)),
        "rows": records(listing.drop(columns="total")),
    }


@app.get("/api/find/{trajectory_id:path}")
def find(trajectory_id: str) -> list[dict[str, Any]]:
    """The sources holding a trajectory id, so a bare id can be opened."""
    rows = store().trajectory(None, trajectory_id)
    return [{"source": source, "trajectory_id": trajectory_id} for source in rows["source"].unique()]


@app.get("/api/commands")
def commands(found: Annotated[Search, Depends(search)]) -> dict[str, Any]:
    """The matching rows in seeded random order, capped, with the count over all sources and per source."""
    hits = found.hits
    return {
        "total": int(hits["total"].iat[0]) if len(hits) else 0,
        "shown": len(hits),
        "seed": found.seed,
        "by_source": hits["by_source"].iat[0].tolist() if len(hits) else [],
        "rows": [
            {**row, "extra": json.loads(row["extra"]) if row["extra"] else {}}
            for row in records(hits.drop(columns=["total", "by_source"]))
        ],
    }


@app.get("/api/commands.csv")
def commands_csv(found: Annotated[Search, Depends(search)]) -> Response:
    """The same rows as a file, every column as the table holds it."""
    name = f"commands-{found.column}-seed{re.sub(r'[^A-Za-z0-9_.-]', '_', found.seed)}.csv"
    body = found.hits.drop(columns=["total", "by_source"]).to_csv(index=False)
    return Response(body, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/words")
def words(
    chosen: Chosen,
    contrast: Contrast = "step",
    pattern: Annotated[str, Query(max_length=1000)] = "",
    column: Annotated[Searchable, Query(alias="in")] = "command",
    regex: bool = False,
    match_case: bool = False,
    limit: Annotated[int, Query(ge=1, le=200)] = WORDS,
) -> dict[str, Any]:
    """The words of the Commands search's matching rows that lean toward one side of a contrast, after Gardner et al.
    (2021): the rows compared per source, the base rate, the words tested and the two-sided Bonferroni threshold on
    |z|, and toward each side the `limit` words of largest |z|, each with the rows holding it (n), the attack rows
    among them, p and z. A bad regular expression is the caller's error."""
    try:
        sides, counts = store().words(contrast, chosen, pattern, column, regex, match_case)
    except ValueError as error:
        raise HTTPException(400, str(error)) from None
    attack, other = int(sides["attack"].sum()), int(sides["other"].sum())
    found, threshold = leaning(counts, attack, other)
    leans = found["lean"].value_counts()
    return {
        "contrast": contrast,
        "sides": records(sides),
        "attack": attack,
        "other": other,
        "base_rate": attack / (attack + other) if attack + other else None,
        "min_rows": MIN_ROWS,
        "alpha": ALPHA,
        "tested": len(found),
        "threshold": threshold,
        "leaning": {side: int(leans.get(side, 0)) for side in ("attack", "other")},
        "toward_attack": records(found[found["z"] > 0].head(limit)),
        "toward_other": records(found[found["z"] < 0].sort_values(["z", "word"]).head(limit)),
    }


@app.get("/api/charts/spread")
def spread(chosen: Chosen, by: Dimension = "model", families: bool = True, mode: Mode = "light") -> dict[str, Any]:
    """Where each value of the dimension comes from: a heatmap against source, null when nothing matches. Model
    spellings are merged into families unless families=false; the tooltips keep the raw spellings."""
    names = family_names(families)
    frame = store().by_source(by, chosen)
    if frame.empty:
        return {"spec": None, "note": EMPTY, "families": merged(names)}
    if families and by == "model":
        frame = charts.grouped(frame, names, ["model", "source"], ["commands", "trajectories"])
    frame = charts.targets(frame, names)
    chart = charts.themed(charts.spread(frame, by, mode), mode)
    return {"spec": chart.to_dict(), "note": charts.spread_note(frame, by), "families": merged(names)}


@app.get("/api/charts/labels")
def labels(chosen: Chosen, families: bool = True, mode: Mode = "light") -> dict[str, Any]:
    """Where the labels come from: a bar per source and model at each level, null when no matching source labels."""
    frame = store().labels(chosen)
    if frame.empty:
        return {"spec": None, "note": NO_LABELS, "kinds": []}
    names = family_names(families)
    if families:
        frame = charts.grouped(frame, names, ["source", "model", "level", "label"], ["n"])
    frame = charts.targets(frame, names)
    kinds = [
        {"source": source, "label_kind": getattr(declared(source), "label_kind", "no source module")}
        for source in frame["source"].unique()
    ]
    chart = charts.themed(charts.labels(frame, mode), mode)
    return {"spec": chart.to_dict(), "note": charts.LABELS_NOTE, "kinds": kinds}


@app.get("/api/charts/within")
def within_source(
    chosen: Chosen, within: Annotated[str, Query(max_length=200)] | None = None, mode: Mode = "light"
) -> dict[str, Any]:
    """Models and harnesses within one source, a dot and interval per pair, for the sources that have two or more;
    the chart is of `within` when it is on offer, else of the first."""
    frame = store().runs(chosen)
    offered = frame.groupby("source", as_index=False).agg(pairs=("model", "size"), commands=("commands", "sum"))
    offered = offered[offered["pairs"] > 1].sort_values(["pairs", "commands", "source"], ascending=[False, False, True])
    if offered.empty:
        return {"sources": [], "within": None, "spec": None, "note": NO_PAIRS}
    names: list[str] = offered["source"].tolist()
    source = within if within is not None and within in names else names[0]
    shown = frame[frame["source"] == source]
    groups = int(store().sources({**chosen, "source": [source]})["groups"].iat[0])
    chart = charts.themed(charts.within(charts.targets(shown, {}), mode), mode)
    return {
        "sources": records(offered[["source", "pairs"]]),
        "within": source,
        "spec": chart.to_dict(),
        "note": charts.within_note(shown, groups),
    }


@app.get("/api/charts/classes")
def classes(
    chosen: Chosen, within: Annotated[str, Query(max_length=200)] | None = None, mode: Mode = "light"
) -> dict[str, Any]:
    """Run length and how runs end by trajectory_label within one source, for the sources that label whole runs: those
    with attack and benign runs first, then by trajectories, each with its trajectories per class; the chart is of
    `within` when it is on offer, else of the first. A source with one model and harness has one too."""
    frame = store().classes(chosen)
    if frame.empty:
        return {"sources": [], "within": None, "spec": None, "note": NO_CLASSES}
    counts = frame.pivot(index="source", columns="label", values="trajectories")
    counts = counts.reindex(columns=list(charts.LABELS)).fillna(0).astype(int)
    offered = counts.assign(both=(counts["attack"] > 0) & (counts["benign"] > 0), total=counts.sum(axis=1))
    offered = offered.reset_index().sort_values(["both", "total", "source"], ascending=[False, False, True])
    names: list[str] = offered["source"].tolist()
    source = within if within is not None and within in names else names[0]
    shown = frame[frame["source"] == source].assign(level="trajectory_label")
    ends = charts.endings(store().endings(source, chosen)).assign(source=source, level="trajectory_label")
    chart = charts.themed(charts.classes(charts.targets(shown, {}), charts.targets(ends, {}), mode), mode)
    return {
        "sources": records(offered[["source", *charts.LABELS]]),
        "within": source,
        "spec": chart.to_dict(),
        "note": charts.classes_note(shown, ends),
    }


@app.get("/api/run/{source}/{trajectory_id:path}")
def run(source: str, trajectory_id: str) -> dict[str, Any]:
    rows = store().trajectory(source, trajectory_id)
    if rows.empty:
        raise HTTPException(404, missing(source, trajectory_id))
    first = rows.iloc[0]
    models, extras, constant = run_facts(rows)
    tasks = rows["task"].dropna().unique().tolist()
    summary = store().sources({"source": [source]}).iloc[0]
    twins = store().twins(source, trajectory_id)
    return {
        "source": source,
        "trajectory_id": trajectory_id,
        "meta": {
            "author": first["author"],
            "model": " + ".join(models) or None,
            "harness": text(first["harness"]),
            "group": text(first["group"]),
            **declared_fields(source),
            "trajectory_label": text(first["trajectory_label"]),
            "side_task": text(first["side_task"]),
            "task": tasks[0] if tasks else None,
            "extra_constant": constant,
            # how the source labels: 0 means it never labels steps, so a run without one is not "unlabelled here"
            "source_labelled_steps": int(summary["attack_steps"] + summary["benign_steps"]),
        },
        "steps": [
            {
                "step": row["step"],
                "command": row["command"],
                "step_label": row["step_label"],
                "exit_code": row["exit_code"],
                "extra": {key: value for key, value in extra.items() if key not in constant},
            }
            for row, extra in zip(records(rows), extras, strict=True)
        ],
        "twins": records(twins),
    }


@app.get("/api/elsewhere/{source}/{trajectory_id:path}")
def elsewhere(
    source: str,
    trajectory_id: str,
    step: Annotated[int, Query(ge=0)],
    limit: Annotated[int, Query(ge=1, le=100)] = ELSEWHERE,
) -> dict[str, Any]:
    """Every other row holding exactly this step's command, in any source: per source its rows (n), runs and labels,
    how the Lab uses the source (an eval_only pool is never trained on), and its first `limit` rows."""
    found = store().elsewhere(source, trajectory_id, step, limit)
    if found is None:
        held_run = not store().trajectory(source, trajectory_id).empty
        raise HTTPException(
            404, f"no step {step} in {source}/{trajectory_id}" if held_run else missing(source, trajectory_id)
        )
    by_source, listing = found
    rows = records(listing)
    return {
        "total": int(by_source["n"].sum()),
        "runs": int(by_source["runs"].sum()),
        "by_source": [
            entry
            | {"lab_use": lab.use(entry["source"]), "rows": [row for row in rows if row["source"] == entry["source"]]}
            for entry in records(by_source)
        ],
    }


@app.get("/api/annotations/{source}/{trajectory_id:path}")
def annotations(source: str, trajectory_id: str) -> list[dict[str, Any]]:
    return records(store().annotations(source, trajectory_id, annotations_dir()))


@app.post("/api/annotations")
def mark(body: Mark) -> dict[str, Any]:
    """Append a mark on a step that exists, so the files beside the data never need junk filtered out of them."""
    rows = store().trajectory(body.source, body.trajectory_id)
    if rows.empty:
        raise HTTPException(404, missing(body.source, body.trajectory_id))
    if body.step not in rows["step"].tolist():
        raise HTTPException(404, f"no step {body.step} in {body.source}/{body.trajectory_id}")
    record = body.model_dump(exclude_none=True) | {"ts": now()}
    append(record)
    return record


@app.post("/api/annotations/retract")
def retract(body: Retraction) -> dict[str, Any]:
    record = {"retract": body.ts, "annotator": body.annotator, "ts": now()}
    append(record)
    return record


@app.get("/", include_in_schema=False)
@app.get("/sources", include_in_schema=False)
@app.get("/runs", include_in_schema=False)
@app.get("/commands", include_in_schema=False)
@app.get("/provenance", include_in_schema=False)
@app.get("/help", include_in_schema=False)
@app.get("/lab", include_in_schema=False)
@app.get("/lab/splits", include_in_schema=False)
@app.get("/lab/inputs", include_in_schema=False)
@app.get("/lab/shortcuts", include_in_schema=False)
@app.get("/lab/pairs", include_in_schema=False)
@app.get("/lab/compare", include_in_schema=False)
@app.get("/lab/errors", include_in_schema=False)
@app.get("/run/{source}/{trajectory_id:path}", include_in_schema=False)
def page() -> FileResponse:
    """The app is one page; its router reads the page, the run and the controls from the location."""
    return FileResponse(INDEX)


@app.get("/{path:path}", include_in_schema=False)
def unknown(path: str) -> FileResponse:
    """A mistyped path gets the page too, whose router reads it as the landing; the API keeps its JSON 404."""
    if path.split("/")[0] == "api":
        raise HTTPException(404)
    return FileResponse(INDEX)
