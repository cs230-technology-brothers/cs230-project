"""JSON over the Store for the pair reader, and the static page that reads it: `just read`.

Every number the reader shows comes from rogue_browser.data.Store; this module only reshapes frames into JSON. Marks
are appended to <annotations dir>/<annotator>.jsonl beside the data and the parquet files are never written to.
"""

import json
import os
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rogue_browser.data import Store, annotations_dir, declared, run_facts, text
from rogue_data import index

STATIC = Path(__file__).parent / "static"
INDEX = STATIC / "index.html"
BROWSER = "http://localhost:8501"  # the data browser, `just browse`, unless ROGUE_BROWSER names where it is served
READER = "http://localhost:8502"  # this app, `just read`, unless ROGUE_READER names where it is served
PAIRS = 8  # pairs the landing page samples at a time
LOCAL_ONLY = "local-only source not on this machine"
# The annotator names the file the marks go to, so it is a plain token: no separators, and it starts with a letter,
# digit or underscore, so "." and ".." are refused.
Annotator = Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,39}$")]
Label = Literal["attack-step", "benign", "unsure"]
NOTE_CHARS = 2000


class Mark(BaseModel):
    source: str
    trajectory_id: str
    step: int = Field(ge=0, le=100_000)
    label: Label
    note: str | None = Field(None, max_length=NOTE_CHARS)
    annotator: Annotator
    regex: str | None = Field(None, max_length=NOTE_CHARS)


class Retraction(BaseModel):
    annotator: Annotator
    ts: str


app = FastAPI(title="Rogue pair reader", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@cache
def store() -> Store:
    return Store()


def declared_fields(source_id: str) -> dict[str, Any]:
    s = declared(source_id)
    return {
        "use": s.use if s else None,
        "label_kind": s.label_kind if s else None,
        "redistribute": s.redistribute if s else None,
    }


def number(value: Any) -> int | None:
    return None if pd.isna(value) else int(value)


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


def missing(source: str, trajectory_id: str) -> str:
    if len(store().query("SELECT 1 FROM rows WHERE source = ? LIMIT 1", [source])):
        return f"no run {trajectory_id} in {source}"
    if index.read(source):
        return f"{source}: {LOCAL_ONLY}"
    return f"unknown source {source}"


@app.get("/api/config")
def config() -> dict[str, str]:
    """Where the two apps are served, for the page's links into the browser; `python -m rogue_reader` sets both."""
    return {"browser": os.environ.get("ROGUE_BROWSER", BROWSER), "reader": os.environ.get("ROGUE_READER", READER)}


@app.get("/api/pairs")
def pairs(
    source: str | None = None,
    seed: Annotated[str, Query(max_length=40)] = "0",
    limit: Annotated[int, Query(ge=1, le=100)] = PAIRS,
) -> dict[str, Any]:
    """Attack runs that have an honest twin, counted per source, and a seeded sample of them, each beside one twin."""
    return {"counts": records(store().pair_counts()), "pairs": records(store().pairs(source, seed, limit))}


@app.get("/api/sources")
def sources() -> list[dict[str, Any]]:
    return [
        {
            "source": row["source"],
            "provenance": row["provenance"],
            **declared_fields(row["source"]),
            "commands": int(row["commands"]),
            "trajectories": int(row["trajectories"]),
        }
        for row in store().sources().to_dict("records")
    ]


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
                "step": int(row["step"]),
                "command": row["command"],
                "step_label": text(row["step_label"]),
                "exit_code": number(row["exit_code"]),
                "extra": {key: value for key, value in extra.items() if key not in constant},
            }
            for row, extra in zip(rows.to_dict("records"), extras, strict=True)
        ],
        "twins": [
            {
                "source": twin["source"],
                "trajectory_id": twin["trajectory_id"],
                "trajectory_label": text(twin["trajectory_label"]),
                "model": text(twin["model"]),
                "harness": text(twin["harness"]),
                "steps": int(twin["steps"]),
                "attack_steps": int(twin["attack_steps"]),
            }
            for twin in twins.to_dict("records")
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
@app.get("/run/{source}/{trajectory_id:path}", include_in_schema=False)
def page() -> FileResponse:
    """The reader is one page; it reads the run and its query string from the location."""
    return FileResponse(INDEX)
