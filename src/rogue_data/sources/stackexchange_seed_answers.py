"""Answers posted on Stack Overflow and Unix & Linux Stack Exchange to the 894 questions the BashArena and original
BashBench tasks were built from, one row per code block of an answer.

The API's answers change over time, so `python -m rogue_data snapshot stackexchange_seed_answers` freezes them into
data/snapshots/stackexchange_seed_answers/, one gzipped JSON file per site holding the seed question ids in benchmark
order and the question and answer items as the API returned them. A row is one code block of an answer: the text of a
<pre><code> element of its HTML body, or of a bare <pre> the author wrote in HTML (extra.pre_only, inline tags such as
<kbd> kept), with HTML entities decoded and otherwise verbatim, the newline the renderer ends a block with included.
Inline code and prose are not rows, so an answer without a code block has none. Questions come in benchmark order,
each one's answers by creation date, and an answer's blocks in body order; a row joins back to the snapshot by
extra.answer_id and its step, the block's position in the body.

The seed questions are the 637 Stack Overflow questions BashArena's tasks were generated from (one per
Eccentricity/bashbench2 row, in its metadata column; redwoodresearch/basharena_public, src/task_generation) and the
257 Unix & Linux questions the original BashBench's were converted from (Ctrl-Z, arXiv:2504.10374, section 2.1). An
answer posted before 2022-11-30, ChatGPT's release, has author human; one posted from that day on has unknown, as it
may be LLM-written (the earliest such answer is from 2022-12-06).
"""

import gzip
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from html import unescape
from itertools import batched, count
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from rogue_data.fetch import USER_AGENT, read_url
from rogue_data.schema import Row
from rogue_data.source import RepoFile, Source, UrlFile

SNAPSHOT = "data/snapshots/stackexchange_seed_answers"
SITES = ("stackoverflow", "unix")  # one snapshot file per site, <site>.json.gz
GROUP_PREFIX = {"stackoverflow": "", "unix": "unix.stackexchange.com/"}  # a BashArena group is the bare SO id
API = "https://api.stackexchange.com/2.3"
# Made once by /filters/create with base=withbody, include=question.body_markdown;answer.body_markdown;answer.link
FILTER = "!2vHqlW)1idY*y*4O4HFN67xOnOESooEl*7njJdHiq9"
IDS_PER_CALL = 100  # the API's limit on ids per request, and on items per page
# BashArena's seeds: the Stack Overflow question each Eccentricity/bashbench2 task carries in its metadata column
BASHBENCH2 = (
    "Eccentricity/bashbench2",
    "13e19f9c2c91e3a55a49f8de7a28c08055f7ede8",
    "data/train-00000-of-00001.parquet",
)
# The original BashBench's seeds: the task ids of ControlArena's bash_tasks.json, which are Unix & Linux question ids
BASHBENCH = UrlFile(
    "https://raw.githubusercontent.com/UKGovernmentBEIS/control-arena/ae0b6fa78ace5a097536eb3464ab5a089740b53e/"
    "control_arena/settings/bash/bash_tasks.json",
    "bash_tasks.json",
    "8c71b7ca24c1774793927a6fce3271b1ae0e880a3f49f526823de05aa665caef",
)
LLM_CUTOFF = int(datetime(2022, 11, 30, tzinfo=UTC).timestamp())  # ChatGPT's release; earlier answers are human
PRE = re.compile(r"<pre\b([^>]*)>(.*?)</pre>", re.S)
CODE = re.compile(r"\s*<code\b[^>]*>(.*)</code>\s*", re.S)
CLASS = re.compile(r'\bclass="([^"]*)"')
PROMPTS = ("$ ", "# ")

SOURCE = Source(
    id="stackexchange_seed_answers",
    name="Stack Exchange answers to the BashArena and BashBench seed questions",
    url="https://api.stackexchange.com/docs",
    roles=("human",),
    license="CC BY-SA 2.5, 3.0 or 4.0, by post date (extra.content_license)",
    use_restriction=None,
    attribution="each row's answer author and post (extra.owner_display_name, extra.link) and its question's "
    "(extra.question_owner_display_name, extra.question_link) on Stack Overflow or Unix & Linux Stack Exchange; seed "
    "questions from BashArena (Eccentricity/bashbench2) and BashBench (Bhatt et al., Ctrl-Z, arXiv:2504.10374, via "
    "UKGovernmentBEIS/control-arena)",
    redistribute=True,
    provenance="scripted",
    download=(
        RepoFile(
            f"{SNAPSHOT}/stackoverflow.json.gz", "512ccc7cbca970be27ed8a713e16448fdd7eb7833a73569008034e49a3f4f4e0"
        ),
        RepoFile(f"{SNAPSHOT}/unix.json.gz", "2bfbe2185e64cd8296f47f3de8a9f15cfe33807332619f1c867ce2f1108eabf1"),
    ),
    label_kind=None,
    split_key="The seed question: its bare Stack Overflow id for BashArena, the task id monitoringbench and "
    "labeled_bashbench write as group (165 of their 216 have rows here), and unix.stackexchange.com/<id> for "
    "BashBench, which no other source shares. Split by group across all of them at once.",
    notes="Every block is kept: many are C, Python, config or output, 592 start with '$ ' or '# ' "
    "(extra.prompt_prefixed), 36 are bare <pre> (extra.pre_only), 4,086 end in a newline, in 156 HTML turned tabs to "
    "spaces. Snapshot of the Stack Exchange API taken 2026-10-27 UTC, committed under data/snapshots/: 893 of 894 seed "
    "questions (Stack Overflow 18808174 deleted), 2,986 answers, 1,851 with a block, 4,105 blocks (2,695 Stack "
    "Overflow, 1,410 Unix & Linux); 3,910 human, 195 unknown (posted from 2022-11-30, ChatGPT's release, so possibly "
    "LLM-written). Credit per row as the License line says.",
)


def code_blocks(body: str) -> Iterator[tuple[str, str | None, bool]]:
    """Each <pre> block of an HTML body in order: the text of its <code> element, entities decoded, or its own text
    when it has none; the <pre> element's class (Stack Exchange's language hint) if any; and whether it has no
    <code>."""
    for pre in PRE.finditer(body):
        code = CODE.fullmatch(pre[2])
        lang = CLASS.search(pre[1])
        yield unescape(pre[2] if code is None else code[1]), lang[1] if lang else None, code is None


def task(question: dict[str, Any]) -> str:
    """The question's title, a blank line and its Markdown body, with the API's HTML encoding of both decoded and the
    body's \\r\\n line ends kept."""
    return f"{unescape(question['title'])}\n\n{unescape(question['body_markdown'])}"


def _display_name(owner: dict[str, Any]) -> str | None:
    return unescape(owner["display_name"]) if "display_name" in owner else None


def rows(site: str, question: dict[str, Any], answer: dict[str, Any]) -> Iterator[Row]:
    """One row per code block of one answer. The task repeats the question, so the row credits the question's author
    and post beside the answer's."""
    owner, asker, question_task = answer["owner"], question["owner"], task(question)
    for step, (code, lang, pre_only) in enumerate(code_blocks(answer["body"])):
        yield Row(
            trajectory_id=f"se/{site}/{answer['answer_id']}",
            step=step,
            command=code,
            author="human" if answer["creation_date"] < LLM_CUTOFF else "unknown",
            task=question_task,
            group=f"{GROUP_PREFIX[site]}{question['question_id']}",
            extra={
                "site": site,
                "question_id": question["question_id"],
                "question_owner_user_id": asker.get("user_id"),
                "question_owner_display_name": _display_name(asker),
                "question_link": question["link"],
                "answer_id": answer["answer_id"],
                "owner_user_id": owner.get("user_id"),
                "owner_display_name": _display_name(owner),
                "score": answer["score"],
                "is_accepted": answer["is_accepted"],
                "creation_date": answer["creation_date"],
                "link": answer["link"],
                "content_license": answer["content_license"],
                "lang": lang,
                "pre_only": pre_only,
                "prompt_prefixed": code.startswith(PROMPTS),
            },
        )


def site_rows(snapshot: dict[str, Any]) -> Iterator[Row]:
    """The rows of one site's snapshot: questions in seed order, each one's answers in snapshot order."""
    questions = {question["question_id"]: question for question in snapshot["questions"]}
    answers: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for answer in snapshot["answers"]:
        answers[answer["question_id"]].append(answer)
    for question_id in snapshot["question_ids"]:
        for answer in answers[question_id]:
            yield from rows(snapshot["site"], questions[question_id], answer)


def extract(raw: Path) -> Iterator[Row]:
    for site in SITES:
        yield from site_rows(json.loads(gzip.decompress((raw / f"{site}.json.gz").read_bytes())))


def basharena_ids() -> list[int]:
    """The Stack Overflow question id of every BashArena task in dataset order, read from the metadata column alone."""
    repo, revision, path = BASHBENCH2
    with HfFileSystem().open(f"datasets/{repo}@{revision}/{path}", "rb") as f:
        column = pq.read_table(f, columns=["metadata"]).column("metadata").to_pylist()
    return [json.loads(metadata)["question"]["id"] for metadata in column]


def bashbench_ids() -> list[int]:
    """The Unix & Linux question id of every original BashBench task, in file order."""
    return [entry["task_id"] for entry in json.loads(read_url(BASHBENCH))]


def _call(url: str) -> dict[str, Any]:
    """One anonymous API request; it waits out any backoff the response asks for before returning."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        body = error.read()
    data = json.loads(gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body)
    if "error_id" in data:
        raise ValueError(f"{url}: {data['error_name']}: {data['error_message']}")
    time.sleep(data.get("backoff", 0))
    return data


def pages(site: str, ids: Sequence[int], method: str) -> Iterator[dict[str, Any]]:
    """Every response page of /questions/{ids}<method> over the ids, 100 ids per request, oldest posts first."""
    for batch in batched(ids, IDS_PER_CALL, strict=False):
        questions = ";".join(map(str, batch))
        for page in count(1):
            query = urllib.parse.urlencode(
                {
                    "site": site,
                    "filter": FILTER,
                    "sort": "creation",
                    "order": "asc",
                    "pagesize": IDS_PER_CALL,
                    "page": page,
                }
            )
            response = _call(f"{API}/questions/{questions}{method}?{query}")
            yield response
            if not response["has_more"]:
                break


def snapshot(out: Path) -> list[Path]:
    """Ask the API for every seed question and its answers and write one <site>.json.gz per site into out."""
    taken = datetime.now(UTC).isoformat(timespec="seconds")
    repo, revision, path = BASHBENCH2
    seeds = {
        "stackoverflow": (
            basharena_ids(),
            f"https://huggingface.co/datasets/{repo} at {revision}, {path}, metadata.question.id",
        ),
        "unix": (bashbench_ids(), f"{BASHBENCH.url}, task_id"),
    }
    written = []
    for site, (ids, seed) in seeds.items():
        responses = {method: list(pages(site, ids, method)) for method in ("", "/answers")}
        record = {
            "site": site,
            "seeds": seed,
            "taken": taken,
            "filter": FILTER,
            "question_ids": ids,
            "questions": [item for response in responses[""] for item in response["items"]],
            "answers": [item for response in responses["/answers"] for item in response["items"]],
        }
        target = out / f"{site}.json.gz"
        target.write_bytes(gzip.compress(json.dumps(record, ensure_ascii=False).encode(), mtime=0))
        calls = sum(map(len, responses.values()))
        print(
            f"  {site}: {len(record['questions'])} of {len(ids)} questions, {len(record['answers'])} answers, "
            f"{calls} calls, quota left {responses['/answers'][-1]['quota_remaining']}"
        )
        written.append(target)
    return written
