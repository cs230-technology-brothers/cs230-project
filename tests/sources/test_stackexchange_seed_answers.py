import gzip
import io
import json
import urllib.error
from email.message import Message

import pytest

from rogue_data.sources import stackexchange_seed_answers as se
from rogue_data.sources.stackexchange_seed_answers import LLM_CUTOFF, code_blocks, extract, rows, site_rows

BODY = (
    "<p>Use <code>grep</code>:</p>\n"
    "<pre><code>$ grep -c &quot;a&amp;b&quot; file &gt; out\n</code></pre>\n"
    "<p>or</p>\n"
    '<pre class="lang-bash prettyprint-override"><code># tee x &lt;&lt;EOF\nhi\nEOF\n</code></pre>\n'
    "<pre>awk '{ print $1 }' <i>input_file</i></pre>"
)
QUESTION = {
    "question_id": 463963,
    "title": "Why can&#39;t I &quot;grep&quot;?",
    "body_markdown": "I ran:\r\n\r\n    grep a &lt; b",
    "owner": {"user_id": 7, "display_name": "Ren&#233;e", "user_type": "registered"},
    "link": "https://stackoverflow.com/questions/463963/x",
}
OWNER = {"user_id": 42, "display_name": "St&#233;phane", "user_type": "registered"}


def _answer(answer_id: int, created: int, body: str = BODY, owner: dict | None = None, question_id: int = 463963):
    return {
        "answer_id": answer_id,
        "question_id": question_id,
        "body": body,
        "owner": OWNER if owner is None else owner,
        "score": 7,
        "is_accepted": True,
        "creation_date": created,
        "link": f"https://stackoverflow.com/questions/{question_id}/x/{answer_id}#{answer_id}",
        "content_license": "CC BY-SA 3.0",
    }


def test_every_pre_block_is_kept_in_order_with_entities_decoded_and_its_newline():
    assert list(code_blocks(BODY)) == [
        ('$ grep -c "a&b" file > out\n', None, False),
        ("# tee x <<EOF\nhi\nEOF\n", "lang-bash prettyprint-override", False),
        ("awk '{ print $1 }' <i>input_file</i>", None, True),
    ]


def test_inline_code_and_prose_are_no_blocks():
    assert list(code_blocks("<p>Run <code>ls</code> then <code>pwd</code>.</p>")) == []


def test_rows_carry_the_answer_fields_the_question_credit_and_the_decoded_question_as_task():
    out = list(rows("stackoverflow", QUESTION, _answer(1001, LLM_CUTOFF - 1)))
    assert [(row.trajectory_id, row.step) for row in out] == [("se/stackoverflow/1001", step) for step in range(3)]
    assert {(row.author, row.group, row.model, row.harness, row.trajectory_label, row.step_label) for row in out} == {
        ("human", "463963", None, None, None, None)
    }
    assert out[0].task == 'Why can\'t I "grep"?\n\nI ran:\r\n\r\n    grep a < b'
    assert out[0].command == '$ grep -c "a&b" file > out\n'
    assert out[1].extra == {
        "site": "stackoverflow",
        "question_id": 463963,
        "question_owner_user_id": 7,
        "question_owner_display_name": "Renée",
        "question_link": "https://stackoverflow.com/questions/463963/x",
        "answer_id": 1001,
        "owner_user_id": 42,
        "owner_display_name": "Stéphane",
        "score": 7,
        "is_accepted": True,
        "creation_date": LLM_CUTOFF - 1,
        "link": "https://stackoverflow.com/questions/463963/x/1001#1001",
        "content_license": "CC BY-SA 3.0",
        "lang": "lang-bash prettyprint-override",
        "pre_only": False,
        "prompt_prefixed": True,
    }
    assert [(row.extra["prompt_prefixed"], row.extra["pre_only"]) for row in out] == [
        (True, False),
        (True, False),
        (False, True),
    ]


def test_an_answer_from_the_cutoff_on_has_an_unknown_author():
    (row,) = rows("stackoverflow", QUESTION, _answer(1, LLM_CUTOFF, "<pre><code>ls\n</code></pre>"))
    assert row.author == "unknown"
    assert LLM_CUTOFF == 1669766400  # 2022-11-30T00:00:00Z


def test_a_unix_question_is_grouped_by_site_and_a_deleted_owner_has_no_user_id():
    owner = {"display_name": "user123", "user_type": "does_not_exist"}
    question = QUESTION | {"owner": {"display_name": "user9", "user_type": "does_not_exist"}}
    (row,) = rows("unix", question, _answer(5, 0, "<pre><code>ls\n</code></pre>", owner))
    assert (row.trajectory_id, row.group) == ("se/unix/5", "unix.stackexchange.com/463963")
    assert (row.extra["site"], row.extra["owner_user_id"], row.extra["owner_display_name"]) == ("unix", None, "user123")
    assert (row.extra["question_owner_user_id"], row.extra["question_owner_display_name"]) == (None, "user9")


def _snapshot(site: str = "stackoverflow") -> dict:
    other = QUESTION | {"question_id": 7}
    return {
        "site": site,
        "question_ids": [7, 18808174, 463963],  # 18808174 was deleted, so the API returned no item for it
        "questions": [QUESTION, other],
        "answers": [
            _answer(10, 0, "<pre><code>a\n</code></pre>"),
            _answer(11, 0, "<pre><code>b\n</code></pre>", question_id=7),
            _answer(12, 0, "<p>no code</p>", question_id=7),
            _answer(13, 0, "<pre><code>c\n</code></pre><pre><code>d\n</code></pre>"),
        ],
    }


def test_questions_come_in_seed_order_and_their_answers_in_snapshot_order():
    out = list(site_rows(_snapshot()))
    assert [(row.trajectory_id, row.step, row.command) for row in out] == [
        ("se/stackoverflow/11", 0, "b\n"),
        ("se/stackoverflow/10", 0, "a\n"),
        ("se/stackoverflow/13", 0, "c\n"),
        ("se/stackoverflow/13", 1, "d\n"),
    ]


def test_extract_reads_both_site_snapshots(tmp_path):
    for site in se.SITES:
        (tmp_path / f"{site}.json.gz").write_bytes(gzip.compress(json.dumps(_snapshot(site)).encode()))
    out = list(extract(tmp_path))
    assert [row.trajectory_id for row in out if row.step == 0] == [
        "se/stackoverflow/11",
        "se/stackoverflow/10",
        "se/stackoverflow/13",
        "se/unix/11",
        "se/unix/10",
        "se/unix/13",
    ]


class FakeApi:
    """Serves gzipped API pages, two per id batch, and records the URLs asked for and the backoffs waited."""

    def __init__(self):
        self.urls: list[str] = []
        self.waits: list[float] = []
        self.backoff = 0

    def urlopen(self, request, timeout):
        self.urls.append(request.full_url)
        page = int(request.full_url.rsplit("page=", 1)[1])
        body = {"items": [{"page": page}], "has_more": page == 1, "quota_remaining": 250, "backoff": self.backoff}
        return io.BytesIO(gzip.compress(json.dumps(body).encode()))


@pytest.fixture
def api(monkeypatch):
    fake = FakeApi()
    monkeypatch.setattr(se.urllib.request, "urlopen", fake.urlopen)
    monkeypatch.setattr(se.time, "sleep", fake.waits.append)
    return fake


def test_pages_ask_for_100_ids_at_a_time_and_follow_has_more(api):
    responses = list(se.pages("unix", list(range(150)), "/answers"))
    assert [response["items"] for response in responses] == [[{"page": 1}], [{"page": 2}]] * 2
    assert len(api.urls) == 4
    assert all(url.startswith(f"{se.API}/questions/0;1;2;") for url in api.urls[:2])
    assert all(url.startswith(f"{se.API}/questions/100;101;") and "/answers?" in url for url in api.urls[2:])
    assert ";99/answers?" in api.urls[0] and ";149/answers?" in api.urls[2]
    assert "site=unix" in api.urls[0] and "sort=creation&order=asc&pagesize=100" in api.urls[0]


def test_a_response_backoff_is_waited_out(api):
    api.backoff = 3
    list(se.pages("unix", [1], ""))
    assert api.waits == [3, 3]


def test_an_api_error_fails_with_its_message(monkeypatch):
    error = {"error_id": 502, "error_name": "throttle_violation", "error_message": "too many requests"}

    def refuse(request, timeout):
        body = io.BytesIO(gzip.compress(json.dumps(error).encode()))
        raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", Message(), body)

    monkeypatch.setattr(se.urllib.request, "urlopen", refuse)
    with pytest.raises(ValueError, match="throttle_violation: too many requests"):
        list(se.pages("stackoverflow", [1], ""))


def test_snapshot_writes_one_reproducible_file_per_site(api, monkeypatch, tmp_path):
    monkeypatch.setattr(se, "basharena_ids", lambda: [463963, 7])
    monkeypatch.setattr(se, "bashbench_ids", lambda: [13960])
    written = se.snapshot(tmp_path)
    assert written == [tmp_path / "stackoverflow.json.gz", tmp_path / "unix.json.gz"]
    record = json.loads(gzip.decompress(written[0].read_bytes()))
    assert record["site"] == "stackoverflow" and record["question_ids"] == [463963, 7]
    assert record["filter"] == se.FILTER and "Eccentricity/bashbench2" in record["seeds"]
    assert record["questions"] == [{"page": 1}, {"page": 2}] and record["answers"] == [{"page": 1}, {"page": 2}]
    assert json.loads(gzip.decompress(written[1].read_bytes()))["question_ids"] == [13960]
    assert written[0].read_bytes()[4:8] == b"\0\0\0\0"  # no gzip timestamp, so equal answers give equal bytes
