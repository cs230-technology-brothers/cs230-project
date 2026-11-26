"""Body handling and request schema of the ingest contract, without a database: a stub route runs the same reader."""

import json
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from pydantic import ValidationError

from rogue_server.api.ingest import IngestError, handle_ingest_error
from rogue_server.api.ingest.body import MAX_KEYS
from rogue_server.api.ingest.routes import _read
from rogue_server.api.ingest.schema import MAX_TEXT_BYTES, Batch

from .ingest_util import batch, dump, event, gz, headers, session

MAX_BODY = 1024
MAX_INFLATED = 4096
HOST = "11111111-1111-4111-8111-111111111111"
Mutate = Callable[[dict[str, Any]], None]


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    app = FastAPI()
    app.add_exception_handler(IngestError, handle_ingest_error)

    @app.post("/t")
    async def read(request: Request) -> JSONResponse:
        limit = (MAX_BODY, MAX_INFLATED) if request.query_params.get("small") else (1 << 20, 4 << 20)
        await _read(request, Batch, *limit)
        return JSONResponse({"ok": True})

    with TestClient(app) as test_client:
        yield test_client


def good() -> dict[str, Any]:
    return batch(HOST, [session([event(0), event(1, "shell_c", "echo hi")])], scrubber_version="v1")


def post(client: TestClient, content: Any, *, small: bool = False, **kwargs: Any) -> Any:
    return client.post("/t?small=1" if small else "/t", content=content, **kwargs)


def test_a_valid_batch_is_read(client: TestClient) -> None:
    assert post(client, dump(good()), headers=headers()).status_code == 200
    assert post(client, gz(dump(good())), headers=headers(gzipped=True)).status_code == 200


def test_a_timestamp_with_no_utc_representation_is_a_validation_error_not_an_overflow() -> None:
    body = batch(HOST, [session([event(0, ts="9999-12-31T23:59:59-14:00")])], scrubber_version="v1")
    with pytest.raises(ValidationError):
        Batch.model_validate(body)


def test_an_oversize_compressed_body_is_413(client: TestClient) -> None:
    assert post(client, b"x" * (MAX_BODY + 1), small=True, headers=headers()).status_code == 413


def test_an_oversize_chunked_body_is_413_without_a_content_length(client: TestClient) -> None:
    chunks = iter([b"x" * 600, b"x" * 600])
    response = post(client, chunks, small=True, headers=headers())
    assert (response.status_code, response.json()) == (413, {"error": "body_too_large"})


def test_an_oversize_inflated_body_is_413(client: TestClient) -> None:
    body = gz(b'"' + b"a" * (MAX_INFLATED + 100) + b'"')
    assert len(body) < MAX_BODY
    assert post(client, body, small=True, headers=headers(gzipped=True)).status_code == 413


def test_a_gzip_bomb_is_413(client: TestClient) -> None:
    bomb = gz(b"0" * (64 << 20))
    assert len(bomb) < 1 << 20
    response = post(client, bomb, headers=headers(gzipped=True))
    assert (response.status_code, response.json()) == (413, {"error": "body_too_large"})


@pytest.mark.parametrize("encoding", ["br", "deflate", "gzip, br", "identity"])
def test_an_unsupported_encoding_is_415(client: TestClient, encoding: str) -> None:
    response = post(client, dump(good()), headers={**headers(), "Content-Encoding": encoding})
    assert (response.status_code, response.json()) == (415, {"error": "unsupported_encoding"})


def test_a_wrong_media_type_is_415(client: TestClient) -> None:
    response = post(client, dump(good()), headers={"Content-Type": "text/plain"})
    assert response.status_code == 415


def test_a_corrupt_or_trailing_gzip_is_400(client: TestClient) -> None:
    assert post(client, b"not gzip", headers=headers(gzipped=True)).status_code == 400
    assert post(client, gz(dump(good())) + b"junk", headers=headers(gzipped=True)).status_code == 400
    assert post(client, gz(dump(good()))[:-8], headers=headers(gzipped=True)).status_code == 400


@pytest.mark.parametrize("body", [b"{", b"\xff\xfe", b'{"a": NaN}', b'{"a": Infinity}', b""])
def test_malformed_json_is_400(client: TestClient, body: bytes) -> None:
    response = post(client, body, headers=headers())
    assert (response.status_code, response.json()) == (400, {"error": "malformed_json"})


def test_deeply_nested_json_is_422(client: TestClient) -> None:
    nested: Any = "x"
    for _ in range(12):
        nested = {"k": nested}
    assert post(client, dump(nested), headers=headers()).json() == {"error": "json_too_deep"}
    assert post(client, dump([[["x"]] * 3] * 3), headers=headers()).status_code == 422  # valid depth, not a batch
    assert post(client, b"[" * 200_000, headers=headers()).status_code in (400, 422)


def test_a_json_recursion_bomb_does_not_crash(client: TestClient) -> None:
    response = post(client, b"[" * 400_000 + b"]" * 400_000, headers=headers())
    assert response.status_code == 422


def test_too_many_keys_is_422(client: TestClient) -> None:
    body = dump({f"k{i}": 0 for i in range(MAX_KEYS + 1)})
    assert len(body) < 1 << 20
    assert post(client, body, headers=headers()).json() == {"error": "too_many_keys"}


def test_a_nul_is_422_and_the_input_is_not_echoed(client: TestClient) -> None:
    for text in ("before\u0000after-marker", "marker\u0000"):
        data = good()
        data["sessions"][0]["events"][0]["text"] = text
        response = post(client, dump(data), headers=headers())
        assert (response.status_code, response.json()) == (422, {"error": "nul_in_string"})
        assert "marker" not in response.text
    data = good()
    data["sessions"][0]["events"][0]["context"]["comm"] = "ba\u0000sh"
    assert post(client, dump(data), headers=headers()).status_code == 422
    assert post(client, b'{"a\\u0000b": 1}', headers=headers()).status_code == 422


def test_a_schema_error_is_a_bare_code(client: TestClient) -> None:
    data = good()
    data["secret-marker"] = "secret-marker"
    response = post(client, dump(data), headers=headers())
    assert (response.status_code, response.json()) == (422, {"error": "invalid_body"})
    assert "marker" not in response.text


def _extra_top(b: dict[str, Any]) -> None:
    b["surprise"] = 1


def _extra_event(b: dict[str, Any]) -> None:
    b["sessions"][0]["events"][0]["surprise"] = 1


def _extra_context(b: dict[str, Any]) -> None:
    b["sessions"][0]["events"][0]["context"]["surprise"] = 1


def _cause_on_typed_line(b: dict[str, Any]) -> None:
    b["sessions"][0]["events"][1]["kind"] = "typed_line"
    b["sessions"][0]["events"][1]["cause"] = {"seq": 0}


def _equal_seq(b: dict[str, Any]) -> None:
    b["sessions"][0]["events"][1]["seq"] = 0


def _decreasing_seq(b: dict[str, Any]) -> None:
    b["sessions"][0]["events"][0]["seq"] = 5


def _bad_kind(b: dict[str, Any]) -> None:
    b["sessions"][0]["events"][0]["redactions"] = {"not_a_kind": 1}


def _zero_count(b: dict[str, Any]) -> None:
    b["sessions"][0]["events"][0]["redactions"] = {"private_key": 0}


def _same_session_cause_cycle(b: dict[str, Any]) -> None:
    b["sessions"][0]["events"][1]["cause"] = {"seq": 1}


def _forward_cause(b: dict[str, Any]) -> None:
    b["sessions"][0]["events"][1]["cause"] = {"seq": 7}


def _is_shell_on_typed_line(b: dict[str, Any]) -> None:
    b["sessions"][0]["events"][0]["is_shell"] = True


def _naive_timestamp(b: dict[str, Any]) -> None:
    b["sent_at"] = "2026-10-25T12:00:00"


def _int_as_string(b: dict[str, Any]) -> None:
    b["sessions"][0]["events"][0]["seq"] = "0"


def _bad_uuid(b: dict[str, Any]) -> None:
    b["batch_id"] = "not-a-uuid"


def _duplicate_session(b: dict[str, Any]) -> None:
    b["sessions"].append(b["sessions"][0])


def _long_text(b: dict[str, Any]) -> None:
    b["sessions"][0]["events"][0]["text"] = "é" * 9000


def _bad_version(b: dict[str, Any]) -> None:
    b["scrubber_version"] = "has space"


def _negative_stat(b: dict[str, Any]) -> None:
    b["capture_stats"] = {"lost": -1}


def _bad_end_reason(b: dict[str, Any]) -> None:
    b["sessions"][0]["end_reason"] = "crash"


def _session_in_the_future(b: dict[str, Any]) -> None:
    b["sessions"][0]["started_at"] = "2099-01-01T00:00:00Z"


def _event_in_the_future(b: dict[str, Any]) -> None:
    b["sessions"][0]["events"][1]["ts"] = "2099-01-01T00:00:00Z"


@pytest.mark.parametrize(
    "mutate",
    [
        _extra_top,
        _extra_event,
        _extra_context,
        _cause_on_typed_line,
        _equal_seq,
        _decreasing_seq,
        _bad_kind,
        _zero_count,
        _same_session_cause_cycle,
        _forward_cause,
        _is_shell_on_typed_line,
        _naive_timestamp,
        _int_as_string,
        _bad_uuid,
        _duplicate_session,
        _long_text,
        _bad_version,
        _negative_stat,
        _bad_end_reason,
        _session_in_the_future,
        _event_in_the_future,
    ],
)
def test_the_schema_rejects(mutate: Mutate) -> None:
    data = good()
    mutate(data)
    with pytest.raises(ValidationError):
        Batch.model_validate_json(json.dumps(data), strict=True)


def test_an_event_text_at_the_cap_is_accepted_and_one_byte_over_is_not() -> None:
    cap = MAX_TEXT_BYTES
    data = good()
    data["sessions"][0]["events"][0]["text"] = "a" * cap
    Batch.model_validate_json(json.dumps(data), strict=True)
    data["sessions"][0]["events"][0]["text"] = "a" * (cap + 1)
    with pytest.raises(ValidationError):
        Batch.model_validate_json(json.dumps(data), strict=True)


def test_a_crafted_event_at_the_cap_splits_in_bounded_time() -> None:
    """The largest accepted text must not make the model's own splitter slow (a quote that never closes, nesting)."""
    from rogue_authorship.text import split_commands

    crafted = [
        "'" * MAX_TEXT_BYTES,
        'echo "' + "$(" * (MAX_TEXT_BYTES // 3),
        "a;" * (MAX_TEXT_BYTES // 2),
        "\\" * MAX_TEXT_BYTES,
    ]
    start = time.perf_counter()
    for text in crafted:
        split_commands(text)
    assert time.perf_counter() - start < 2.0


def test_the_schema_accepts_causes_across_sessions_and_known_kinds() -> None:
    other = "22222222-2222-4222-8222-222222222222"
    data = good()
    data["sessions"][0]["events"][1]["cause"] = {"session_id": other, "seq": 99}
    data["sessions"][0]["events"][0]["redactions"] = {"private_key": 2}
    data["sessions"].append(session([event(0, "exec", "/bin/sh", is_shell=True)]))
    Batch.model_validate_json(json.dumps(data), strict=True)
