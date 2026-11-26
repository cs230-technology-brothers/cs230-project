"""The ingest routes (architecture.md section 4). All are authenticated and none reads a cookie: a host presents a
Bearer token (`rge_` to enroll, `rgh_` for everything else). Bodies are decoded by hand (`body.py`) so size,
encoding, depth and NUL are checked before any model sees them, and errors are `{"error": code}` with no input.
"""

from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError
from sqlalchemy import Engine

from rogue_server.api.ingest import auth, body, store
from rogue_server.api.ingest.errors import IngestError, unauthorized
from rogue_server.api.ingest.limits import Inflight
from rogue_server.api.ingest.schema import (
    MAX_CONTEXT_BYTES,
    MAX_EVENTS,
    MAX_SESSIONS,
    MAX_TEXT_BYTES,
    Batch,
    EnrollRequest,
    RotateRequest,
)
from rogue_server.scrubpool import ScrubPool
from rogue_server.settings import Settings
from rogue_server.tokens import bearer, parse_token

router = APIRouter(prefix="/api/v1/ingest", tags=["ingest"])
SMALL_BODY = 4096
REQUESTS_PER_MINUTE = 120  # authenticated /batches requests per host, failures counting twice


def _engine(request: Request) -> Engine:
    return request.app.state.engine


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _ip(request: Request) -> str | None:
    return request.client.host if request.client else None


def _token(request: Request) -> Any:
    value = bearer(request.headers.get("authorization"))
    return parse_token(value) if value is not None else None


def _validate[M: BaseModel](model: type[M], data: bytes) -> M:
    body.parse_json(data)  # depth, keys and NUL, before Pydantic
    try:
        return model.model_validate_json(data, strict=True)
    except ValidationError:
        raise IngestError(422, "invalid_body") from None


async def _read[M: BaseModel](request: Request, model: type[M], max_body: int, max_inflated: int) -> M:
    data = await body.read_body(request, max_body, max_inflated)
    return await run_in_threadpool(lambda: _validate(model, data))


async def _host(request: Request) -> auth.HostAuth:
    return await run_in_threadpool(auth.authenticate_host, _engine(request), _token(request), _ip(request))


@router.post("/enroll", response_model=None)
async def enroll(request: Request) -> JSONResponse:
    parsed = _token(request)
    if parsed is None or parsed.kind != "rge":
        await run_in_threadpool(
            auth.hit_rate_limit, _engine(request), f"enroll:{_ip(request) or 'unknown'}", auth.ENROLL_PER_IP_HOUR, 2
        )
        raise unauthorized()
    payload = await _read(request, EnrollRequest, SMALL_BODY, SMALL_BODY)
    issued = await run_in_threadpool(
        auth.enroll, _engine(request), parsed, payload.sensor_version, _ip(request), _settings(request)
    )
    return JSONResponse(issued)


@router.post("/token/rotate", response_model=None)
async def rotate(request: Request) -> JSONResponse:
    host = await _host(request)
    payload = await _read(request, RotateRequest, SMALL_BODY, SMALL_BODY)
    issued = await run_in_threadpool(
        auth.rotate, _engine(request), host, payload.rotation_id, _ip(request), _settings(request)
    )
    return JSONResponse(issued)


@router.get("/config", response_model=None)
async def config(request: Request) -> JSONResponse:
    await _host(request)
    settings = _settings(request)
    key = settings.rogue_name_hmac_key
    if key is None:
        raise IngestError(503, "not_configured")
    engine = _engine(request)

    def expected() -> str:
        with engine.connect() as conn:
            return store.active_release(conn, settings).scrubber_version

    return JSONResponse(
        {
            "limits": {
                "max_body_bytes": settings.rogue_ingest_max_body_kb * 1024,
                "max_inflated_bytes": settings.rogue_ingest_max_inflated_kb * 1024,
                "max_events": min(MAX_EVENTS, settings.rogue_ingest_max_events),
                "max_sessions": MAX_SESSIONS,
                "max_text_bytes": MAX_TEXT_BYTES,
                "max_context_bytes": MAX_CONTEXT_BYTES,
                "batches_per_minute": store.BATCHES_PER_MINUTE,
            },
            "scrubber_version": await run_in_threadpool(expected),
            "name_hmac_key": key.get_secret_value(),
            "server_time": store.iso(datetime.now(UTC)),
        }
    )


@router.post("/batches", response_model=None)
async def batches(request: Request) -> JSONResponse:
    host = await _host(request)
    engine, settings = _engine(request), _settings(request)
    inflight: Inflight = request.app.state.inflight
    # Every authenticated request counts once; one the host got wrong counts twice (not 429: that one is ours).
    await run_in_threadpool(
        auth.hit_rate_limit, engine, f"batches:{host.host_id}", REQUESTS_PER_MINUTE, 1, window="minute"
    )
    with inflight.enter(host.host_id, settings.rogue_ingest_max_inflight_per_host):  # before the body is read
        try:
            return await _store_batch(request, host)
        except IngestError as exc:
            if 400 <= exc.status < 500 and exc.status != 429:
                await run_in_threadpool(auth.count_hits, engine, f"batches:{host.host_id}", 1, window="minute")
            raise


async def _store_batch(request: Request, host: auth.HostAuth) -> JSONResponse:
    engine, settings = _engine(request), _settings(request)
    pool: ScrubPool = request.app.state.pool
    await run_in_threadpool(store.check_batch_rate, engine, host.host_id)
    batch = await _read(
        request, Batch, settings.rogue_ingest_max_body_kb * 1024, settings.rogue_ingest_max_inflated_kb * 1024
    )
    if str(batch.host_id) != host.host_id:
        await run_in_threadpool(_audit_mismatch, engine, host, _ip(request))
        raise IngestError(403, "host_mismatch")
    if sum(len(s.events) for s in batch.sessions) > settings.rogue_ingest_max_events:
        raise IngestError(422, "too_many_events")
    prior = await run_in_threadpool(store.stored_response, engine, batch.batch_id, host.host_id)
    if prior is not None:
        return JSONResponse(prior, status_code=200)
    scrubbed = await run_in_threadpool(store.rescrub, engine, settings, pool, host.host_id, batch)
    status, response = await run_in_threadpool(
        store.store_batch, engine, settings, host.host_id, batch, scrubbed, _ip(request)
    )
    return JSONResponse(response, status_code=status)


def _audit_mismatch(engine: Engine, host: auth.HostAuth, ip: str | None) -> None:
    hits, _ = auth.count_hits(engine, f"mismatch:{host.host_id}", window="minute")
    if hits > 1:  # one audit row per host per minute
        return
    with engine.begin() as conn:
        auth.audit(
            conn,
            "ingest.host_mismatch",
            actor_type="host",
            actor_id=host.host_id,
            target_type="host_token",
            target_id=host.token_id,
            ip=ip,
        )
