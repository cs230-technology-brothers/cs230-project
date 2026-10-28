"""The ASGI app of the `api` service: the ops routes and the ingest API (architecture.md sections 4 and 5)."""

import logging
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import Engine, text
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from rogue_server import scrub
from rogue_server.api import (
    alerts,
    audit,
    auth,
    detection,
    hostgroups,
    hosts,
    ingest,
    model,
    notifications,
    overview,
    sensor,
    sessions,
    suppressions,
    users,
)
from rogue_server.api.auth import guard
from rogue_server.api.bodylimit import BodyLimit
from rogue_server.api.deps import handle_validation_error
from rogue_server.api.ingest.limits import Inflight
from rogue_server.api.shared import ErrorBody
from rogue_server.db import make_engine
from rogue_server.migrate.schema import head_revision
from rogue_server.scrubpool import ScrubPool
from rogue_server.settings import Settings

log = logging.getLogger("rogue.api")

# Every API response is data that must not be cached or framed or sniffed. HSTS is the TLS front's job.
SECURITY_HEADERS: list[tuple[bytes, bytes]] = [
    (b"cache-control", b"no-store"),
    (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"cross-origin-resource-policy", b"same-origin"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=(), usb=(), payment=()"),
    (b"referrer-policy", b"no-referrer"),
    (b"x-content-type-options", b"nosniff"),
]
OWNED_HEADERS = {name for name, _ in SECURITY_HEADERS} | {b"x-request-id"}


class RequestMiddleware:
    """Request id, security headers and one credential-free access log line (route template, never the raw URL)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = uuid.uuid4().hex  # never taken from the client
        started = time.perf_counter()
        status = 500
        responding = False

        async def send_wrapper(message: Message) -> None:
            nonlocal status, responding
            if message["type"] == "http.response.start":
                responding = True
                status = message["status"]
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() not in OWNED_HEADERS]
                headers += SECURITY_HEADERS
                headers.append((b"x-request-id", request_id.encode()))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as exc:
            # Starlette's own 500 handler sits outside this middleware, so answer here to keep the headers.
            log.error("unhandled error (%s)", type(exc).__name__, extra={"request_id": request_id})
            if responding:
                raise
            await JSONResponse({"detail": "internal error"}, status_code=500)(scope, receive, send_wrapper)
        finally:
            route = scope.get("route")
            log.info(
                "request",
                extra={
                    "request_id": request_id,
                    "route": getattr(route, "path", "unmatched"),
                    "status": status,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                },
            )


def check_ready(engine: Engine) -> str | None:
    """None when ready, else the failing part. No detail leaves the process."""
    try:
        with engine.connect() as conn:
            version = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
            if version != head_revision():
                return "schema"
            release = conn.execute(
                text("SELECT r.scrubber_version FROM active_release a JOIN model_releases r ON r.tag = a.tag")
            ).scalar()
    except Exception as exc:
        log.warning("readiness: database unavailable (%s)", type(exc).__name__)
        return "database"
    # The api re-scrubs with its own scrubber; a release that expects another one would see different text.
    return "scrubber" if release is not None and release != scrub.SCRUBBER_VERSION else None


def _error_schema(app: FastAPI) -> None:
    """Our 422 is `{"error": "invalid_request"}` (handle_validation_error), not FastAPI's validation error list."""
    generate = app.openapi

    def openapi() -> dict[str, Any]:
        if app.openapi_schema is None:
            schema = generate()
            components = schema.setdefault("components", {}).setdefault("schemas", {})
            components.pop("HTTPValidationError", None)
            components.pop("ValidationError", None)
            ref = {"$ref": "#/components/schemas/ErrorBody"}
            components.setdefault("ErrorBody", ErrorBody.model_json_schema())
            for item in schema.get("paths", {}).values():
                for operation in item.values():
                    if "HTTPValidationError" in str(operation.get("responses", {}).get("422")):
                        operation["responses"]["422"] = {
                            "description": "Invalid request",
                            "content": {"application/json": {"schema": ref}},
                        }
        assert app.openapi_schema is not None
        return app.openapi_schema

    app.openapi = openapi  # ty: ignore[invalid-assignment]


def create_app(settings: Settings, engine: Engine | None = None, pool: ScrubPool | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        owned = engine is None
        app.state.settings = settings
        app.state.engine = engine if engine is not None else make_engine(_database_url(settings), "rogue-api")
        app.state.pool = pool if pool is not None else ScrubPool(settings.rogue_scrub_pool_size)
        app.state.inflight = Inflight()
        try:
            yield
        finally:
            app.state.pool.close()
            if owned:
                app.state.engine.dispose()

    # The interactive docs (and the unauthenticated schema) exist only in development. Elsewhere an admin can fetch
    # the schema; the docs UI is not served because the CSP forbids its scripts.
    docs = settings.development
    app = FastAPI(
        title="ROGUE",
        lifespan=lifespan,
        docs_url="/api/v1/docs" if docs else None,
        redoc_url=None,
        openapi_url="/api/v1/openapi.json" if docs else None,
    )
    app.add_middleware(BodyLimit)  # inside RequestMiddleware, so its 413 still gets the security headers
    app.add_middleware(RequestMiddleware)
    app.add_exception_handler(ingest.IngestError, ingest.handle_ingest_error)
    app.add_exception_handler(RequestValidationError, handle_validation_error)
    app.include_router(ingest.router)
    app.include_router(auth.router)
    app.include_router(hosts.router)
    app.include_router(hostgroups.router)
    app.include_router(suppressions.router)
    app.include_router(notifications.router)
    app.include_router(sessions.router)
    app.include_router(alerts.router)
    app.include_router(model.router)
    app.include_router(detection.router)
    app.include_router(overview.router)
    app.include_router(sensor.router)
    app.include_router(sensor.downloads)
    app.include_router(users.router)
    app.include_router(audit.router)
    _error_schema(app)

    if not docs:

        @app.get("/api/v1/openapi.json", include_in_schema=False, dependencies=[Depends(guard.admin)])
        def openapi_schema(request: Request) -> dict[str, Any]:
            return request.app.openapi()

    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", include_in_schema=False)
    def readyz(request: Request) -> JSONResponse:
        failing = check_ready(request.app.state.engine)
        if failing is None:
            return JSONResponse({"status": "ok"})
        log.warning("not ready: %s", failing)
        return JSONResponse({"status": "not ready"}, status_code=503)

    return app


def _database_url(settings: Settings) -> str:
    assert settings.database_url is not None
    return settings.database_url.get_secret_value()
