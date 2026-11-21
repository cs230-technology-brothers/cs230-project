"""Request helpers shared by the analyst routes, and their error type (a status and a code, never echoed input)."""

from fastapi import Request
from fastapi.responses import JSONResponse
from sqlalchemy import Engine

from rogue_server.api.ingest.errors import IngestError
from rogue_server.settings import Settings


class ApiError(IngestError):
    """Rendered as `{"error": code}` by the ingest error handler."""


def unauthenticated() -> ApiError:
    return ApiError(401, "unauthenticated")


def forbidden(code: str = "forbidden") -> ApiError:
    return ApiError(403, code)


def not_found() -> ApiError:
    return ApiError(404, "not_found")


def engine_of(request: Request) -> Engine:
    return request.app.state.engine


def settings_of(request: Request) -> Settings:
    return request.app.state.settings


def ip_of(request: Request) -> str | None:
    return request.client.host if request.client else None


async def handle_validation_error(_: Request, __: Exception) -> JSONResponse:
    """FastAPI's default 422 echoes the rejected input, which for a login body is the password."""
    return JSONResponse({"error": "invalid_request"}, status_code=422)
