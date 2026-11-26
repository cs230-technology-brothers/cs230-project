"""Errors of the ingest routes: a status and a code, never echoed input (architecture.md section 4)."""

from fastapi import Request
from fastapi.responses import JSONResponse


class IngestError(Exception):
    def __init__(self, status: int, code: str, headers: dict[str, str] | None = None) -> None:
        super().__init__(code)
        self.status = status
        self.code = code
        self.headers = headers or {}


def unauthorized() -> IngestError:
    return IngestError(401, "unauthorized", {"WWW-Authenticate": "Bearer"})


def retry_later(status: int, code: str, seconds: int) -> IngestError:
    return IngestError(status, code, {"Retry-After": str(max(1, seconds))})


async def handle_ingest_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, IngestError)
    return JSONResponse({"error": exc.code}, status_code=exc.status, headers=exc.headers)
