"""Per-host limits of `/batches` that act before the body is read."""

from collections.abc import Generator
from contextlib import contextmanager

from rogue_server.api.ingest.errors import retry_later


class Inflight:
    """Requests in flight per key, counted in this process. Only touched from the event loop, so it needs no lock."""

    def __init__(self) -> None:
        self._count: dict[str, int] = {}

    @contextmanager
    def enter(self, key: str, cap: int) -> Generator[None]:
        n = self._count.get(key, 0)
        if n >= cap:
            raise retry_later(429, "too_many_requests", 2)
        self._count[key] = n + 1
        try:
            yield
        finally:
            if self._count[key] <= 1:
                del self._count[key]
            else:
                self._count[key] -= 1
