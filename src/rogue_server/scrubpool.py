"""The re-scrub pool of architecture.md section 4: worker processes with a hard kill.

Python `re` cannot be interrupted in a thread, so each text is sent to a child process that is killed when it overruns
the per-event budget. A batch has an overall budget too, and one host may hold at most `per_host` workers at a time.
The children get no environment beyond PATH and PYTHONPATH, so a scrubber bug cannot leak a secret from the api.

The batch budget is a wall-clock cap that includes respawns. When it runs out before every event was tried, the whole
batch is refused (`BudgetExhaustedError`, a 503) so the sensor resends it: an event is quarantined as a timeout only
when it alone overran its own budget. A caller that has refused the same batch often enough passes `partial_ok`: the
events not finished in time then come back `skipped` instead. At most `size + queue` threads are ever inside
`scrub_batch`.
"""

import contextlib
import importlib
import json
import os
import select
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

DEFAULT_TARGET = "rogue_server.scrub:scrub"
EVENT_BUDGET_S = 0.25
BATCH_BUDGET_S = 5.0
PER_HOST = 2
WAIT_S = 5.0
START_TIMEOUT_S = 10.0
MAX_FRAME = 1 << 20
HEADER = struct.Struct(">I")


@dataclass(frozen=True)
class ScrubResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)
    timed_out: bool = False
    skipped: bool = False  # never finished: the batch budget ran out first (only with `partial_ok`)


class PoolBusyError(Exception):
    """No worker became free within the wait, or too many callers are already queued: answer 503."""


class BudgetExhaustedError(Exception):
    """The batch budget ran out before every event was tried: answer 503, store nothing."""


class _Worker:
    def __init__(self, target: str, start_timeout: float = START_TIMEOUT_S) -> None:
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": os.pathsep.join(sys.path), "PYTHONHASHSEED": "0"}
        self.proc = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
            [sys.executable, "-m", "rogue_server.scrubpool", target],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            env=env,
            close_fds=True,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._in = self.proc.stdin.fileno()
        self._out = self.proc.stdout.fileno()
        self.alive = True
        if self._read(1, time.monotonic() + start_timeout) != b"R":
            self.kill()
            raise RuntimeError("scrub worker did not start")

    def _read(self, n: int, deadline: float) -> bytes | None:
        chunks: list[bytes] = []
        while n > 0:
            wait = deadline - time.monotonic()
            if wait <= 0 or not select.select([self._out], [], [], wait)[0]:
                return None
            chunk = os.read(self._out, n)
            if not chunk:
                return None
            chunks.append(chunk)
            n -= len(chunk)
        return b"".join(chunks)

    def request(self, text: str, timeout: float) -> ScrubResult | None:
        """None on a timeout, a crash or a bad reply; the caller kills the worker."""
        deadline = time.monotonic() + timeout
        data = text.encode()
        try:
            frame = HEADER.pack(len(data)) + data
            while frame:
                frame = frame[os.write(self._in, frame) :]
            header = self._read(HEADER.size, deadline)
            if header is None:
                return None
            (size,) = HEADER.unpack(header)
            if size > MAX_FRAME:
                return None
            body = self._read(size, deadline)
            if body is None:
                return None
            reply = json.loads(body)
            return ScrubResult(text=reply["text"], counts=reply["counts"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def kill(self) -> None:
        self.alive = False
        with contextlib.suppress(OSError):
            self.proc.kill()
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            self.proc.wait(timeout=2)
        for stream in (self.proc.stdin, self.proc.stdout):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()


class ScrubPool:
    def __init__(
        self,
        size: int = 4,
        *,
        event_budget_s: float = EVENT_BUDGET_S,
        batch_budget_s: float = BATCH_BUDGET_S,
        per_host: int = PER_HOST,
        wait_s: float = WAIT_S,
        queue: int | None = None,
        target: str = DEFAULT_TARGET,
    ) -> None:
        self.event_budget_s = event_budget_s
        self.batch_budget_s = batch_budget_s
        self.per_host = per_host
        self.wait_s = wait_s
        self.target = target
        self._slots = threading.BoundedSemaphore(size)
        self._admitted = threading.BoundedSemaphore(size + (size if queue is None else queue))
        self._idle: list[_Worker] = []
        self._hosts: dict[str, threading.BoundedSemaphore] = {}
        self._lock = threading.Lock()
        self._closed = False

    def _host_semaphore(self, host: str) -> threading.BoundedSemaphore:
        with self._lock:
            return self._hosts.setdefault(host, threading.BoundedSemaphore(self.per_host))

    def scrub_batch(self, host: str, texts: list[str], *, partial_ok: bool = False) -> list[ScrubResult]:
        """One result per text. Raises PoolBusyError when the pool's queue is full or this host's slots or the pool
        stay busy past the wait, and BudgetExhaustedError when the batch budget ends before every event was tried
        (unless `partial_ok`, which marks the rest `skipped`)."""
        if not texts:
            return []
        if not self._admitted.acquire(blocking=False):  # bounds the threadpool threads parked here
            raise PoolBusyError
        try:
            waited_until = time.monotonic() + self.wait_s
            host_slot = self._host_semaphore(host)
            if not host_slot.acquire(timeout=self.wait_s):
                raise PoolBusyError
            try:
                if not self._slots.acquire(timeout=max(0.0, waited_until - time.monotonic())):
                    raise PoolBusyError
                try:
                    return self._run(texts, partial_ok)
                finally:
                    self._slots.release()
            finally:
                host_slot.release()
        finally:
            self._admitted.release()

    def _run(self, texts: list[str], partial_ok: bool) -> list[ScrubResult]:
        results: list[ScrubResult] = []
        try:
            self._fill(texts, results)
        except BudgetExhaustedError:
            if not partial_ok:
                raise
            results.extend(ScrubResult(text="", skipped=True) for _ in texts[len(results) :])
        return results

    def _fill(self, texts: list[str], results: list[ScrubResult]) -> None:
        deadline = time.monotonic() + self.batch_budget_s
        worker: _Worker | None = None
        try:
            worker = self._take(deadline)
            for text in texts:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise BudgetExhaustedError
                if not worker.alive:
                    worker = _Worker(self.target, min(START_TIMEOUT_S, left))
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise BudgetExhaustedError
                result = worker.request(text, min(self.event_budget_s, left))
                if result is not None:
                    results.append(result)
                    continue
                worker.kill()
                if left < self.event_budget_s:  # the batch cap cut this attempt short, not the event's own budget
                    raise BudgetExhaustedError
                results.append(ScrubResult(text="", timed_out=True))
        except RuntimeError:
            if time.monotonic() < deadline:
                raise  # a worker that failed to start for another reason
            raise BudgetExhaustedError from None
        finally:
            if worker is not None:
                self._give_back(worker)

    def _take(self, deadline: float) -> _Worker:
        with self._lock:
            while self._idle:
                worker = self._idle.pop()
                if worker.alive and worker.proc.poll() is None:
                    return worker
                worker.kill()
        return _Worker(self.target, min(START_TIMEOUT_S, max(0.0, deadline - time.monotonic())))

    def _give_back(self, worker: _Worker) -> None:
        with self._lock:
            if worker.alive and not self._closed:
                self._idle.append(worker)
                return
        worker.kill()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            idle, self._idle = self._idle, []
        for worker in idle:
            worker.kill()


def _serve(target: str) -> None:
    module, _, name = target.partition(":")
    fn = getattr(importlib.import_module(module), name)
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    stdout.write(b"R")
    stdout.flush()
    while True:
        header = stdin.read(HEADER.size)
        if len(header) < HEADER.size:
            return
        (size,) = HEADER.unpack(header)
        text = stdin.read(size).decode()
        scrubbed, counts = fn(text)
        body = json.dumps({"text": scrubbed, "counts": dict(counts)}).encode()
        stdout.write(HEADER.pack(len(body)) + body)
        stdout.flush()


if __name__ == "__main__":
    _serve(sys.argv[1])
