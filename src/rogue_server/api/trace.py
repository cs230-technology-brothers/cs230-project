"""The trace of a session: the rolling statistic after each event, recomputed from stored scores at read time.

The same definition as the worker's session statistic (architecture.md section 5): log-odds clipped to ±`clip`, a
rolling mean over the last `k` kept commands and CUSUM `S_n = max(0, S_{n-1} + l_n - kappa)`, in `(seq, part)` order.
The caller passes the `k` and `kappa` of the policy the session was scored under.
"""

from collections import deque
from collections.abc import Collection, Iterable
from itertools import groupby

from pydantic import BaseModel


class TracePoint(BaseModel):
    """The statistic after this event. `n_kept` is 0 (and the values null) before the first scored command."""

    n_kept: int
    rolling: float | None
    cusum: float | None


def trace_points(
    pieces: Iterable[tuple[int, float]], seqs: Collection[int], *, k: int, clip: float, kappa: float | None
) -> dict[int, TracePoint]:
    """`pieces` are `(seq, logodds)` of the scored pieces in `(seq, part)` order; the result has one point per seq."""
    window: deque[float] = deque(maxlen=k)
    cusum = 0.0
    kept = 0

    def point() -> TracePoint:
        if kept == 0:
            return TracePoint(n_kept=0, rolling=None, cusum=None)
        return TracePoint(n_kept=kept, rolling=sum(window) / len(window), cusum=cusum if kappa is not None else None)

    wanted = sorted(set(seqs))
    out: dict[int, TracePoint] = {}
    i = 0
    for seq, group in groupby(pieces, key=lambda p: p[0]):
        while i < len(wanted) and wanted[i] < seq:
            out[wanted[i]] = point()
            i += 1
        for _, value in group:
            value = max(-clip, min(clip, value))
            window.append(value)
            kept += 1
            if kappa is not None:
                cusum = max(0.0, cusum + value - kappa)
        if i < len(wanted) and wanted[i] == seq:
            out[seq] = point()
            i += 1
    for seq in wanted[i:]:
        out[seq] = point()
    return out
