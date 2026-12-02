"""A clock and an answer for tests of the limits on a call to a workspace's own model server (PRD-285 §5.12).

The time limit reads ``CallLimits.clock``; a test hands it a :class:`Clock` that moves only when the test,
or the answer, moves it. :class:`Chunks` is an answer's body below the pin, read in chunks.
"""
from __future__ import annotations

from typing import Iterable, Iterator, List, Optional

import httpx

from core.security.call_limits import bounded

#: How far an answer's chunk moves the clock on.
SECONDS_PER_CHUNK = 20.0


class Clock:
    """The time limit's clock: it moves only when the test (or the fake answer) moves it."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Chunks(httpx.SyncByteStream):
    """An answer read in ``chunks``; each chunk moves ``clock`` on by ``SECONDS_PER_CHUNK``. It records
    whether it was read, whether it was closed, and the time left the exchange had at each chunk."""

    def __init__(self, chunks: Iterable[bytes], clock: Optional[Clock] = None) -> None:
        self._chunks = list(chunks)
        self._clock = clock
        self.read = False
        self.closed = False
        self.time_left: List[Optional[float]] = []

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self._chunks:
            self.read = True
            self.time_left.append(bounded(None))
            if self._clock is not None:
                self._clock.now += SECONDS_PER_CHUNK
            yield chunk

    def close(self) -> None:
        self.closed = True
