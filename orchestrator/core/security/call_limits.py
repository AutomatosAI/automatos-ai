"""The limits a pinned call can be held to, and the deadline every socket operation of it reads.

``pinned_http.PinnedTransport`` holds a call to these when its caller gives it ``CallLimits`` (PRD-285
§5.12: a call to a workspace's own model server on a shared install; Azure's calls get none):

- **a total time limit for the whole exchange**: connecting, the TLS handshake, sending the request,
  the answer's headers and its body. Every socket operation of the exchange gets the smaller of its own
  timeout and the time left (``DeadlineBackend``, ``DeadlineStream``); with no time left it raises
  ``AnswerTookTooLong``, and a timeout the deadline shortened is reported as ``AnswerTookTooLong`` too.
  A connection is kept alive across exchanges, so the deadline belongs to the exchange: the transport
  makes it current (``exchange``) only while that exchange's own I/O runs, on whichever thread runs it;
- **a size limit per answer** and **a number of calls in flight per workspace** (``pinned_http``).

Each limit raises its own ``CallLimitReached``. An SDK client built over such a transport is built with
no retries, so a call held to limits is tried once.
"""
from __future__ import annotations

import contextvars
import ssl
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Optional

import httpcore

# A write is sent in pieces of at most this many bytes (one TLS record), each with the time left, so a
# server that takes the request slowly cannot stretch one write past the deadline.
WRITE_PIECE_BYTES = 16 * 1024


class CallLimitReached(Exception):
    """A limit on a call was reached (``CallLimits``)."""


class AnswerTookTooLong(CallLimitReached):
    """The exchange was still going when its total time limit ran out."""


class AnswerTooLarge(CallLimitReached):
    """The answer was larger than its size limit."""


class AnswerCompressed(AnswerTooLarge):
    """The answer came compressed, so its size in memory could not be held to the limit: not read."""


class TooManyCalls(CallLimitReached):
    """As many calls as allowed were already in flight for this workspace (or address); not sent."""


@dataclass(frozen=True)
class CallLimits:
    """The limits on one call: ``max_seconds`` for the whole exchange, ``max_bytes`` of answer, and
    ``in_flight`` calls at once for its ``owner`` (the workspace whose address it is; None: counted by
    address). ``clock`` is the monotonic clock the deadline reads (a test gives its own)."""

    max_seconds: float
    max_bytes: int
    in_flight: int
    owner: Optional[str] = None
    clock: Callable[[], float] = field(default=time.monotonic, compare=False)


@dataclass(frozen=True)
class Deadline:
    """When an exchange must be over, on ``clock``."""

    at: float
    clock: Callable[[], float] = field(default=time.monotonic, compare=False)

    def left(self) -> float:
        """Seconds left before the deadline (zero or less: none)."""
        return self.at - self.clock()


_CURRENT: contextvars.ContextVar[Optional[Deadline]] = contextvars.ContextVar(
    "pinned_http_exchange_deadline", default=None)


@contextmanager
def exchange(deadline: Deadline) -> Iterator[None]:
    """Make ``deadline`` the one the socket operations run inside this block read."""
    token = _CURRENT.set(deadline)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def bounded(timeout: Optional[float]) -> Optional[float]:
    """``timeout`` shortened to the current exchange's time left; unchanged outside one. Raises
    ``AnswerTookTooLong`` when no time is left."""
    deadline = _CURRENT.get()
    if deadline is None:
        return timeout
    left = deadline.left()
    if left <= 0:
        raise AnswerTookTooLong("no time is left for this exchange")
    return left if timeout is None else min(timeout, left)


def _within(operation: Callable[[Optional[float]], Any], timeout: Optional[float]) -> Any:
    """Run ``operation`` with ``timeout`` bounded by the deadline; a timeout the deadline shortened is the
    deadline's (``AnswerTookTooLong``), any other is the operation's own."""
    limit = bounded(timeout)
    try:
        return operation(limit)
    except httpcore.TimeoutException as exc:
        if limit is not None and (timeout is None or limit < timeout):
            raise AnswerTookTooLong("the exchange ran out of time") from exc
        raise


class DeadlineStream(httpcore.NetworkStream):
    """A network stream whose every read, write and TLS start reads the current exchange's deadline."""

    def __init__(self, inner: httpcore.NetworkStream) -> None:
        self._inner = inner

    def read(self, max_bytes: int, timeout: Optional[float] = None) -> bytes:
        """One read, with the smaller of ``timeout`` and the time left."""
        return _within(lambda limit: self._inner.read(max_bytes, limit), timeout)

    def write(self, buffer: bytes, timeout: Optional[float] = None) -> None:
        """``buffer`` in pieces of ``WRITE_PIECE_BYTES``, each with the smaller of ``timeout`` and the time left."""
        view = memoryview(buffer)
        for start in range(0, len(view), WRITE_PIECE_BYTES):
            piece = bytes(view[start:start + WRITE_PIECE_BYTES])
            _within(lambda limit, piece=piece: self._inner.write(piece, limit), timeout)

    def close(self) -> None:
        """Close the stream below."""
        self._inner.close()

    def start_tls(self, ssl_context: ssl.SSLContext, server_hostname: Optional[str] = None,
                  timeout: Optional[float] = None) -> httpcore.NetworkStream:
        """The TLS handshake, with the smaller of ``timeout`` and the time left; the stream it returns is
        wrapped too."""
        upgraded = _within(lambda limit: self._inner.start_tls(ssl_context, server_hostname, limit), timeout)
        return DeadlineStream(upgraded)

    def get_extra_info(self, info: str) -> Any:
        """The stream below's answer (``ssl_object``, ``is_readable``, ...)."""
        return self._inner.get_extra_info(info)


class DeadlineBackend(httpcore.NetworkBackend):
    """httpcore's own sync backend, its connections bounded by the current exchange's deadline and its
    streams wrapped in ``DeadlineStream``."""

    def __init__(self, inner: Optional[httpcore.NetworkBackend] = None) -> None:
        self._inner = inner if inner is not None else httpcore.SyncBackend()

    def connect_tcp(self, host: str, port: int, timeout: Optional[float] = None, local_address: Optional[str] = None,
                    socket_options: Optional[Iterable[Any]] = None) -> httpcore.NetworkStream:
        """Connect with the smaller of ``timeout`` and the time left; the stream is wrapped."""
        return DeadlineStream(_within(
            lambda limit: self._inner.connect_tcp(host, port, limit, local_address, socket_options), timeout))

    def connect_unix_socket(self, path: str, timeout: Optional[float] = None,
                            socket_options: Optional[Iterable[Any]] = None) -> httpcore.NetworkStream:
        """Connect with the smaller of ``timeout`` and the time left; the stream is wrapped."""
        return DeadlineStream(_within(lambda limit: self._inner.connect_unix_socket(path, limit, socket_options),
                                      timeout))

    def sleep(self, seconds: float) -> None:
        """httpcore's wait between connection retries (none: a limited pool is built with no retries)."""
        self._inner.sleep(seconds)


__all__ = [
    "AnswerCompressed", "AnswerTookTooLong", "AnswerTooLarge", "CallLimitReached", "CallLimits", "Deadline",
    "DeadlineBackend", "DeadlineStream", "TooManyCalls", "bounded", "exchange",
]
