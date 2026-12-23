"""An httpx client whose every request goes to the address it was checked at (#873).

``web_fetch`` and the heartbeat webhook pin one request at a time with
``web_access.build_pinned_request``. An SDK such as OpenAI's builds its own
requests, so for those the pin sits in the transport: each request's host is
resolved and checked by ``web_access.resolve_outbound`` (private, loopback,
link-local and metadata ranges, and ``WEB_ACCESS_DENY``), then sent to exactly
that address with the hostname kept as ``Host`` and SNI, so TLS is still verified
against the name. A DNS answer that changes after the check changes nothing, and
redirects are off, so a 3xx can't hand the request on to an unchecked address.

The client is for an endpoint a workspace saved with its key (Azure's, your own model
server's: ``byok_endpoint.endpoint_http_client``), which the guard at save takes only as
https. A request that is not https is refused here too (PRD-285 §5.12), so an address
saved before the install guarded endpoints, as ``http://``, is never called in clear.

A refusal is ``AddressRefused``, raised before any connection is opened.
``refused_by_the_pin`` finds it behind the SDK's own error, so the person can be told
why the call was not made rather than that the server could not be reached.

A caller may also give the transport ``CallLimits`` (``core.security.call_limits``; PRD-285 §5.12: a
workspace's own model server, never Azure). Then the exchange has a total time limit that every socket
operation reads, from connecting to the answer's last byte (its connection pool uses
``DeadlineBackend``); the answer has a size limit, counted as it is read, and an answer that comes
compressed is not read at all, so what is held in memory is what was counted; and its workspace (or,
when no workspace is named, its address) has at most so many calls in flight, a slot taken without
waiting when a request starts and given back when its answer is closed or the call fails. Each limit
raises its own ``CallLimitReached``; ``limit_reached`` finds it behind any error. The SDK retries what
fails while it sends a request, so a client held to limits is built with no retries (the caller's job:
``OpenAICompatibleProvider``, ``models_list``). A transport without limits (Azure's) is httpx's own,
exactly as before.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Deque, Dict, Iterator, Optional, Type, TypeVar

import httpcore
import httpx

from core.security.call_limits import (
    AnswerCompressed,
    AnswerTookTooLong,
    AnswerTooLarge,
    CallLimitReached,
    CallLimits,
    Deadline,
    DeadlineBackend,
    TooManyCalls,
    exchange,
)
from core.security.web_access import resolve_outbound

HTTPS = "https"
HTTPS_PORT = 443
NOT_HTTPS = "only an https:// address is called"
# How far back through ``__cause__`` / ``__context__`` the SDK's error is searched for the refusal.
_MAX_CHAIN = 8
# A limited answer is asked for, and only read, uncompressed: the bytes counted are the bytes held.
IDENTITY = "identity"
# The connection pool of a limited transport: httpx's own defaults (``httpx._config.DEFAULT_LIMITS``).
POOL_MAX_CONNECTIONS = 100
POOL_MAX_KEEPALIVE = 20
POOL_KEEPALIVE_SECONDS = 5.0

_E = TypeVar("_E", bound=BaseException)


class AddressRefused(httpx.ConnectError):
    """The pin refused the request's address before connecting: not https, or a host the guard refuses."""


def _one_fewer(counts: Dict[str, int], key: str) -> Dict[str, int]:
    """``counts`` with one slot fewer for ``key`` (a new dict; a key with none left is dropped)."""
    left = counts.get(key, 0) - 1
    rest = {name: count for name, count in counts.items() if name != key}
    return {**rest, key: left} if left > 0 else rest


class _InFlight:
    """The calls in flight for each key (a workspace, or an address), taken and given back under one lock.

    A slot whose answer was collected without being closed comes back through ``give_back_later``, which
    never takes the lock: a finalizer can run on a thread that already holds it. Those slots are settled,
    under the lock, the next time the counts are read or changed.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: Dict[str, int] = {}
        self._dropped: Deque[str] = deque()

    def _settle(self) -> None:
        """Give back every slot ``give_back_later`` left. Called with the lock held."""
        while self._dropped:
            try:
                key = self._dropped.popleft()
            except IndexError:  # another finalizer cannot empty it, but an empty deque is simply done
                return
            self._counts = _one_fewer(self._counts, key)

    def take(self, key: str, most: int) -> bool:
        """Take a slot for ``key`` when fewer than ``most`` are taken; never waits."""
        with self._lock:
            self._settle()
            taken = self._counts.get(key, 0)
            if taken >= most:
                return False
            self._counts = {**self._counts, key: taken + 1}
            return True

    def give_back(self, key: str) -> None:
        """Give back one slot for ``key``."""
        with self._lock:
            self._settle()
            self._counts = _one_fewer(self._counts, key)

    def give_back_later(self, key: str) -> None:
        """Leave one slot for ``key`` to be given back at the next read or change. Takes no lock (an
        append to a deque is atomic), so it is safe to call from a finalizer."""
        self._dropped.append(key)

    def taken(self, key: str) -> int:
        """How many slots ``key`` holds now."""
        with self._lock:
            self._settle()
            return self._counts.get(key, 0)


IN_FLIGHT = _InFlight()


def address_of(url: httpx.URL) -> str:
    """An address as saved (before pinning): scheme, host and port."""
    return f"{url.scheme}://{url.host}:{url.port or HTTPS_PORT}"


def slot_key(limits: CallLimits, url: httpx.URL) -> str:
    """What the in-flight limit counts by: the workspace that owns the address, else the address."""
    return f"workspace:{limits.owner}" if limits.owner else f"address:{address_of(url)}"


def _compressed(headers: httpx.Headers) -> bool:
    """Did the answer come with a ``Content-Encoding`` other than identity?"""
    encoding = headers.get("content-encoding", "")
    return any(part.strip().lower() not in ("", IDENTITY) for part in encoding.split(","))


class _LimitedStream(httpx.SyncByteStream):
    """An answer's bytes, each read under the exchange's deadline and its size limit; closing it gives
    back its slot."""

    def __init__(self, inner: httpx.SyncByteStream, limits: CallLimits, deadline: Deadline, key: str) -> None:
        self._inner = inner
        self._limits = limits
        self._deadline = deadline
        self._key = key
        self._slots = IN_FLIGHT  # held here so the finalizer never reads a module global
        self._closed = False

    def __iter__(self) -> Iterator[bytes]:
        read = 0
        chunks = iter(self._inner)
        try:
            while True:
                with exchange(self._deadline):   # this exchange's deadline, on the thread that reads it
                    chunk = next(chunks, None)
                if chunk is None:
                    return
                read += len(chunk)
                self._check(read)
                yield chunk
        finally:
            self.close()

    def _check(self, read: int) -> None:
        if read > self._limits.max_bytes:
            raise AnswerTooLarge(f"the answer passed {self._limits.max_bytes} bytes")
        if self._deadline.left() <= 0:
            raise AnswerTookTooLong(f"the exchange took more than {self._limits.max_seconds} seconds")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._inner.close()
        finally:
            self._slots.give_back(self._key)

    def __del__(self) -> None:
        # A net under close(): an answer dropped without being read or closed still gives its slot back,
        # so a workspace's count of calls in flight can never stay high after its calls are gone. A
        # finalizer can run on a thread that holds a lock, so it takes none and closes nothing: it only
        # leaves the slot to be settled (``_InFlight.give_back_later``).
        if not getattr(self, "_closed", True):
            self._closed = True
            self._slots.give_back_later(self._key)


def _deadline_pool() -> httpcore.ConnectionPool:
    """A connection pool as httpx builds one (TLS verified, httpx's limits), whose every socket operation
    reads the current exchange's deadline."""
    return httpcore.ConnectionPool(
        ssl_context=httpx.create_ssl_context(), max_connections=POOL_MAX_CONNECTIONS,
        max_keepalive_connections=POOL_MAX_KEEPALIVE, keepalive_expiry=POOL_KEEPALIVE_SECONDS,
        network_backend=DeadlineBackend())


def _use_pool(transport: httpx.HTTPTransport, pool: httpcore.ConnectionPool) -> None:
    """Give ``transport`` the pool its requests go through. httpx has no public way to hand an
    ``HTTPTransport`` a pool: it keeps the one it builds in the private ``_pool`` attribute (httpx 0.28),
    and ``handle_request`` sends through it. This is the only place that attribute is touched;
    ``tests/test_prd285_w4_exchange_deadline.py`` fails if an httpx upgrade moves it."""
    transport._pool.close()   # the unused pool httpx built: no connection was ever opened on it
    transport._pool = pool


class PinnedTransport(httpx.HTTPTransport):
    """Sends each request to the address ``resolve_outbound`` checked, never re-resolving; with
    ``limits``, under them."""

    def __init__(self, limits: Optional[CallLimits] = None, *, purpose: str = "model") -> None:
        super().__init__()
        self._limits = limits
        self._purpose = purpose
        if limits is not None:
            _use_pool(self, _deadline_pool())

    @property
    def limits(self) -> Optional[CallLimits]:
        """The limits this transport holds its calls to, or None."""
        return self._limits

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.scheme != HTTPS:
            raise AddressRefused(NOT_HTTPS, request=request)
        target = resolve_outbound(str(request.url), purpose=self._purpose, enforce_switch=False)
        if not target.ok:
            raise AddressRefused(target.reason, request=request)
        if self._limits is None:
            return super().handle_request(self._pinned(request, target, request.headers))
        return self._limited(request, target, self._limits)

    @staticmethod
    def _pinned(request: httpx.Request, target, headers: httpx.Headers) -> httpx.Request:
        return httpx.Request(
            request.method,
            request.url.copy_with(host=target.ip),
            headers=headers,  # Host already carries the hostname
            stream=request.stream,
            extensions={**request.extensions, "sni_hostname": target.host},
        )

    def _limited(self, request: httpx.Request, target, limits: CallLimits) -> httpx.Response:
        """Send ``request`` holding a slot for its workspace, the whole exchange under ``limits``."""
        key = slot_key(limits, request.url)
        deadline = Deadline(at=limits.clock() + limits.max_seconds, clock=limits.clock)
        if not IN_FLIGHT.take(key, limits.in_flight):
            raise TooManyCalls(f"{limits.in_flight} calls are in flight")
        headers = request.headers.copy()
        headers["accept-encoding"] = IDENTITY  # a fresh copy: the SDK's request is left as it was
        try:
            with exchange(deadline):
                response = super().handle_request(self._pinned(request, target, headers))
        except BaseException:
            IN_FLIGHT.give_back(key)
            raise
        answer = _LimitedStream(response.stream, limits, deadline, key)
        if _compressed(response.headers):
            answer.close()
            raise AnswerCompressed("the answer came compressed and was not read")
        return httpx.Response(response.status_code, headers=response.headers, stream=answer,
                              extensions=response.extensions)


def pinned_client(
    timeout: float, limits: Optional[CallLimits] = None, *, purpose: str = "model",
) -> httpx.Client:
    """A client for a user-supplied endpoint: pinned, https only, and never following a redirect;
    with ``limits``, each call held to them."""
    return httpx.Client(
        transport=PinnedTransport(limits=limits, purpose=purpose), follow_redirects=False, timeout=timeout,
    )


def _in_chain(exc: Optional[BaseException], kind: Type[_E]) -> Optional[_E]:
    """``exc``, or an error it was raised from (the SDK wraps the transport's), that is a ``kind``."""
    seen = 0
    while exc is not None and seen < _MAX_CHAIN:
        if isinstance(exc, kind):
            return exc
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return None


def refused_by_the_pin(exc: Optional[BaseException]) -> bool:
    """Is ``exc``, or an error it was raised from (the SDK wraps the transport's), ``AddressRefused``?"""
    return _in_chain(exc, AddressRefused) is not None


def limit_reached(exc: Optional[BaseException]) -> Optional[CallLimitReached]:
    """The ``CallLimitReached`` that is ``exc`` or that ``exc`` was raised from, else None."""
    return _in_chain(exc, CallLimitReached)


__all__ = [
    "IN_FLIGHT", "AddressRefused", "AnswerCompressed", "AnswerTookTooLong", "AnswerTooLarge", "CallLimitReached",
    "CallLimits", "PinnedTransport", "TooManyCalls", "address_of", "limit_reached", "pinned_client",
    "refused_by_the_pin", "slot_key",
]
