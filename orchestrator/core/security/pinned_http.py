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

A caller may also give the transport ``CallLimits`` (PRD-285 §5.12: a workspace's own model
server, never Azure): each answer has a total time limit and a size limit, counted where its
bytes are read, so they hold for a streamed answer and a whole one alike; and one address has
at most so many calls in flight, a slot taken without waiting when a request starts and given
back when its answer is closed. Each limit raises its own ``CallLimitReached``, which no httpx
or SDK handler catches, so the SDK never retries it; ``limit_reached`` finds it behind any error.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, Optional, Type, TypeVar

import httpx

from core.security.web_access import resolve_outbound

HTTPS = "https"
HTTPS_PORT = 443
NOT_HTTPS = "only an https:// address is called"
# How far back through ``__cause__`` / ``__context__`` the SDK's error is searched for the refusal.
_MAX_CHAIN = 8
# A limited answer is asked for uncompressed, so the bytes counted are the bytes the answer holds.
IDENTITY = "identity"

_E = TypeVar("_E", bound=BaseException)


class AddressRefused(httpx.ConnectError):
    """The pin refused the request's address before connecting: not https, or a host the guard refuses."""


class CallLimitReached(Exception):
    """A limit on calls to an address was reached (``CallLimits``). Deliberately not an httpx or SDK
    error: nothing retries it."""


class AnswerTookTooLong(CallLimitReached):
    """The answer was still being read when its total time limit ran out."""


class AnswerTooLarge(CallLimitReached):
    """The answer was larger than its size limit."""


class TooManyCalls(CallLimitReached):
    """As many calls to this address as allowed were already in flight; this one was not sent."""


@dataclass(frozen=True)
class CallLimits:
    """The limits on one call: ``max_seconds`` from the request's start to the answer's last byte,
    ``max_bytes`` of answer, and ``per_address`` calls in flight to one address. ``clock`` is the
    monotonic clock the time limit reads (a test gives its own)."""

    max_seconds: float
    max_bytes: int
    per_address: int
    clock: Callable[[], float] = field(default=time.monotonic, compare=False)


class _InFlight:
    """The calls in flight to each address, taken and given back under one lock."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: Dict[str, int] = {}

    def take(self, address: str, most: int) -> bool:
        """Take a slot for ``address`` when fewer than ``most`` are taken; never waits."""
        with self._lock:
            taken = self._counts.get(address, 0)
            if taken >= most:
                return False
            self._counts = {**self._counts, address: taken + 1}
            return True

    def give_back(self, address: str) -> None:
        """Give back one slot for ``address``."""
        with self._lock:
            left = self._counts.get(address, 0) - 1
            rest = {key: count for key, count in self._counts.items() if key != address}
            self._counts = {**rest, address: left} if left > 0 else rest

    def taken(self, address: str) -> int:
        """How many slots ``address`` holds now."""
        with self._lock:
            return self._counts.get(address, 0)


IN_FLIGHT = _InFlight()


def address_of(url: httpx.URL) -> str:
    """The address the in-flight limit counts by: scheme, host and port, as saved (before pinning)."""
    return f"{url.scheme}://{url.host}:{url.port or HTTPS_PORT}"


class _LimitedStream(httpx.SyncByteStream):
    """An answer's bytes, read under its time and size limits; closing it gives back its slot."""

    def __init__(self, inner: httpx.SyncByteStream, limits: CallLimits, started: float, address: str) -> None:
        self._inner = inner
        self._limits = limits
        self._started = started
        self._address = address
        self._closed = False

    def __iter__(self) -> Iterator[bytes]:
        read = 0
        try:
            for chunk in self._inner:
                read += len(chunk)
                self._check(read)
                yield chunk
        finally:
            self.close()

    def _check(self, read: int) -> None:
        if read > self._limits.max_bytes:
            raise AnswerTooLarge(f"the answer passed {self._limits.max_bytes} bytes")
        if self._limits.clock() - self._started > self._limits.max_seconds:
            raise AnswerTookTooLong(f"the answer took more than {self._limits.max_seconds} seconds")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._inner.close()
        finally:
            IN_FLIGHT.give_back(self._address)


class PinnedTransport(httpx.HTTPTransport):
    """Sends each request to the address ``resolve_outbound`` checked, never re-resolving; with
    ``limits``, under them."""

    def __init__(self, limits: Optional[CallLimits] = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._limits = limits

    @property
    def limits(self) -> Optional[CallLimits]:
        """The limits this transport holds its calls to, or None."""
        return self._limits

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.scheme != HTTPS:
            raise AddressRefused(NOT_HTTPS, request=request)
        target = resolve_outbound(str(request.url), enforce_switch=False)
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
        """Send ``request`` holding a slot for its address, its answer read under ``limits``."""
        address = address_of(request.url)
        started = limits.clock()
        if not IN_FLIGHT.take(address, limits.per_address):
            raise TooManyCalls(f"{limits.per_address} calls to this address are in flight")
        headers = request.headers.copy()
        headers["accept-encoding"] = IDENTITY  # a fresh copy: the SDK's request is left as it was
        try:
            response = super().handle_request(self._pinned(request, target, headers))
        except BaseException:
            IN_FLIGHT.give_back(address)
            raise
        return httpx.Response(
            response.status_code,
            headers=response.headers,
            stream=_LimitedStream(response.stream, limits, started, address),
            extensions=response.extensions,
        )


def pinned_client(timeout: float, limits: Optional[CallLimits] = None) -> httpx.Client:
    """A client for a user-supplied endpoint: pinned, https only, and never following a redirect;
    with ``limits``, each call held to them."""
    return httpx.Client(transport=PinnedTransport(limits=limits), follow_redirects=False, timeout=timeout)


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
    "IN_FLIGHT", "AddressRefused", "AnswerTookTooLong", "AnswerTooLarge", "CallLimitReached", "CallLimits",
    "PinnedTransport", "TooManyCalls", "address_of", "limit_reached", "pinned_client", "refused_by_the_pin",
]
