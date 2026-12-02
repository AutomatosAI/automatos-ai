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
"""

from __future__ import annotations

from typing import Optional

import httpx

from core.security.web_access import resolve_outbound

HTTPS = "https"
NOT_HTTPS = "only an https:// address is called"
# How far back through ``__cause__`` / ``__context__`` the SDK's error is searched for the refusal.
_MAX_CHAIN = 8


class AddressRefused(httpx.ConnectError):
    """The pin refused the request's address before connecting: not https, or a host the guard refuses."""


class PinnedTransport(httpx.HTTPTransport):
    """Sends each request to the address ``resolve_outbound`` checked, never re-resolving."""

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.scheme != HTTPS:
            raise AddressRefused(NOT_HTTPS, request=request)
        target = resolve_outbound(str(request.url), enforce_switch=False)
        if not target.ok:
            raise AddressRefused(target.reason, request=request)
        pinned = httpx.Request(
            request.method,
            request.url.copy_with(host=target.ip),
            headers=request.headers,  # Host already carries the hostname
            stream=request.stream,
            extensions={**request.extensions, "sni_hostname": target.host},
        )
        return super().handle_request(pinned)


def pinned_client(timeout: float) -> httpx.Client:
    """A client for a user-supplied endpoint: pinned, https only, and never following a redirect."""
    return httpx.Client(transport=PinnedTransport(), follow_redirects=False, timeout=timeout)


def refused_by_the_pin(exc: Optional[BaseException]) -> bool:
    """Is ``exc``, or an error it was raised from (the SDK wraps the transport's), ``AddressRefused``?"""
    seen = 0
    while exc is not None and seen < _MAX_CHAIN:
        if isinstance(exc, AddressRefused):
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


__all__ = ["AddressRefused", "PinnedTransport", "pinned_client", "refused_by_the_pin"]
