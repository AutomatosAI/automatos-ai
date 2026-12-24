"""The headers every response leaves with: the security ones, and what a cache needs to know."""
from __future__ import annotations

from typing import List, Optional, Tuple

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from config import config

DEFAULT_CONTENT_SECURITY_POLICY = "default-src 'none'; frame-ancestors 'none'"
FRAME_ANCESTORS_NONE = "frame-ancestors 'none'"
DEFAULT_SRC_NONE = "default-src 'none'"
STRICT_TRANSPORT = "max-age=63072000; includeSubDomains; preload"
FIXED_HEADERS = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "strict-origin-when-cross-origin"),
    ("Permissions-Policy", "camera=(), geolocation=()"),
)


def content_security_policy(route_policy: Optional[str]) -> str:
    """The app's CSP for a response: a route's own policy is kept, never overwritten.

    Routes that serve stored files (theme files, generated images, widget attachments) set
    ``sandbox`` so a file opened as a page runs nothing; the app only adds what the route's
    policy leaves out: ``default-src 'none'`` in front when it names no ``default-src`` (so a
    bare ``sandbox`` still loads nothing), and ``frame-ancestors 'none'`` at the end when it
    does not already say who may frame it.
    """
    policy = (route_policy or "").strip().rstrip("; ")
    if not policy:
        return DEFAULT_CONTENT_SECURITY_POLICY
    if "default-src" not in policy:
        policy = f"{DEFAULT_SRC_NONE}; {policy}"
    if "frame-ancestors" not in policy:
        policy = f"{policy}; {FRAME_ANCESTORS_NONE}"
    return policy


def with_response_headers(raw: List[Tuple[bytes, bytes]]) -> List[Tuple[bytes, bytes]]:
    """``raw`` (a response's headers) with the app's own added; a new list."""
    headers = MutableHeaders(raw=list(raw))
    for name, value in FIXED_HEADERS:
        headers[name] = value
    headers["Content-Security-Policy"] = content_security_policy(headers.get("Content-Security-Policy"))
    if config.ENVIRONMENT == "production":
        headers["Strict-Transport-Security"] = STRICT_TRANSPORT
    # The widget CORS layer replaces Vary with its own. A cache that keeps a compressed answer must
    # still know it is only for callers that read one.
    if "content-encoding" in headers and "accept-encoding" not in ", ".join(headers.getlist("vary")).lower():
        headers.append("Vary", "Accept-Encoding")
    return headers.raw


class ResponseHeadersMiddleware:
    """Plain ASGI: puts ``with_response_headers`` on every HTTP response as it starts."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                message = {**message, "headers": with_response_headers(message.get("headers", []))}
            await send(message)

        await self.app(scope, receive, send_with_headers)


__all__ = ["ResponseHeadersMiddleware", "content_security_policy", "with_response_headers"]
