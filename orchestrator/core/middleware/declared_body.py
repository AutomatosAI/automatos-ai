"""A request whose ``Content-Length`` is over its path's limit is refused before it is read.

A body sent chunked declares no length: ``core.security.body_limit.CappedBodyMiddleware`` counts
that one as it arrives, against the same limit (``main._body_limit_for``).
"""
from __future__ import annotations

from typing import Callable, Optional

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from core.security.body_limit import BAD_LENGTH, BAD_REQUEST, PAYLOAD_TOO_LARGE, TOO_LARGE


def _refusal(length: str, limit: int) -> Optional[JSONResponse]:
    """413 for a declared length over ``limit``, 400 for one that isn't a number, else None."""
    try:
        size = int(length)
    except ValueError:
        return JSONResponse(status_code=BAD_REQUEST, content={"detail": BAD_LENGTH})
    return JSONResponse(status_code=PAYLOAD_TOO_LARGE, content={"detail": TOO_LARGE}) if size > limit else None


class DeclaredBodyLimitMiddleware:
    """Plain ASGI: holds a declared ``Content-Length`` to ``limit_for(path)``."""

    def __init__(self, app: ASGIApp, limit_for: Callable[[str], int]) -> None:
        self.app = app
        self.limit_for = limit_for

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        length = Headers(scope=scope).get("content-length") if scope["type"] == "http" else None
        refusal = _refusal(length, self.limit_for(scope["path"])) if length else None
        await (refusal or self.app)(scope, receive, send)


__all__ = ["DeclaredBodyLimitMiddleware"]
