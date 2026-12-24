"""Unhandled exceptions become a JSON 500 *inside* the CORS layer (PRD-242 S1).

Starlette runs ``@app.exception_handler(Exception)`` in ``ServerErrorMiddleware``, the
outermost layer, outside ``CORSMiddleware``. A 500 made there carries no
``Access-Control-Allow-Origin``, so the browser refuses to read it and every unhandled
backend error reaches the web app as ``TypeError: Failed to fetch``.

``main.py`` adds this one first (Starlette wraps later-added middleware *outside* earlier
ones), so its 500 passes through CORS on the way out. ``HTTPException`` never reaches here:
``ExceptionMiddleware``, inside it, already turned it into a response. The global handler in
``main.py`` stays as the last resort.
"""
from __future__ import annotations

import logging

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from core.monitoring.automatos_logging import request_id_var
from core.monitoring.path_digests import redact_path
from core.observability.error_response import INTERNAL_ERROR_DETAIL, safe_request_id

logger = logging.getLogger(__name__)


class _Answer:
    """What the app has sent of its response so far."""

    def __init__(self, send: Send) -> None:
        self._send = send
        self.started = False
        self._open_ended = False  # a started body with no Content-Length and no last message yet

    async def send(self, message: Message) -> None:
        if message["type"] == "http.response.start":
            self.started = True
            self._open_ended = "content-length" not in Headers(raw=list(message.get("headers", [])))
        elif message["type"] == "http.response.body" and not message.get("more_body", False):
            self._open_ended = False
        await self._send(message)

    async def close(self) -> None:
        """End a stream that failed part way, so its reader gets what was sent and the end of it.
        A body that promised a length stays open: the server drops the connection, and the reader
        sees that it was cut short."""
        if self._open_ended:
            await self.send({"type": "http.response.body", "body": b"", "more_body": False})


def _internal_error(scope: Scope) -> JSONResponse:
    """The logged JSON 500. Call it while the exception is being handled: it logs the traceback."""
    # PRD-282: the id the request's other lines carry (RequestContextMiddleware), else its header's.
    request_id = request_id_var.get("") or safe_request_id(Headers(scope=scope).get("X-Request-ID"))
    logger.exception(  # the path without a file hash in it (PRD-264 FR-17)
        "Unhandled error in %s %s (request_id=%s)", scope["method"], redact_path(scope["path"]), request_id,
    )
    body = {"detail": INTERNAL_ERROR_DETAIL}
    return JSONResponse(status_code=500, content={**body, "request_id": request_id} if request_id else body)


class UnhandledErrorMiddleware:
    """Plain ASGI: an exception before the response starts is a logged JSON 500; one after it
    ends the stream and goes on to the server, which logs it."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        answer = _Answer(send)
        try:
            await self.app(scope, receive, answer.send)
        except Exception:  # noqa: BLE001 — the catch-all: _internal_error logs it, and the caller gets a 500
            if answer.started:
                await answer.close()
                raise
            await _internal_error(scope)(scope, receive, send)


__all__ = ["UnhandledErrorMiddleware"]
