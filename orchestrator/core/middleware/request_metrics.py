"""The Prometheus request count, duration and requests in progress, as plain ASGI.

The time and the count are taken as the response starts, so a stream counts until its first
byte and is no longer "in progress" while it runs. A request that raised before it answered counts
as a 500, with no duration.
"""
from __future__ import annotations

import time

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from core.monitoring.automatos_metrics import (
    REQUEST_COUNT, REQUEST_DURATION, REQUESTS_IN_PROGRESS, _normalize_path,
)


class RequestMetricsMiddleware:
    """Plain ASGI: one count and one duration per HTTP request, by method and normalised path."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        method, path = scope["method"], _normalize_path(scope["path"])
        in_progress = REQUESTS_IN_PROGRESS.labels(method=method)
        in_progress.inc()
        arrived = time.perf_counter()
        answered = False

        async def send_and_measure(message: Message) -> None:
            nonlocal answered
            if message["type"] == "http.response.start":
                answered = True
                REQUEST_COUNT.labels(method=method, endpoint=path, status_code=message["status"]).inc()
                REQUEST_DURATION.labels(method=method, endpoint=path).observe(time.perf_counter() - arrived)
                in_progress.dec()
            await send(message)

        try:
            await self.app(scope, receive, send_and_measure)
        except Exception:
            if not answered:
                REQUEST_COUNT.labels(method=method, endpoint=path, status_code=500).inc()
            raise
        finally:
            if not answered:
                in_progress.dec()


__all__ = ["RequestMetricsMiddleware"]
