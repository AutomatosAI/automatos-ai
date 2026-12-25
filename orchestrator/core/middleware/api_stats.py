"""How often each endpoint was called in this process, how long it took and how it answered.

``api_call_stats`` is in memory, one per worker process: ``GET /api/health/endpoints`` and the
system metrics report read it. The time is from the request's arrival to the start of its
response, so a stream counts until its first byte.
"""
from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from datetime import datetime
from typing import Any, DefaultDict, Dict, Optional

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from core.route_tree import route_template

logger = logging.getLogger(__name__)

KNOWN_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
UNTRACKED_PREFIXES = ("/ws/", "/static/", "/docs", "/openapi.json")
MAX_ENDPOINTS = 500  # past this many, a new endpoint is not tracked: the dict stays bounded
RECENT_CALLS = 100

EndpointStats = Dict[str, Any]


def new_stats() -> DefaultDict[str, EndpointStats]:
    """An empty table of endpoints; an endpoint's numbers start at its first call."""
    return defaultdict(lambda: {
        "call_count": 0,
        "total_time": 0,
        "avg_time": 0,
        "min_time": float("inf"),
        "max_time": 0,
        "recent_times": deque(maxlen=RECENT_CALLS),
        "error_count": 0,
        "last_called": None,
        "status_codes": defaultdict(int),
    })


api_call_stats = new_stats()


def endpoint_name(scope: Scope) -> str:
    """``GET /api/agents/{agent_id}``: the route's template, include prefixes and all, never the raw
    path. A path no route matched is ``unmatched`` and a method nobody defines ``OTHER``, so a
    scanner cannot fill the table."""
    method = scope["method"] if scope["method"] in KNOWN_METHODS else "OTHER"
    return f"{method} {route_template(scope) or 'unmatched'}"


def record_call(table: DefaultDict[str, EndpointStats], endpoint: str, milliseconds: float, status: int) -> None:
    """Add one answered call to ``table``."""
    if endpoint not in table and len(table) > MAX_ENDPOINTS:
        return
    stats = table[endpoint]
    stats["call_count"] += 1
    stats["total_time"] += milliseconds
    stats["avg_time"] = stats["total_time"] / stats["call_count"]
    stats["min_time"] = min(stats["min_time"], milliseconds)
    stats["max_time"] = max(stats["max_time"], milliseconds)
    stats["recent_times"].append(milliseconds)
    stats["last_called"] = datetime.now().isoformat()
    stats["status_codes"][status] += 1
    if status >= 400:
        stats["error_count"] += 1


class ApiStatsMiddleware:
    """Plain ASGI: records each HTTP request in ``api_call_stats`` as its response starts."""

    def __init__(self, app: ASGIApp, table: Optional[DefaultDict[str, EndpointStats]] = None) -> None:
        self.app = app
        self.table = api_call_stats if table is None else table

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] == "OPTIONS" or scope["path"].startswith(UNTRACKED_PREFIXES):
            await self.app(scope, receive, send)
            return
        arrived = time.perf_counter()
        answered = False

        async def send_and_record(message: Message) -> None:
            nonlocal answered
            if message["type"] == "http.response.start":
                answered = True
                self._record(scope, arrived, message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_and_record)
        except Exception as error:
            if not answered:
                logger.error("Error in request %s (its path, redacted, is the line's own field): %s",
                             scope["method"], error)
                self._record(scope, arrived, 500)
            raise

    def _record(self, scope: Scope, arrived: float, status: int) -> None:
        """Count the call. A failure here is logged and never breaks the response."""
        try:
            record_call(self.table, endpoint_name(scope), (time.perf_counter() - arrived) * 1000, status)
        except Exception:  # noqa: BLE001 — logged; the caller still gets their answer
            logger.exception("API call stats: a call was not counted")


__all__ = ["ApiStatsMiddleware", "KNOWN_METHODS", "api_call_stats", "endpoint_name", "new_stats", "record_call"]
