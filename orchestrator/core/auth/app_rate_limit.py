"""slowapi's limit on every route: requests a minute from one address, read per request (PRD-293 US-202).

The number and whether it applies come from ``core.auth.request_limits``: it applies while the
policy plane enforces, and on any install once a value is set on the Limits screen.

slowapi 0.1.10 takes a callable in ``default_limits``: ``Limiter._check_request_limit`` chains the
default ``LimitGroup``s on every request, and a group whose provider is callable calls it each time
it is iterated, so ``limit_value`` is computed per request. A provider that takes no argument named
``key`` is called with none. Whether a limit applies at all is decided before slowapi runs
(``AppRateLimitMiddleware``): slowapi has no limit that means "none", and its request filters skip
setting the state its header step then reads.

Both run on the event loop, so both answer from memory: ``request_limits`` keeps the limit's row, which
``core.auth.request_limit_sync`` reads off the loop. No request reads the database for its limit.
"""
from __future__ import annotations

from typing import Any

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from starlette.middleware.base import RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from core.auth.request_limits import limit_applies, plane_enforces, requests_per_minute
from core.security.rate_limit_middleware import RouteTreeSlowAPIMiddleware

LIMIT_FORMAT = "{count}/minute"


def limit_value() -> str:
    """slowapi's limit for a request, computed when slowapi gathers the request's limits."""
    return LIMIT_FORMAT.format(count=requests_per_minute())


class AppRateLimitMiddleware(RouteTreeSlowAPIMiddleware):
    """slowapi's middleware (with the route-tree lookup), run only while the limit applies."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if not limit_applies():
            return await call_next(request)
        return await super().dispatch(request, call_next)


def install_app_rate_limit(app: Any) -> Limiter:
    """The app's limiter, its 429 answer and its middleware; returns the limiter.

    The middleware is always added, so a value set on the screen applies without a restart; with
    the plane off or watching and nothing set it passes every request on. A limiter that cannot count (its
    storage failed) refuses the request while the plane enforces and lets it through otherwise
    (PRD-174 F040).
    """
    from core.security.client_ip import client_ip

    limiter = Limiter(key_func=client_ip, default_limits=[limit_value], swallow_errors=not plane_enforces())
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(AppRateLimitMiddleware)
    return limiter
