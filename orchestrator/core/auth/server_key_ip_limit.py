"""The per-IP limit on the routes a server key reaches (PRD-274 Wave 1, §5.2).

While the per-address limit applies (the policy plane enforces, or a value is set on the Limits screen:
``core.auth.request_limits``), slowapi limits every route to that many requests a minute per client
IP. A product's backend sends all its users' requests from one address, so on the routes
a server key reaches, that limit would cut in long before the key's own ceiling
(``services.key_limits``): PRD-274 asks for "a per-key ceiling instead of the per-IP one". Those
routes are exempted from slowapi (``exempt_server_key_routes``) and limit inside their gate, once the
caller is known:

* **A server key that authenticates** meets its per-key limits, not the IP's.
* **Anyone else** (members, the anonymous local lane) meets the same per-IP limit as slowapi's, for
  that route.
* **A key that fails to authenticate** is counted against its IP after its lookup, and past the
  limit it is answered with a 429. A made-up ``ak_srv_`` prefix never skips the IP limit, and a
  valid key is never counted or held back by failures from its address (review on #1470).

When the per-address limit does not apply, slowapi passes every request on and none of this runs.
"""
from __future__ import annotations

from typing import Any, Iterable, List

from fastapi import HTTPException, Request, status

from core.auth.request_limits import limit_applies, requests_per_minute
from core.security.ip_bucket import ip_rate_bucket

WINDOW_SECONDS = 60
LIMITER_LABEL = "server-key route IP limiter"
CALLER_BUCKET = "ip:{route}"
FAILED_KEY_BUCKET = "ip:failed-server-key"
TOO_MANY = "Too many requests from this address; try again shortly"
TOO_MANY_FAILED_KEYS = "Too many requests with an invalid key from this address; try again shortly"


def _store(store: Any) -> Any:
    """The given window (tests), else the shared Redis sliding window."""
    from api.widgets.rate_limit import RateLimitStore

    return store or RateLimitStore()


def _bucket(request: Request, prefix: str) -> str:
    """The caller's address as a bucket: one IPv4 address or one IPv6 /64."""
    from api.credentials import get_client_ip

    return ip_rate_bucket(get_client_ip(request), prefix)


def _route(request: Request) -> str:
    """The matched route's endpoint, as slowapi names it, else the path."""
    endpoint = request.scope.get("endpoint")
    return f"{endpoint.__module__}.{endpoint.__name__}" if endpoint else request.url.path


def _refused(detail: str, retry_after: int) -> HTTPException:
    """A 429 that says when to retry."""
    return HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=detail,
                         headers={"Retry-After": str(max(1, int(retry_after)))})


def limit_this_caller(request: Request, store: Any = None) -> None:
    """A caller that isn't a server key: the per-IP limit slowapi would apply to this route."""
    if not limit_applies():
        return
    allowed, _limit, _remaining, reset = _store(store).check(
        _bucket(request, CALLER_BUCKET.format(route=_route(request))), requests_per_minute(), WINDOW_SECONDS,
        label=LIMITER_LABEL)
    if not allowed:
        raise _refused(TOO_MANY, reset)


def limit_failed_key(request: Request, store: Any = None) -> None:
    """A key that failed to authenticate (it doesn't exist, is revoked or expired) counts against
    its address; past the limit the answer is a 429, not the 401. Only a failed key is counted, after
    its lookup, so a valid key, even one without the route's scope, is never counted or held back
    by someone else's failures from the same address."""
    if not limit_applies():
        return
    allowed, _limit, _remaining, reset = _store(store).check(
        _bucket(request, FAILED_KEY_BUCKET), requests_per_minute(), WINDOW_SECONDS, label=LIMITER_LABEL)
    if not allowed:
        raise _refused(TOO_MANY_FAILED_KEYS, reset)


def exempt_server_key_routes(limiter: Any, routes: Iterable[Any]) -> List[str]:
    """Exempts from slowapi every route whose gate carries the server-key marker; their names."""
    from fastapi.routing import APIRoute, iter_route_contexts

    from core.auth.server_key_gate import KEY_SCOPE_MARKER_ATTR

    exempted = []
    for route in iter_route_contexts(list(routes)):
        if not isinstance(route.original_route, APIRoute):
            continue
        if any(getattr(dep.call, KEY_SCOPE_MARKER_ATTR, None) for dep in route.dependant.dependencies):
            limiter.exempt(route.endpoint)
            exempted.append(f"{route.endpoint.__module__}.{route.endpoint.__name__}")
    return exempted
