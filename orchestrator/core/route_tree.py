"""FastAPI's routes as the app serves them, included routers flattened (PRD-262 US-008).

Since FastAPI 0.137 ``include_router`` keeps each included router as ONE node of
``app.routes``, with no ``path`` and no ``endpoint``, instead of copying its routes in.
A routed request's ``scope["route"]`` is the route as its router declared it, without
the prefixes it was included under. ``fastapi.routing.iter_route_contexts`` walks the
tree and gives every served route with its full path, methods, endpoint and inherited
dependencies. Two readers of the old flat list go through this module:

* ``matching_endpoint``: slowapi's middleware looks a request's endpoint up before
  routing (``core.security.rate_limit_middleware``);
* ``route_template``: the API stats (``core.middleware.api_stats``) key each request by its
  path template.

The tree is walked once and kept, so naming a request's endpoint costs no walk of its own.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Callable, Dict, FrozenSet, NamedTuple, Optional, Pattern, Sequence, Tuple

from fastapi.routing import RouteContext, iter_route_contexts
from starlette._utils import get_route_path
from starlette.routing import BaseRoute, Match, Route
from starlette.types import Scope

# One FastAPI app per process; a few more only in tests, which build their own.
_CACHED_APPS = 4


class _RouteList:
    """A route list as a cache key: the same list with the same number of routes. A route added
    later makes a new key. It holds the list, so no other list can take its ``id``."""

    def __init__(self, routes: Sequence[BaseRoute]) -> None:
        self.routes = routes
        self._key = (id(routes), len(routes))

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _RouteList) and self._key == other._key


class _ServedEndpoint(NamedTuple):
    """One served route that has an endpoint, with what a lookup reads of it."""

    endpoint: Callable[..., Any]
    context: RouteContext
    methods: FrozenSet[str]  # none named: any method
    path_regex: Optional[Pattern[str]]  # None when it isn't a plain HTTP route: the route itself is asked

    def fully_matches(self, scope: Scope, path: str) -> bool:
        """What ``matches(scope)`` calls a full match; for a plain route the method is compared
        first, which spares most of them the look at their path."""
        if self.path_regex is None:
            return self.context.matches(scope)[0] == Match.FULL
        if scope["type"] != "http" or (self.methods and scope["method"] not in self.methods):
            return False
        return self.path_regex.match(path) is not None


@lru_cache(maxsize=_CACHED_APPS)
def _served_endpoints(listed: _RouteList) -> Tuple[_ServedEndpoint, ...]:
    """Every served route that has an endpoint, the last one first."""
    served = tuple(
        _ServedEndpoint(context.endpoint, context, frozenset(context.methods or ()),
                        context.path_regex if isinstance(context.original_route, Route) else None)
        for context in iter_route_contexts(listed.routes) if context.endpoint is not None
    )
    return served[::-1]


def matching_endpoint(routes: Sequence[BaseRoute], scope: Scope) -> Optional[Callable[..., Any]]:
    """The endpoint of the last served route that fully matches ``scope``, or None.

    The last match, not the first: slowapi's own lookup over the old flat list took
    the last one too, so the limits it applies stay the same.
    """
    path = get_route_path(scope)
    served = _served_endpoints(_RouteList(routes))
    return next((one.endpoint for one in served if one.fully_matches(scope, path)), None)


@lru_cache(maxsize=_CACHED_APPS)
def _served_contexts(app: Any) -> Dict[int, Tuple[RouteContext, ...]]:
    """Every served route of ``app``, grouped by the declared route it serves."""
    grouped: Dict[int, Tuple[RouteContext, ...]] = {}
    for context in iter_route_contexts(app.routes):
        key = id(context.original_route)
        grouped[key] = (*grouped.get(key, ()), context)
    return grouped


def route_template(scope: Scope) -> Optional[str]:
    """The path template ``scope`` was routed to, include prefixes and all, or None.

    A route included under two prefixes has two templates; the one that matches the
    request's path wins. A route added after the first lookup falls back to the path
    its router declared.
    """
    route = scope.get("route")
    if route is None:
        return None
    app = scope.get("app")
    contexts = _served_contexts(app).get(id(route), ()) if app is not None else ()
    for context in contexts:
        match, _ = context.matches(scope)
        if match != Match.NONE:
            return context.path
    return getattr(route, "path", None)
