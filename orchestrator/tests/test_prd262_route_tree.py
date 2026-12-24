"""PRD-262 US-008: the readers of FastAPI's route list see included routers.

Since FastAPI 0.137 an included router is one node of ``app.routes`` (no path, no
endpoint), and a routed request's ``scope["route"]`` is the route as its router
declared it, without the prefixes it was included under.

- ``core.route_tree.route_template`` gives the API stats (``core.middleware.api_stats``) the full template,
  include prefixes and all, as ``scope["route"].path`` did before;
- ``core.route_tree.matching_endpoint`` finds the endpoint of a route of an included
  router, which slowapi's own lookup no longer does;
- so ``RouteTreeSlowAPIMiddleware`` applies the default limits to those routes, where
  slowapi's stock middleware exempts them. That last check pins slowapi's current
  behaviour: when it fails, slowapi sees the tree itself and the subclass can go.
"""
from __future__ import annotations

import pytest
from fastapi import APIRouter, FastAPI, Request
from fastapi.testclient import TestClient
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from core import route_tree
from core.route_tree import matching_endpoint, route_template
from core.security.rate_limit_middleware import RouteTreeSlowAPIMiddleware


def _items_router() -> APIRouter:
    parent = APIRouter(prefix="/api/things")
    child = APIRouter()

    @child.get("/items/{item_id}")
    def read_item(item_id: int):
        return {"item": item_id}

    parent.include_router(child)
    return parent


def _app_recording_templates(seen: list) -> FastAPI:
    app = FastAPI()
    app.include_router(_items_router())
    twice = APIRouter()

    @twice.get("/ping")
    def ping():
        return {"pong": True}

    app.include_router(twice, prefix="/v1")
    app.include_router(twice, prefix="/v2")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.middleware("http")
    async def record(request: Request, call_next):
        response = await call_next(request)
        seen.append(route_template(request.scope))
        return response

    return app


def test_the_template_keeps_every_include_prefix():
    seen: list = []
    client = TestClient(_app_recording_templates(seen))
    for path in ("/api/things/items/7", "/v1/ping", "/v2/ping", "/health", "/nowhere"):
        client.get(path)
    assert seen == ["/api/things/items/{item_id}", "/v1/ping", "/v2/ping", "/health", None]


def test_the_endpoint_of_an_included_route_is_found():
    app = FastAPI()
    app.include_router(_items_router())
    scope = {"type": "http", "method": "GET", "path": "/api/things/items/7", "root_path": ""}
    endpoint = matching_endpoint(app.routes, scope)
    assert endpoint is not None and endpoint.__name__ == "read_item"
    assert matching_endpoint(app.routes, {**scope, "path": "/api/things/elsewhere"}) is None


def _scope(path: str, method: str = "GET", kind: str = "http") -> dict:
    return {"type": kind, "method": method, "path": path, "root_path": ""}


def _named(endpoint) -> str:
    return endpoint.__name__ if endpoint else ""


def _app_with_an_overlap() -> FastAPI:
    app = FastAPI()
    app.include_router(_items_router())

    @app.get("/api/things/items/latest")
    def latest():
        return {}

    @app.post("/api/things/items/{item_id}")
    def change_item(item_id: int):
        return {}

    @app.get("/api/things/{rest:path}")
    def anything(rest: str):
        return {}

    @app.websocket("/api/live")
    async def live(websocket):
        return None

    return app


@pytest.mark.parametrize("path, method, endpoint", [
    ("/api/things/items/7", "GET", "anything"),  # two match it: the one added last
    ("/api/things/items/7", "POST", "change_item"),
    ("/api/things/items/latest", "GET", "anything"),
    ("/api/things/items/7", "DELETE", ""),  # its path, not its method
    ("/elsewhere", "GET", ""),
    ("/api/live", "GET", ""),  # a websocket route answers no HTTP request
])
def test_the_last_route_that_fully_matches_names_the_endpoint(path, method, endpoint):
    assert _named(matching_endpoint(_app_with_an_overlap().routes, _scope(path, method))) == endpoint


def test_the_routes_are_walked_once_and_a_route_added_later_is_still_found(monkeypatch):
    walks = []
    walk = route_tree.iter_route_contexts
    monkeypatch.setattr(route_tree, "iter_route_contexts", lambda routes: walks.append(1) or walk(routes))
    app = _app_with_an_overlap()
    for _ in range(3):
        assert _named(matching_endpoint(app.routes, _scope("/api/things/items/7", "POST"))) == "change_item"
    assert len(walks) == 1

    @app.get("/later")
    def later():
        return {}

    assert _named(matching_endpoint(app.routes, _scope("/later"))) == "later"
    assert len(walks) == 2


def _limited_app(middleware) -> TestClient:
    app = FastAPI()
    app.include_router(_items_router())
    app.state.limiter = Limiter(key_func=lambda request: "one-caller", default_limits=["1/minute"])
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(middleware)
    return TestClient(app)


def test_the_default_limit_applies_to_a_route_of_an_included_router():
    client = _limited_app(RouteTreeSlowAPIMiddleware)
    assert client.get("/api/things/items/7").status_code == 200
    assert client.get("/api/things/items/7").status_code == 429


def test_slowapis_own_middleware_still_exempts_it():
    client = _limited_app(SlowAPIMiddleware)
    assert [client.get("/api/things/items/7").status_code for _ in range(3)] == [200, 200, 200]
