"""GET /api/widget-marketplace/widgets/{widget_id} and its /reviews answer 422 for an id that is no UUID.

Both routes took the id as text and handed it to a query on a UUID column, so an id like ``checkout`` ended in the
app's catch-all handler as a 500. The id is parsed as a UUID now (as ``platform_get_marketplace_widget`` parses it),
so a value that is no UUID is the caller's error, answered 422 before anything is read; a UUID still reaches the
read. The router runs alone, with the request context and the session stood in, as test_prd251bw3_brand_style runs
the documents router.

The routes that install, review, change, submit, approve and suspend a widget, and the two that change or delete a
review, took their id as text the same way. Each of the eleven is typed as a UUID now.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS
from typing import get_type_hints
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db

WIDGETS = "/api/widget-marketplace/widgets"


@pytest.fixture
def market():
    """The widget Marketplace router over a stand-in session that finds no widget and no review."""
    import api.widget_marketplace as routes

    db = MagicMock()
    found = db.query.return_value.filter.return_value
    found.first.return_value = None
    found.count.return_value = 0
    found.order_by.return_value.offset.return_value.limit.return_value.all.return_value = []
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: NS(
        workspace_id=uuid.uuid4(), user=NS(id="user_1", clerk_user_id="user_1", system_role="user"))
    app.dependency_overrides[get_db] = lambda: db
    return NS(client=TestClient(app), db=db)


@pytest.mark.parametrize("path", [f"{WIDGETS}/checkout", f"{WIDGETS}/checkout/reviews"])
def test_an_id_that_is_no_uuid_is_answered_422_before_anything_is_read(market, path):
    answer = market.client.get(path)
    assert answer.status_code == 422, answer.text  # before: the query ran on the text and the app answered 500
    assert answer.json()["detail"][0]["loc"] == ["path", "widget_id"]
    market.db.query.assert_not_called()


def test_a_uuid_still_reaches_the_reads(market):
    widget_id = uuid.uuid4()
    detail = market.client.get(f"{WIDGETS}/{widget_id}")
    assert (detail.status_code, detail.json()) == (404, {"detail": "Widget not found"})
    reviews = market.client.get(f"{WIDGETS}/{widget_id}/reviews")
    assert (reviews.status_code, reviews.json()) == (200, {"reviews": [], "total": 0})


def test_every_route_that_takes_a_widget_or_a_review_id_parses_it_as_a_uuid():
    import api.widget_marketplace as routes

    taken = [get_type_hints(route.endpoint)[name] for route in routes.router.routes
             for name in ("widget_id", "review_id") if "{" + name + "}" in route.path]
    assert len(taken) == 11 and set(taken) == {uuid.UUID}  # before: nine of the eleven were text
