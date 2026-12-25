"""The storefront openers and the Commerce tile parse a shop's graph once, and again only when a newer one is stored.

They read the worker's shared graph service (the real one, over a store in memory: tests/helpers_stored_graph.py).
"""
from __future__ import annotations

import os

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

import json  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from uuid import uuid4  # noqa: E402

import networkx as nx  # noqa: E402
import pytest  # noqa: E402

import tests.conftest as _conftest  # noqa: E402

_conftest._restore_real_app_modules()

from integrations.shopify import widget_proactive  # noqa: E402
from modules.knowledge import current_graphs, graph_service  # noqa: E402
from tests.helpers_shopify_sync import FakeDb, FakeWorkspace  # noqa: E402
from tests.helpers_stored_graph import GRAPH, open_store  # noqa: E402

CART = {"cartItems": [{"handle": "desk-lamp"}]}


def _graph(partner: str) -> str:
    """The stored graph of a shop whose desk lamp was bought together with ``partner``."""
    graph = nx.Graph()
    graph.add_node("lamp", file_type="shopify_product", label="Desk Lamp", attrs={"handle": "desk-lamp"})
    graph.add_node("partner", file_type="shopify_product", label=partner, attrs={"handle": "partner"})
    graph.add_edge("lamp", "partner", relation="frequently_bought_with", attrs={"co_count": 3, "total_orders": 5})
    return json.dumps(nx.node_link_data(graph))


@pytest.fixture
def shop(monkeypatch):
    """One shop's stored graph, this worker's graph service, and what it parsed."""
    workspace_id = str(uuid4())
    store = open_store(monkeypatch)
    store[(workspace_id, GRAPH)] = _graph("Bulb")
    worker = graph_service.GraphifyService()
    monkeypatch.setattr(graph_service, "get_graph_service", lambda: worker)
    parsed, parse = [], current_graphs._parsed

    def _counted(ws, content):
        parsed.append(ws)
        return parse(ws, content)

    monkeypatch.setattr(current_graphs, "_parsed", _counted)
    return SimpleNamespace(id=workspace_id, store=store, parsed=parsed)


async def _recommended(workspace_id: str) -> list:
    return [item["label"] for item in await widget_proactive._resolve_cart_recommendations(workspace_id, CART)]


@pytest.mark.asyncio
async def test_both_openers_and_the_commerce_tile_use_the_graph_that_was_parsed_once(shop):
    from api.analytics_real import get_commerce_integrity

    assert await _recommended(shop.id) == ["Bulb"]
    related = await widget_proactive._resolve_graph_related_products(shop.id, {"productHandle": "desk-lamp"})
    synced = FakeWorkspace(shop.id, settings={"orders_sync": {"status": "complete", "fbt_edges_added": 1}})
    tile = await get_commerce_integrity(ctx=SimpleNamespace(workspace_id=shop.id), db=FakeDb(synced))

    assert [item["label"] for item in related] == ["Bulb"]
    assert (tile["present_fbt_edges"], tile["ok"]) == (1, True)
    assert shop.parsed == [shop.id]


@pytest.mark.asyncio
async def test_a_graph_another_worker_stored_is_used_at_the_next_opener(shop):
    assert await _recommended(shop.id) == ["Bulb"]
    shop.store[(shop.id, GRAPH)] = _graph("Shade")

    assert await _recommended(shop.id) == ["Shade"]
    assert await _recommended(shop.id) == ["Shade"]
    assert len(shop.parsed) == 2


@pytest.mark.asyncio
async def test_a_deleted_graph_is_no_longer_used(shop):
    assert await _recommended(shop.id) == ["Bulb"]
    del shop.store[(shop.id, GRAPH)]

    assert await _recommended(shop.id) == []
