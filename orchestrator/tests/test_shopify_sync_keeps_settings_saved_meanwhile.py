"""A Shopify sync runs beside the rest of the workspace: it keeps what others save, and lets the server answer.

* A sync takes seconds to minutes and keeps its state on the workspace's settings. A setting saved while it runs
  (here the brand kit) is still there when it ends, whether it ends well or not.
* Shopify's export is waited for in a thread, not on the event loop.
* The catalogue sync checks its graph against the orders sync's state as it is when it ends, not as it began.
* An orders sync that finds no two products bought together often enough is complete, with nothing to add, and
  still says how many orders it read.
* An orders sync adds its pairs to the graph as it is stored then, so a catalogue published meanwhile stays.

Pure: the shared sync harness stands in for Composio, the download and the graph store.
"""
from __future__ import annotations

import os

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

import threading  # noqa: E402
from typing import Any, Callable, Dict, Optional  # noqa: E402
from unittest.mock import AsyncMock  # noqa: E402
from uuid import uuid4  # noqa: E402

import pytest  # noqa: E402
from fastapi import HTTPException  # noqa: E402

import tests.conftest as _conftest  # noqa: E402

_conftest._restore_real_app_modules()

import integrations  # noqa: E402,F401 — registers the shopify graph-source mappers

from tests.helpers_shopify_sync import (  # noqa: E402
    CATALOG_JSONL_PATH,
    ORDERS_JSONL_PATH,
    FakeDb,
    FakeQuery,
    FakeWorkspace,
    fbt_edges_of,
    make_graph_service,
    mock_sync_boundaries,
)

BRAND_KIT = {"name": "Harbourline"}
SYNCS = [("products", "product_sync"), ("orders", "orders_sync")]


class _StoredRowDb(FakeDb):
    """A session beside others: ``stored`` is the row's settings in the database. The session's own copy is
    written there by a commit, and read from there by a query (a commit ends what it held) or a locked refresh."""

    def __init__(self, workspace: FakeWorkspace) -> None:
        super().__init__(workspace)
        self.stored: Dict[str, Any] = dict(workspace.settings)

    def saved_by_someone_else(self, **changes: Any) -> None:
        self.stored = {**self.stored, **changes}

    def query(self, *args: Any, **kwargs: Any) -> FakeQuery:
        self._workspace.settings = dict(self.stored)
        return super().query(*args, **kwargs)

    def refresh(self, obj: Any, with_for_update: Any = None) -> None:
        assert with_for_update is True, "the row is read again under its lock"
        obj.settings = dict(self.stored)

    def commit(self) -> None:
        self.stored = dict(self._workspace.settings)


async def _harness(monkeypatch, sync: str, settings: Optional[Dict[str, Any]] = None):
    """A workspace whose graph holds the fixture catalogue, ready for ``sync``."""
    import core.composio.deny_list as deny_list
    from modules.knowledge.graph_extraction import map_shopify_catalog

    export = CATALOG_JSONL_PATH if sync == "products" else ORDERS_JSONL_PATH
    graph_service = make_graph_service()
    mock_sync_boundaries(monkeypatch, graph_service=graph_service, jsonl_texts=[export.read_text()])
    monkeypatch.setattr(deny_list, "composio_action_denial_async", AsyncMock(return_value=None))
    workspace = FakeWorkspace(str(uuid4()), settings)
    catalog = map_shopify_catalog(CATALOG_JSONL_PATH.read_text().splitlines(), bulk_op_id="seed")
    await graph_service.import_graph(workspace.id, catalog, merge=False)
    return graph_service, workspace, _StoredRowDb(workspace)


def _while_shopify_exports(monkeypatch, happens: Callable[[], None]) -> None:
    import core.composio.client as composio_client_mod

    tools = composio_client_mod.get_composio_client().composio.tools
    export = tools.execute

    def _execute(*args: Any, **kwargs: Any) -> Any:
        happens()
        return export(*args, **kwargs)

    monkeypatch.setattr(tools, "execute", _execute)


async def _run(sync: str, workspace: FakeWorkspace, db: FakeDb, min_support: int = 2):
    from api import shopify

    if sync == "products":
        return await shopify._product_sync_impl(workspace.id, db)
    return await shopify._orders_sync_impl(workspace.id, 90, min_support, db)


@pytest.mark.asyncio
@pytest.mark.parametrize("sync, block", SYNCS)
async def test_a_setting_saved_while_the_sync_runs_is_kept(monkeypatch, sync, block):
    _, workspace, db = await _harness(monkeypatch, sync)
    _while_shopify_exports(monkeypatch, lambda: db.saved_by_someone_else(brand_kit=BRAND_KIT))

    await _run(sync, workspace, db)

    assert db.stored["brand_kit"] == BRAND_KIT
    assert db.stored[block]["status"] == "complete"
    assert db.stored["shopify_domain"] == "fixture-lighting.myshopify.com"


@pytest.mark.asyncio
@pytest.mark.parametrize("sync, block", SYNCS)
@pytest.mark.parametrize("failure, status", [(RuntimeError("no answer"), 500), (HTTPException(502, "refused"), 502)])
async def test_a_setting_saved_while_a_sync_fails_is_kept(monkeypatch, sync, block, failure, status):
    _, workspace, db = await _harness(monkeypatch, sync)

    def _saved_then_failed() -> None:
        db.saved_by_someone_else(brand_kit=BRAND_KIT)
        raise failure

    _while_shopify_exports(monkeypatch, _saved_then_failed)

    with pytest.raises(HTTPException) as failed:
        await _run(sync, workspace, db)

    assert failed.value.status_code == status
    assert db.stored["brand_kit"] == BRAND_KIT
    assert db.stored[block]["status"] == "error"


@pytest.mark.asyncio
@pytest.mark.parametrize("sync, block", SYNCS)
async def test_the_export_is_waited_for_off_the_event_loop(monkeypatch, sync, block):
    _, workspace, db = await _harness(monkeypatch, sync)
    threads = []
    _while_shopify_exports(monkeypatch, lambda: threads.append(threading.get_ident()))

    await _run(sync, workspace, db)

    assert len(threads) == 1 and threads[0] != threading.get_ident()
    assert db.stored[block]["status"] == "complete"


@pytest.mark.asyncio
async def test_the_catalogue_sync_reads_the_orders_state_as_it_ends(monkeypatch):
    before = {"orders_sync": {"status": "complete", "fbt_edges_added": 5}}
    ended_meanwhile = {"status": "complete", "fbt_edges_added": 0}
    _, workspace, db = await _harness(monkeypatch, "products", settings=before)
    _while_shopify_exports(monkeypatch, lambda: db.saved_by_someone_else(orders_sync=ended_meanwhile))

    await _run("products", workspace, db)

    assert db.stored["orders_sync"] == ended_meanwhile
    assert db.stored["product_sync"]["fbt_integrity"] == {"reported": 0, "present": 0, "drift": 0, "ok": True}


@pytest.mark.asyncio
async def test_an_orders_sync_with_no_pair_to_add_is_complete(monkeypatch):
    from modules.knowledge.graph_extraction import map_shopify_orders

    graph_service, workspace, db = await _harness(monkeypatch, "orders")
    earlier = map_shopify_orders(ORDERS_JSONL_PATH.read_text().splitlines(), bulk_op_id="earlier", min_support=2)
    await graph_service.import_graph(workspace.id, earlier, merge=True)
    assert len(fbt_edges_of(await graph_service.load_graph(workspace.id))) == 2

    answer = await _run("orders", workspace, db, min_support=99)

    assert (answer.status, answer.fbt_edges_added, answer.total_orders_analysed) == ("complete", 0, 5)
    state = db.stored["orders_sync"]
    assert state["total_orders_analysed"] == 5
    assert (state["status"], state["fbt_edges_added"], state["stale_fbt_removed"]) == ("complete", 0, 2)
    assert state["fbt_integrity"] == {"reported": 0, "present": 0, "drift": 0, "ok": True}
    graph = await graph_service.load_graph(workspace.id)
    assert fbt_edges_of(graph) == [] and "shopify_product_9001" in graph


@pytest.mark.asyncio
async def test_a_catalogue_published_while_the_old_pairs_are_removed_is_kept(monkeypatch):
    import modules.knowledge.graph_service as graph_service_mod
    from modules.knowledge.graph_extraction import map_shopify_orders

    merging = make_graph_service()  # before the harness, which serves its own service from then on
    cleaning, workspace, db = await _harness(monkeypatch, "orders")
    earlier = map_shopify_orders(ORDERS_JSONL_PATH.read_text().splitlines(), bulk_op_id="earlier", min_support=2)
    await cleaning.import_graph(workspace.id, earlier, merge=True)
    stored: Dict[str, Any] = {}

    async def _store(_ws: Any, graph: Any, *_rest: Any) -> None:
        stored["graph"] = graph.copy()

    async def _a_catalogue_sync_renames_the_lamp(_ws: Any) -> None:
        renamed = stored["graph"].copy()
        renamed.nodes["shopify_product_9001"]["label"] = "Renamed Lamp"
        stored["graph"] = renamed

    def _merging_reads_what_is_stored():
        merging._cache[workspace.id] = stored["graph"].copy()
        return merging

    cleaning._export_graph = merging._export_graph = _store
    cleaning._prune_history = _a_catalogue_sync_renames_the_lamp  # the last step of the clean-up's publish
    services = iter([lambda: cleaning, _merging_reads_what_is_stored])
    monkeypatch.setattr(graph_service_mod, "GraphifyService", lambda: next(services)())

    await _run("orders", workspace, db)

    assert stored["graph"].nodes["shopify_product_9001"]["label"] == "Renamed Lamp"
    assert len(fbt_edges_of(stored["graph"])) == 2
    assert db.stored["orders_sync"]["fbt_integrity"] == {"reported": 2, "present": 2, "drift": 0, "ok": True}
