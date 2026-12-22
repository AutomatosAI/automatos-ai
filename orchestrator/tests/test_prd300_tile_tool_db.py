"""PRD-300 (13 Dec 2026): ``platform_show_dashboard_tile`` on the database, through the real dashboards service.

* A manager's tile over a connected app's read is checked, tried once (one "feed tried" audit row, the app called
  once) and handed over as the card; nothing else is stored, and no value of the app's answer reaches what the model
  reads (D7).
* The app's failure is refused with core's sentence, and nothing is handed over.
* A viewer is refused before anything is checked or tried: no audit row, the app never called.
* An app the workspace has not connected is refused by the draft's checks before any trial.

No network: the executor is a fake (``feed_run.default_executor``).
"""
from __future__ import annotations

import asyncio
import json

import pytest

from config import config
from modules.tools.discovery import handlers_dashboards as handlers
from modules.tools.formatting.result_formatter import ToolResultFormatter
from services.dashboards import audit, feed_run
from services.dashboards.access import NOT_A_MANAGER
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r
from tests import helpers_prd300_w2_server as s

TOOL = "platform_show_dashboard_tile"
MARKER = "Marker Customer, 12 Pine Road, owes 4410.17"
ORDERS = {"orders": [{"id": 1, "total": "12.50", "note": MARKER}, {"id": 2, "total": "7.50", "note": MARKER}]}
LABEL = "Orders from the shop"


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    f.deny(monkeypatch)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def shop(db, ws):
    return r.shop(db, ws)


@pytest.fixture
def executor(monkeypatch):
    fake = r.FakeExecutor(answer=r.result_of(ORDERS))
    monkeypatch.setattr(feed_run, "default_executor", lambda: fake)
    return fake


def _show(db, ws, pk, feed):
    return asyncio.run(handlers.show_dashboard_tile_tool(db, ws, {"label": LABEL, "feed": feed,
                                                                  "_driving_user_id": pk}))


def test_a_managers_tile_is_tried_once_and_handed_over_storing_nothing_else(db, ws, shop, executor):
    _ctx, owner = h.member(db, ws, "owner")
    before = s.stored_counts(db, ws)

    answer = _show(db, ws, owner, r.orders_feed(*shop))

    assert answer["success"] is True and answer["status"] == "ok", answer
    card = answer["frontend_data"]["dashboard_card"]
    components = card["document"]["createSurface"]["components"]
    assert card["title"] == LABEL and [part["component"] for part in components] == ["Stack", "Stat"]
    assert len(executor.calls) == 1
    assert [row[0] for row in d.audit_rows(db, ws)] == [audit.FEED_TRIED]
    assert s.stored_counts(db, ws) == before
    read = ToolResultFormatter.format_for_llm(answer, TOOL)
    assert MARKER not in read and "Pine" not in read and "4410" not in read and "createSurface" not in read


def test_the_apps_failure_is_refused_and_nothing_is_handed_over(db, ws, shop, executor):
    _ctx, owner = h.member(db, ws, "owner")
    executor.answer = r.failed_result()

    answer = _show(db, ws, owner, r.orders_feed(*shop))

    assert answer["success"] is False and "frontend_data" not in answer
    assert "platform_try_dashboard_feed" in answer["error"] and r.PROVIDER_SECRET_TEXT not in json.dumps(answer)


def test_a_viewer_is_refused_before_anything_is_checked_or_tried(db, ws, shop, executor):
    _ctx, viewer = h.member(db, ws, "viewer")

    assert _show(db, ws, viewer, r.orders_feed(*shop)) == {"success": False, "error": NOT_A_MANAGER}
    assert executor.calls == [] and d.audit_rows(db, ws) == []


def test_an_app_not_connected_is_refused_before_any_trial(db, ws, executor):
    _ctx, owner = h.member(db, ws, "owner")

    answer = _show(db, ws, owner, r.orders_feed("NOTCONNECTED", "NOTCONNECTED_LIST_ORDERS"))

    assert answer["success"] is False and answer["error"]
    assert executor.calls == [] and d.audit_rows(db, ws) == []
