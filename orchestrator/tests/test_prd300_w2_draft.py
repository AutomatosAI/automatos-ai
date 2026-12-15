"""PRD-300 Wave 2 (US-202): ``POST /api/dashboards/draft``, a document checked and read once, stored nowhere.

* The answer is ``{document, messages}``: the checked document on the fixed draft surface id (or, with
  ``dashboard_id``, that dashboard's), and one message, the document with each feed's state as a read gives it.
* A tool feed runs through the trial path: one "feed tried" audit row each, and its state says when it was tried,
  how long it took and what it shows. Core's numbers are read as the caller.
* Nothing is stored: no dashboard, no version, no feed row; the only rows are the trials' audit rows.
* Past the hour's trials a tool feed is ``unavailable`` with the trial's sentence, nothing runs, and the draft
  still answers 200: never 429.
* The checks are a save's, but not the note and not the workspace's limit of tool feeds: a refused document is
  422 with the check's sentence, and the limit set to 0 still lets a draft through.
* Another workspace's dashboard id is 404.
* A telemetry feed's state in a draft carries its thresholds, as a saved dashboard's does (15 Dec 2026), so a draft
  and a card draw the same Warn and Critical lines as the saved page; a feed with none carries none.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``). The executor is a fake.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from api import activity
from config import config
from services.a2ui_pages.document import dashboard_surface_id
from services.dashboards import audit, feed_run
from services.dashboards.draft import DRAFT_SURFACE_ID, tool_draft_state
from services.dashboards.feed_run import FeedOutcome
from services.dashboards.feeds.definition import checked_feed
from services.dashboards.trial import TOO_MANY_TRIES
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r
from tests import helpers_prd300_w2_server as s

DRAFT = d.DASHBOARDS + "/draft"
BOARD = {"board": d.board_feed()}


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(activity, "get_board_stats", lambda **_kw: {"total_tasks": 4})
    f.deny(monkeypatch)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def owner(db, ws):
    return h.member(db, ws, "owner")


@pytest.fixture
def manager(db, owner):
    return d.client_factory(db)(owner[0])


@pytest.fixture
def shop(db, ws):
    return r.shop(db, ws)


@pytest.fixture
def executor(monkeypatch):
    fake = r.FakeExecutor(answer=r.result_of(r.ORDERS))
    monkeypatch.setattr(feed_run, "default_executor", lambda: fake)
    return fake


def _feeds(body):
    (message,) = body["messages"]
    assert message["createSurface"]["surfaceId"] == body["document"]["createSurface"]["surfaceId"]
    return message["createSurface"]["dataModel"]["feeds"]


def _tried(db, ws):
    return [row for row in d.audit_rows(db, ws) if row[0] == audit.FEED_TRIED]


def test_a_draft_answers_its_document_with_each_feeds_data_and_stores_nothing(db, ws, manager, shop, executor):
    before = s.stored_counts(db, ws)
    document = d.document({"orders": r.orders_feed(*shop), **BOARD})

    answer = manager.post(DRAFT, json={"document": document})

    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert set(body) == {"document", "messages"}
    assert body["document"]["createSurface"]["surfaceId"] == DRAFT_SURFACE_ID
    states = _feeds(body)
    orders, board = states["orders"], states["board"]
    assert (orders["status"], orders["data"], orders["error"]) == ("ok", {"value": 3}, None)
    assert orders["took_ms"] >= 0 and orders["fetched_at"] == orders["tried_at"]
    assert datetime.fromisoformat(orders["tried_at"]).tzinfo is not None
    assert orders["describe"] == {"asks": [], "shows": "How many orders."}
    assert orders["source"]["app"] == "Test Shop" and orders["every"] == 3600
    assert (board["status"], board["data"]) == ("ok", {"value": 4})
    assert len(executor.calls) == 1
    assert s.stored_counts(db, ws) == before
    assert [row[0] for row in d.audit_rows(db, ws)] == [audit.FEED_TRIED]
    assert _tried(db, ws)[0][3] == {"kind": "tool", "app": shop[0], "action": shop[1]}


def test_a_draft_of_a_dashboard_takes_its_surface_id(db, ws, manager):
    dashboard_id = d.make_one(manager)["dashboard"]["id"]
    before = s.stored_counts(db, ws)

    answer = manager.post(DRAFT, json={"document": d.document(BOARD), "dashboard_id": dashboard_id})

    assert answer.status_code == 200, answer.text
    assert answer.json()["document"]["createSurface"]["surfaceId"] == dashboard_surface_id(dashboard_id)
    assert s.stored_counts(db, ws) == before


def test_past_the_hours_trials_a_tool_feed_is_unavailable_and_the_draft_still_answers(
        db, ws, manager, shop, executor, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_FEED_TRIES_PER_HOUR", 0)

    answer = manager.post(DRAFT, json={"document": d.document({"orders": r.orders_feed(*shop), **BOARD})})

    assert answer.status_code == 200, answer.text
    states = _feeds(answer.json())
    assert (states["orders"]["status"], states["orders"]["error"]) == ("unavailable", TOO_MANY_TRIES.format(limit=0))
    assert (states["orders"]["data"], states["orders"]["tried_at"]) == (None, None)
    assert states["board"]["status"] == "ok"
    assert executor.calls == [] and _tried(db, ws) == []


def test_each_tool_feed_counts_as_one_trial(db, ws, manager, shop, executor, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_FEED_TRIES_PER_HOUR", 1)
    feeds = {"orders": r.orders_feed(*shop), "more": r.orders_feed(*shop, params={"limit": 3})}

    states = _feeds(manager.post(DRAFT, json={"document": d.document(feeds)}).json())

    assert [states[key]["status"] for key in ("orders", "more")] == ["ok", "unavailable"]
    assert len(executor.calls) == 1 and len(_tried(db, ws)) == 1


def test_the_workspaces_limit_of_tool_feeds_is_not_a_drafts(db, ws, manager, shop, executor, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_TOOL_FEEDS_PER_WORKSPACE", 0)

    answer = manager.post(DRAFT, json={"document": d.document({"orders": r.orders_feed(*shop)})})

    assert answer.status_code == 200, answer.text
    assert _feeds(answer.json())["orders"]["status"] == "ok"


def test_a_document_that_does_not_pass_is_refused_with_the_checks_sentence(db, ws, manager, executor):
    document = d.document()
    document["createSurface"]["components"][0]["children"].append("nowhere")
    before = s.stored_counts(db, ws)

    answer = manager.post(DRAFT, json={"document": document})

    assert answer.status_code == 422 and answer.json()["detail"].startswith("the document")
    assert s.stored_counts(db, ws) == before and d.audit_rows(db, ws) == [] and executor.calls == []


def test_a_feed_the_workspace_may_not_have_is_refused(db, ws, manager, executor):
    document = d.document({"orders": r.orders_feed("NOTCONNECTED", "NOTCONNECTED_LIST_ORDERS")})

    answer = manager.post(DRAFT, json={"document": document})

    assert answer.status_code == 422
    assert d.audit_rows(db, ws) == [] and executor.calls == []


def test_another_workspaces_dashboard_is_404(db, manager):
    stranger_ws = h.workspace(db)
    stranger = d.client_factory(db)(h.member(db, stranger_ws, "owner")[0])
    dashboard_id = d.make_one(manager)["dashboard"]["id"]

    for wanted in (dashboard_id, d.NO_SUCH_ID, "not-an-id"):
        answer = stranger.post(DRAFT, json={"document": d.document(), "dashboard_id": wanted})
        assert answer.status_code == 404
    assert s.stored_counts(db, stranger_ws) == (0, 0, 0)


LIVE_SOURCE = {"kind": "datasource", "connection_id": "11111111-1111-1111-1111-111111111111",
               "engine": "prometheus", "query": "sum(rate(http_requests_total[5m]))"}


@pytest.mark.parametrize("thresholds, said", [({"warn": 5, "critical": 9}, {"warn": 5.0, "critical": 9.0}),
                                              (None, None)])
def test_a_telemetry_feeds_draft_state_carries_its_thresholds(thresholds, said):
    definition = {"source": LIVE_SOURCE, "shape": {"kind": "value"},
                  **({"thresholds": thresholds} if thresholds else {})}
    feed = checked_feed("requests", definition)
    outcome = FeedOutcome("ok", {"value": 7.0}, None, 4)

    state = tool_draft_state(feed, {"kind": "datasource", "name": "Metrics"}, outcome, datetime(2026, 12, 15, 10, tzinfo=timezone.utc))

    assert state.get("thresholds") == said and state["status"] == "ok"
