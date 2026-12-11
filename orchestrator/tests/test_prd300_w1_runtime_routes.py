"""PRD-300 Wave 1 (US-110, US-112): a refresh, the sources and a trial run, through their routes.

* ``POST /api/dashboards/{id}/refresh`` (a manager's) makes the dashboard's tool feeds due now and writes "refresh
  asked"; a second ask inside a minute is 429 with its sentence and changes nothing; a viewer and an editor get
  403; another workspace gets 404.
* ``GET /api/dashboards/sources`` (a manager's) lists what a dashboard can read, and with ``app`` that app's read
  actions; an app not connected is 422; a viewer and an editor get 403.
* ``POST /api/dashboards/feeds/try`` (a manager's) runs one definition once and stores nothing: no feed row, one
  "feed tried" audit row naming the app and the action and never a parameter or the answer. The answer is
  ``{"status", "data", "outline", "error", "took_ms"}``. Past ``DASHBOARD_FEED_TRIES_PER_HOUR`` in the last hour it
  is 429. Another workspace's connection is never used (422, nothing runs, nothing audited).
* ``try_feed`` called with no request context (as Auto's tool calls it) answers a core read's declared outline,
  with no data, and does not run the read.
* A server key is refused on the four new routes.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``). Every seed a route could roll back
is committed first. The executor is ``FakeExecutor``; nothing calls Composio.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from api import activity, dashboards_common
from config import config
from core.models.dashboards import DashboardFeedValue
from services.dashboards import audit, feed_run
from services.dashboards.feeds.reads import NAMED_READS
from services.dashboards.live import REFRESH_EVERY_SECONDS, REFRESHED_JUST_NOW
from services.dashboards.shapes.outline import outline_of
from services.dashboards.trial import TOO_MANY_TRIES, try_feed
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r

TRY = d.DASHBOARDS + "/feeds/try"
SOURCES = d.DASHBOARDS + "/sources"
TRIAL_KEYS = ["status", "data", "outline", "error", "took_ms", "keys_hidden"]
BOARD = {"source": {"kind": "automatos", "read": "board.stats"}, "shape": {"kind": "value", "field": "/total_tasks"}}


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
def owner(db, ws):
    return h.member(db, ws, "owner")


@pytest.fixture
def client_for(db):
    return d.client_factory(db)


@pytest.fixture
def shop(db, ws):
    return r.shop(db, ws)


@pytest.fixture
def executor(monkeypatch):
    fake = r.FakeExecutor(answer=r.result_of(r.ORDERS))
    monkeypatch.setattr(feed_run, "default_executor", lambda: fake)
    return fake


def _as(db, ws, role, client_for):
    return client_for(h.member(db, ws, role)[0])


def _tried(db, ws):
    return [row for row in d.audit_rows(db, ws) if row[0] == audit.FEED_TRIED]


def _feed_rows(db, ws):
    db.expire_all()
    return db.query(DashboardFeedValue).filter(DashboardFeedValue.workspace_id == ws).all()


# --------------------------------------------------------------------------- a refresh


def test_a_refresh_makes_the_tool_feeds_due_now_once_a_minute(db, ws, owner, client_for, shop):
    made = r.make(db, r.caller_of(ws, owner[1]), {"orders": r.orders_feed(*shop), "board": BOARD})
    dashboard_id = r.dashboard_id_of(made)
    later = datetime.now(timezone.utc) + timedelta(hours=5)
    r.rows(db, dashboard_id)["orders"].next_run_at = later
    db.commit()
    manager = client_for(owner[0])

    before = datetime.now(timezone.utc)
    first = manager.post(d.url(dashboard_id, "/refresh"))

    assert first.status_code == 200, first.text
    # PRD-300 W2 (US-201): the answer says how often the timer ticks.
    assert first.json() == {"dashboard": dashboard_id, "feeds": ["orders"],
                            "next_tick_seconds": config.DASHBOARD_FEEDS_TICK_SECONDS}
    assert r.rows(db, dashboard_id)["orders"].next_run_at <= datetime.now(timezone.utc)
    assert r.rows(db, dashboard_id)["orders"].next_run_at >= before - timedelta(seconds=1)
    asked = [row for row in d.audit_rows(db, ws) if row[0] == audit.REFRESH_ASKED]
    assert [(row[1], row[3]) for row in asked] == [(dashboard_id, {"feeds": ["orders"]})]

    r.rows(db, dashboard_id)["orders"].next_run_at = later
    db.commit()
    second = manager.post(d.url(dashboard_id, "/refresh"))

    # PRD-300 W2 (US-201): the refusal says the seconds left, in its sentence and in Retry-After.
    wait = int(second.headers["Retry-After"])
    assert 1 <= wait <= REFRESH_EVERY_SECONDS
    assert (second.status_code, second.json()["detail"]) == (
        429, REFRESHED_JUST_NOW.format(seconds=wait, unit="second" if wait == 1 else "seconds"))
    assert r.rows(db, dashboard_id)["orders"].next_run_at == later
    assert len([row for row in d.audit_rows(db, ws) if row[0] == audit.REFRESH_ASKED]) == 1


@pytest.mark.parametrize("role", ["viewer", "editor"])
def test_a_viewer_and_an_editor_cannot_refresh(db, ws, owner, client_for, shop, role):
    made = r.make(db, r.caller_of(ws, owner[1]), {"orders": r.orders_feed(*shop)})

    answer = _as(db, ws, role, client_for).post(d.url(r.dashboard_id_of(made), "/refresh"))

    assert answer.status_code == 403
    assert [row for row in d.audit_rows(db, ws) if row[0] == audit.REFRESH_ASKED] == []


def test_another_workspace_gets_404_for_a_refresh_and_the_data(db, ws, owner, client_for, shop):
    dashboard_id = r.dashboard_id_of(r.make(db, r.caller_of(ws, owner[1]), {"orders": r.orders_feed(*shop)},
                                            audience="workspace"))
    stranger = client_for(h.member(db, h.workspace(db), "owner")[0])

    answers = [stranger.post(d.url(dashboard_id, "/refresh")), stranger.get(d.url(dashboard_id, "/data"))]

    assert [answer.status_code for answer in answers] == [404, 404]


# --------------------------------------------------------------------------- the sources


def test_a_manager_lists_the_sources_and_an_apps_read_actions(db, ws, owner, client_for, shop):
    app, action = shop
    manager = client_for(owner[0])

    listed = manager.get(SOURCES)
    one_app = manager.get(SOURCES, params={"app": app})

    assert listed.status_code == 200, listed.text
    body = listed.json()
    assert [item["read"] for item in body["automatos"]] == list(NAMED_READS)
    assert [item["app"] for item in body["apps"]] == [app] and body["app"] is None
    assert one_app.status_code == 200, one_app.text
    assert [item["action"] for item in one_app.json()["app"]["actions"]] == [action]


def test_an_app_not_connected_is_422(db, ws, owner, client_for):
    other = f.app_name()
    f.cache_app(db, other, "Other Shop")
    db.commit()

    answer = client_for(owner[0]).get(SOURCES, params={"app": other})

    assert answer.status_code == 422
    assert answer.json()["detail"].startswith("Other Shop is not connected in this workspace.")


@pytest.mark.parametrize("role", ["viewer", "editor"])
def test_a_viewer_and_an_editor_cannot_list_the_sources_or_try_a_feed(db, ws, client_for, shop, executor, role):
    client = _as(db, ws, role, client_for)

    answers = [client.get(SOURCES), client.post(TRY, json={"feed": r.orders_feed(*shop)})]

    assert [answer.status_code for answer in answers] == [403, 403]
    assert executor.calls == [] and _tried(db, ws) == []


# --------------------------------------------------------------------------- a trial


def test_a_trial_runs_once_stores_nothing_and_audits_the_source_alone(db, ws, owner, client_for, shop, executor):
    app, action = shop
    definition = r.orders_feed(app, action, params={"limit": 7})

    answer = client_for(owner[0]).post(TRY, json={"feed": definition})

    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert list(body) == TRIAL_KEYS
    assert (body["status"], body["data"], body["error"]) == ("ok", {"value": 3}, None)
    # Only the names the action's stored output declares are shown: "orders", not each order's "id" and "total".
    assert body["outline"] == {"orders": {"list": 3, "first": {"map": 2, "each": "number"}}}
    assert body["outline"] == outline_of(r.ORDERS, {"orders", "data", "successful", "error"})
    assert body["keys_hidden"] is False and isinstance(body["took_ms"], int)
    assert [(call["action"], call["params"], call["workspace_id"]) for call in executor.calls] == [
        (action, {"limit": 7}, ws)]
    assert _feed_rows(db, ws) == []
    tried = _tried(db, ws)
    assert [(row[1], row[3]) for row in tried] == [(None, {"kind": "tool", "app": app, "action": action})]


def test_a_failed_trial_answers_its_sentence_and_no_provider_text(db, ws, owner, client_for, shop, executor):
    executor.answer = r.failed_result()

    body = client_for(owner[0]).post(TRY, json={"feed": r.orders_feed(*shop)}).json()

    assert body["status"] == "failed" and body["data"] is None and body["error"]
    assert r.PROVIDER_SECRET_TEXT not in str(body)


def test_trials_past_the_hourly_limit_are_429(db, ws, owner, client_for, shop, executor, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_FEED_TRIES_PER_HOUR", 2)
    manager = client_for(owner[0])

    answers = [manager.post(TRY, json={"feed": r.orders_feed(*shop)}) for _ in range(3)]

    assert [answer.status_code for answer in answers] == [200, 200, 429]
    assert answers[2].json()["detail"] == TOO_MANY_TRIES.format(limit=2)
    assert len(executor.calls) == 2 and len(_tried(db, ws)) == 2


def test_another_workspaces_connection_is_never_used(db, ws, owner, client_for, executor):
    theirs = r.shop(db, h.workspace(db))

    answer = client_for(owner[0]).post(TRY, json={"feed": r.orders_feed(*theirs)})

    assert answer.status_code == 422
    assert executor.calls == [] and _tried(db, ws) == []


def test_a_trial_of_a_core_read_runs_it_as_the_caller(db, ws, owner, client_for, monkeypatch):
    monkeypatch.setattr(activity, "get_board_stats", lambda **_kw: {"total_tasks": 4})

    body = client_for(owner[0]).post(TRY, json={"feed": BOARD}).json()

    assert (body["status"], body["data"]) == ("ok", {"value": 4})
    assert body["outline"] == {"total_tasks": "number"}
    assert [(row[1], row[3]) for row in _tried(db, ws)] == [(None, {"kind": "automatos", "read": "board.stats"})]


def test_with_no_request_context_a_core_read_answers_its_declared_outline_and_is_not_run(db, ws, owner,
                                                                                         monkeypatch):
    def never(**_kw):
        raise AssertionError("the read ran with no request context")

    monkeypatch.setattr(activity, "get_board_stats", never)
    caller = r.caller_of(ws, owner[1])

    body = asyncio.run(try_feed(caller, BOARD, db_work=r.inline_work(db)))

    assert body == {"status": "ok", "data": None, "outline": NAMED_READS["board.stats"].outline, "error": None,
                    "took_ms": 0, "keys_hidden": False}
    assert len(_tried(db, ws)) == 1


def test_a_server_key_is_refused_on_the_new_routes(db, ws, owner, client_for, shop, executor):
    dashboard_id = r.dashboard_id_of(r.make(db, r.caller_of(ws, owner[1]), {"orders": r.orders_feed(*shop)}))
    client = client_for(h.server_key(ws))

    answers = [client.get(SOURCES), client.post(TRY, json={"feed": r.orders_feed(*shop)}),
               client.get(d.url(dashboard_id, "/data")), client.post(d.url(dashboard_id, "/refresh"))]

    assert [(a.status_code, a.json()["detail"]) for a in answers] == [
        (403, dashboards_common.SERVER_KEY_REFUSED)] * 4
    assert executor.calls == []

