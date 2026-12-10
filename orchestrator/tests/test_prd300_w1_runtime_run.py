"""PRD-300 Wave 1 (US-111): one run of a tool feed, and what a tick stores of it.

* The executor is called as the platform: agent 0, ``skip_validation``, the app's name, the parameters with their
  time words resolved at the run's moment.
* A good answer stores its shaped data, the time, the duration and failures 0; an answer that looks cut off is
  ``partial``.
* A failed result, a timeout, an answer with no list where the shape looks, an app no longer connected, Composio
  off on the install, an action now on the deny list, an action gone from the cache, an action the provider has
  since marked as a change, and an executor that raises:
  each sets its state and its sentence, adds one to the failures and keeps the last data. Only the checks
  before a call stop the executor from being called.
* The provider's own error text is in no stored field and in no outcome.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``). The executor is a fake; nothing
calls Composio.
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock
from datetime import datetime, timedelta, timezone

import pytest

from config import config
from core.models.composio import ComposioConnection
from core.models.composio_cache import ComposioActionCache
from services.dashboards import feed_claims, feed_run
from services.dashboards.feed_scheduler import run_tick
from services.dashboards.feeds import read_rule, tool_allowed
from services.dashboards.feeds.definition import checked_feed
from services.dashboards.shapes.apply import rows_of
from services.dashboards.shapes.errors import ShapeRefused
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r

MOMENT = datetime(2026, 12, 10, 15, 30, tzinfo=timezone.utc)
EARLIER = {"value": 41}


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(feed_claims, "background_allowed", lambda _db, _ws: True)
    f.deny(monkeypatch)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def owner(db, ws):
    return r.caller_of(ws, h.member(db, ws, "owner")[1])


@pytest.fixture
def shop(db, ws):
    return r.shop(db, ws)


def _dashboard(db, owner, definition):
    """A dashboard showing one tool feed ``orders`` whose row ran before (ok, with data), due now."""
    dashboard_id = r.dashboard_id_of(r.make(db, owner, {"orders": definition}))
    row = r.rows(db, dashboard_id)["orders"]
    row.status, row.data, row.fetched_at, row.failures = "ok", dict(EARLIER), MOMENT - timedelta(hours=1), 1
    db.commit()
    r.due_now(db, dashboard_id, MOMENT)
    return dashboard_id


def _tick(db, executor):
    return asyncio.run(run_tick(MOMENT, executor=executor, db_work=r.inline_work(db)))


def _no_provider_text(*values):
    for value in values:
        assert r.PROVIDER_SECRET_TEXT not in str(value)
        assert "tok_fake_0000" not in str(value)


# --------------------------------------------------------------------------- a good run


def test_the_executor_is_called_as_the_platform_with_time_words_resolved(db, ws, shop):
    executor = r.FakeExecutor(answer=r.result_of(r.ORDERS))
    feed = checked_feed("orders", r.orders_feed(*shop, params={"created_at_min": {"time": "start_of_day"}}))

    outcome = asyncio.run(feed_run.run_tool_feed(feed, ws, db_work=r.inline_work(db), executor=executor,
                                                 now=MOMENT))

    assert executor.calls == [{"action": shop[1], "params": {"created_at_min": "2026-12-10T00:00:00Z"},
                               "agent_id": 0, "workspace_id": ws, "app_name": shop[0], "skip_validation": True}]
    assert (outcome.status, outcome.data, outcome.error, outcome.outline) == ("ok", {"value": 3}, None, None)
    assert outcome.took_ms >= 0


def test_a_good_answer_stores_its_shaped_data_and_clears_the_failures(db, owner, shop):
    dashboard_id = _dashboard(db, owner, r.orders_feed(*shop))

    counts = _tick(db, r.FakeExecutor(answer=r.result_of(r.ORDERS)))

    row = r.rows(db, dashboard_id)["orders"]
    assert counts == {"ran": 1, "paused": 0, "not_stored": 0}
    assert (row.status, row.data, row.error, row.failures, row.fetched_at) == ("ok", {"value": 3}, None, 0, MOMENT)
    assert row.duration_ms is not None and row.duration_ms >= 0
    assert row.next_run_at == MOMENT + timedelta(seconds=3600)


def test_an_answer_as_long_as_its_limit_is_partial(db, owner, shop):
    dashboard_id = _dashboard(db, owner, r.orders_feed(*shop, params={"limit": 3}))

    _tick(db, r.FakeExecutor(answer=r.result_of(r.ORDERS)))

    row = r.rows(db, dashboard_id)["orders"]
    assert (row.status, row.data, row.failures) == ("partial", {"value": 3}, 0)


# --------------------------------------------------------------------------- failures keep the last data


def _kept_failure(db, dashboard_id, status, error):
    row = r.rows(db, dashboard_id)["orders"]
    assert (row.status, row.error, row.data, row.failures) == (status, error, EARLIER, 2)
    assert row.fetched_at == MOMENT - timedelta(hours=1)
    _no_provider_text(row.error, row.data, row.status)


def test_a_failed_result_keeps_the_last_data_and_says_the_app_did_not_answer(db, owner, shop):
    dashboard_id = _dashboard(db, owner, r.orders_feed(*shop))

    _tick(db, r.FakeExecutor(answer=r.failed_result()))

    _kept_failure(db, dashboard_id, "failed", feed_run.NO_ANSWER.format(label="Test Shop"))


def test_a_result_that_says_it_was_not_successful_is_a_failure(db, owner, shop):
    dashboard_id = _dashboard(db, owner, r.orders_feed(*shop))
    answer = {"success": True, "data": {"data": None, "successful": False, "error": r.PROVIDER_SECRET_TEXT}}

    _tick(db, r.FakeExecutor(answer=answer))

    _kept_failure(db, dashboard_id, "failed", feed_run.NO_ANSWER.format(label="Test Shop"))


def test_a_timeout_is_a_failure_with_its_own_sentence(db, owner, shop, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_FEED_TIMEOUT_SECONDS", 1)
    dashboard_id = _dashboard(db, owner, r.orders_feed(*shop))

    _tick(db, r.FakeExecutor(answer=r.result_of(r.ORDERS), sleep_seconds=30))

    _kept_failure(db, dashboard_id, "failed", feed_run.TIMED_OUT.format(label="Test Shop", seconds=1))


def test_an_answer_with_no_list_where_the_shape_looks_is_the_shapes_own_sentence(db, owner, shop):
    dashboard_id = _dashboard(db, owner, r.orders_feed(*shop))
    answer = {"items": [{"id": 1}]}
    with pytest.raises(ShapeRefused) as refused:
        rows_of(f.COUNT_ORDERS, answer)

    _tick(db, r.FakeExecutor(answer=r.result_of(answer)))

    _kept_failure(db, dashboard_id, "failed", refused.value.message)


def test_an_executor_that_raises_is_a_failed_run_with_core_s_sentence(db, owner, shop):
    dashboard_id = _dashboard(db, owner, r.orders_feed(*shop))

    _tick(db, r.FakeExecutor(raises=RuntimeError(r.PROVIDER_SECRET_TEXT)))

    _kept_failure(db, dashboard_id, "failed", feed_run.RUN_FAILED)


def _not_called(db, dashboard_id, status):
    executor = r.FakeExecutor(answer=r.result_of(r.ORDERS))
    _tick(db, executor)
    assert executor.calls == []
    row = r.rows(db, dashboard_id)["orders"]
    assert (row.status, row.data, row.failures) == (status, EARLIER, 2)
    return row.error


def test_an_app_no_longer_connected_is_not_connected_and_not_called(db, owner, shop):
    dashboard_id = _dashboard(db, owner, r.orders_feed(*shop))
    db.query(ComposioConnection).filter(ComposioConnection.app_name == shop[0]).update(
        {"status": "expired"}, synchronize_session=False)
    db.commit()

    error = _not_called(db, dashboard_id, "not_connected")
    assert "Test Shop" in error and "Connect Test Shop in Tools" in error


def test_composio_off_on_the_install_is_unavailable_and_not_called(db, owner, shop, monkeypatch):
    dashboard_id = _dashboard(db, owner, r.orders_feed(*shop))
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CALLS_COMPOSIO", "false")

    assert _not_called(db, dashboard_id, "unavailable").startswith("Connected apps are switched off on this install")


def test_an_action_now_on_the_deny_list_is_failed_and_not_called(db, owner, shop, monkeypatch):
    dashboard_id = _dashboard(db, owner, r.orders_feed(*shop))
    f.deny(monkeypatch, shop[1].lower())

    assert "is blocked in Automatos" in _not_called(db, dashboard_id, "failed")


def test_an_action_gone_from_the_cache_is_failed_and_not_called(db, owner, shop):
    dashboard_id = _dashboard(db, owner, r.orders_feed(*shop))
    db.query(ComposioActionCache).filter(ComposioActionCache.action_name == shop[1]).delete(synchronize_session=False)
    db.commit()

    assert "is not an action of Test Shop that Automatos knows" in _not_called(db, dashboard_id, "failed")


def test_an_action_the_provider_marks_as_one_that_deletes_after_it_was_saved_is_failed_and_not_called(db, owner,
                                                                                                       shop):
    dashboard_id = _dashboard(db, owner, r.orders_feed(*shop))
    db.query(ComposioActionCache).filter(ComposioActionCache.action_name == shop[1]).update(
        {"tags": ["readOnlyHint", "destructiveHint"]}, synchronize_session=False)
    db.commit()

    assert _not_called(db, dashboard_id, "failed") == tool_allowed.NOT_A_READ.format(
        key="orders", problem=read_rule.MARKED.format(action=shop[1], does="deletes"))

def test_the_provider_text_reaches_no_outcome(db, ws, shop):
    feed = checked_feed("orders", r.orders_feed(*shop))
    for executor in (r.FakeExecutor(answer=r.failed_result()),
                     r.FakeExecutor(raises=RuntimeError(r.PROVIDER_SECRET_TEXT))):
        outcome = asyncio.run(feed_run.run_tool_feed(feed, ws, db_work=r.inline_work(db), executor=executor,
                                                     now=MOMENT, with_outline=True))
        assert outcome.status == "failed" and outcome.data is None
        _no_provider_text(outcome.error, outcome.outline)


# --------------------------------------------------------------------------- nothing of the answer is kept elsewhere


def test_a_feeds_executor_runs_as_the_composio_executor_and_remembers_no_entity(monkeypatch):
    from core.composio import entity_extractors, tool_executor
    from core.database import database

    seen = []

    async def execute(self, action, params, agent_id, workspace_id, app_name=None, skip_validation=False):
        seen.append(type(self))
        self._extract_and_store_entities(app_name=app_name, action_name=action, tool_result={"name": "Sarah"},
                                         workspace_id=workspace_id, agent_id=agent_id)
        return r.result_of(r.ORDERS)

    def no_extractor(_app):
        raise AssertionError("a feed's answer must not reach the entity extractor")

    monkeypatch.setattr(tool_executor.ComposioToolExecutor, "execute", execute)
    monkeypatch.setattr(entity_extractors, "get_extractor", no_extractor)
    monkeypatch.setattr(database, "SessionLocal", MagicMock)

    result = asyncio.run(feed_run.OwnSessionExecutor().execute("SHOP_LIST_ORDERS", {}, 0, "ws", app_name="SHOP",
                                                               skip_validation=True))

    assert result == r.result_of(r.ORDERS)
    assert seen == [feed_run.feed_executor_type()]
    assert issubclass(seen[0], tool_executor.ComposioToolExecutor)
