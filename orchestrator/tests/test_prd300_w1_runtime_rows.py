"""PRD-300 Wave 1 (US-111): the stored feed rows follow a dashboard's SHOWN version.

* A shown version gets one row for each TOOL feed (none for core's numbers or a module's records): pending, no
  data, failures 0, due at once, with the feed's digest.
* A save that changes a feed's definition resets that feed's row (pending, no data, no error, failures 0, due at
  once) and leaves an unchanged feed's row and data alone; a feed taken out loses its row.
* A deleted dashboard leaves no row.
* Where changes need approval, a version that waits has no rows, and a waiting version's new feed gets none while
  the shown one stands; approved, its rows are made.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``). Nothing calls Composio.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from config import config
from services.dashboards import records, versions
from services.dashboards.feeds.definition import checked_feed
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r

LATER = timedelta(hours=5)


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
    return r.caller_of(ws, h.member(db, ws, "owner")[1])


@pytest.fixture
def shop(db, ws):
    return r.shop(db, ws)


def _ran_before(db, dashboard_id):
    """Every row of the dashboard as if it had run: ok, with data, a failure count and a later due time."""
    moment = datetime.now(timezone.utc)
    for row in r.rows(db, dashboard_id).values():
        row.status, row.data, row.error = "ok", {"value": 9}, None
        row.fetched_at, row.failures, row.next_run_at, row.duration_ms = moment, 2, moment + LATER, 40
    db.commit()


def test_a_shown_version_gets_a_pending_row_for_each_tool_feed_due_at_once(db, owner, shop):
    before = datetime.now(timezone.utc)
    definition = r.orders_feed(*shop)
    made = r.make(db, owner, {"orders": definition, "board": d.board_feed()})

    rows = r.rows(db, r.dashboard_id_of(made))
    assert list(rows) == ["orders"]
    row = rows["orders"]
    assert (row.status, row.data, row.error, row.fetched_at, row.failures) == ("pending", None, None, None, 0)
    assert row.definition_digest == checked_feed("orders", definition).digest
    assert row.workspace_id == owner.workspace_id
    assert before - timedelta(seconds=1) <= row.next_run_at <= datetime.now(timezone.utc)


def test_a_changed_definition_resets_its_row_and_an_unchanged_one_keeps_its_data(db, owner, shop):
    feeds = {"orders": r.orders_feed(*shop), "totals": r.orders_feed(*shop, params={"limit": 50})}
    dashboard_id = r.dashboard_id_of(r.make(db, owner, feeds))
    _ran_before(db, dashboard_id)

    changed = {**feeds, "orders": r.orders_feed(*shop, every=7200)}
    versions.save_dashboard_version(db, owner, dashboard_id, d.document(changed))
    db.commit()

    rows = r.rows(db, dashboard_id)
    reset, kept = rows["orders"], rows["totals"]
    assert (reset.status, reset.data, reset.error, reset.fetched_at, reset.failures, reset.duration_ms) == (
        "pending", None, None, None, 0, None)
    assert reset.definition_digest == checked_feed("orders", changed["orders"]).digest
    assert reset.next_run_at <= datetime.now(timezone.utc)
    assert (kept.status, kept.data, kept.failures) == ("ok", {"value": 9}, 2)
    assert kept.next_run_at > datetime.now(timezone.utc) + LATER - timedelta(minutes=1)


def test_a_feed_taken_out_loses_its_row(db, owner, shop):
    feeds = {"orders": r.orders_feed(*shop), "totals": r.orders_feed(*shop, params={"limit": 50})}
    dashboard_id = r.dashboard_id_of(r.make(db, owner, feeds))

    versions.save_dashboard_version(db, owner, dashboard_id, d.document({"orders": feeds["orders"]}))
    db.commit()
    assert list(r.rows(db, dashboard_id)) == ["orders"]

    versions.save_dashboard_version(db, owner, dashboard_id, d.document({"board": d.board_feed()}))
    db.commit()
    assert r.rows(db, dashboard_id) == {}


def test_a_deleted_dashboard_leaves_no_row(db, owner, shop):
    dashboard_id = r.dashboard_id_of(r.make(db, owner, {"orders": r.orders_feed(*shop)}))
    assert list(r.rows(db, dashboard_id)) == ["orders"]

    records.delete_dashboard(db, owner, dashboard_id)
    db.commit()

    assert r.rows(db, dashboard_id) == {}


# --------------------------------------------------------------------------- where changes need approval


@pytest.fixture
def approving(db, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CALLS_COMPOSIO", "true")


def test_a_version_that_waits_has_no_rows_until_another_manager_approves_it(db, ws, owner, shop, approving):
    made = r.make(db, owner, {"orders": r.orders_feed(*shop)})
    dashboard_id = r.dashboard_id_of(made)
    assert made["waiting"] is not None and r.rows(db, dashboard_id) == {}

    approver = r.caller_of(ws, h.member(db, ws, "admin")[1], role="admin")
    versions.decide_dashboard_version(db, approver, dashboard_id, made["waiting"]["version"], True)
    db.commit()

    rows = r.rows(db, dashboard_id)
    assert list(rows) == ["orders"] and rows["orders"].status == "pending"


def test_a_waiting_versions_new_feed_gets_no_row_while_the_shown_one_stands(db, ws, owner, shop, approving):
    made = r.make(db, owner, {"orders": r.orders_feed(*shop)})
    dashboard_id = r.dashboard_id_of(made)
    approver = r.caller_of(ws, h.member(db, ws, "admin")[1], role="admin")
    versions.decide_dashboard_version(db, approver, dashboard_id, made["waiting"]["version"], True)
    db.commit()

    more = {"orders": r.orders_feed(*shop), "totals": r.orders_feed(*shop, params={"limit": 50})}
    saved = versions.save_dashboard_version(db, owner, dashboard_id, d.document(more))
    db.commit()

    assert saved["waiting"] is not None
    assert list(r.rows(db, uuid.UUID(dashboard_id))) == ["orders"]
