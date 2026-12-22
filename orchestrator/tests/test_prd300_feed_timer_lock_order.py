"""PRD-300 dashboards review, package 4: one lock order between the timers and a save.

* A claim commits before a dashboard out of line with its shown version is realigned, and the realignment locks
  the dashboard's page rows before its feed rows, as a save does; the row is brought in line and not run.
* ``pause``, ``refresh_dashboard`` and a datasource purge lock their feed rows in one query each, in Postgres's
  ``(dashboard_id, feed_key)`` (or ``feed_key``) order, never row by row in an order sorted in Python.
* ``feed_rows.locked_rows`` reads only the caller's workspace.
* Every writer takes its locks in one order, a step left out at most: the dashboard's row, its versions, its feed
  rows (a save, going back, a delete, a refresh, a claim's realignment); a pause and a purge take feed rows alone.
* A realignment run while a save of the same dashboard is in hand (two connections) waits for the save and keeps
  the feed rows the save made.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``); the executor is a fake.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone

import pytest
from sqlalchemy import event

from config import config
from services.dashboards import feed_claims, feed_realign
from services.dashboards import feed_scheduler as timer
from services.dashboards.feed_rows import STATUS_PENDING, locked_rows
from services.dashboards.live import refresh_dashboard
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r

MOMENT = datetime(2026, 12, 10, 15, 30, tzinfo=timezone.utc)
EVERY = 900
ORDERED_ACROSS = "ORDER BY dashboard_feed_values.dashboard_id, dashboard_feed_values.feed_key"


@pytest.fixture
def engine(test_engine):
    return test_engine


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


def _due(db, owner, shop, feeds=1):
    made = r.make(db, owner, {f"orders_{n}": r.orders_feed(*shop, every=EVERY) for n in range(feeds)})
    dashboard_id = r.dashboard_id_of(made)
    r.due_now(db, dashboard_id, MOMENT)
    return dashboard_id


@contextmanager
def _statements(engine):
    """The SQL sent while the block runs."""
    seen = []

    def record(_conn, _cursor, statement, *_rest):
        seen.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        yield seen
    finally:
        event.remove(engine, "before_cursor_execute", record)


def _feed_row_locks(seen):
    return [s for s in seen if "FROM dashboard_feed_values" in s and "FOR UPDATE" in s and "SKIP LOCKED" not in s]


def test_a_claim_commits_before_it_realigns_a_dashboard_and_locks_its_page_before_its_feed_rows(
        db, owner, shop, monkeypatch):
    dashboard_id = _due(db, owner, shop)
    row = r.rows(db, dashboard_id)["orders_0"]
    shown_digest, row.definition_digest = row.definition_digest, "an older definition"
    db.commit()
    steps = []
    real_commit, real_page, real_follow = db.commit, feed_realign.store.locked_live_rows, feed_realign.follow_shown

    def commit():
        steps.append("commit")
        real_commit()

    def page(*args, **kwargs):
        steps.append("page rows")
        return real_page(*args, **kwargs)

    def follow(*args, **kwargs):
        steps.append("feed rows")
        return real_follow(*args, **kwargs)

    monkeypatch.setattr(db, "commit", commit)
    monkeypatch.setattr(feed_realign.store, "locked_live_rows", page)
    monkeypatch.setattr(feed_realign, "follow_shown", follow)

    assert feed_claims.claim_due(db, MOMENT) == ()

    assert steps == ["commit", "page rows", "feed rows", "commit"]
    row = r.rows(db, dashboard_id)["orders_0"]
    assert (row.definition_digest, row.status) == (shown_digest, STATUS_PENDING)


def test_a_realignment_that_fails_is_rolled_back_and_the_others_go_on(db, owner, shop, monkeypatch):
    from sqlalchemy.exc import OperationalError

    first, second = _due(db, owner, shop), _due(db, owner, shop)
    real = feed_realign.realign

    def realign(db_, workspace_id, dashboard_id, now):
        if str(dashboard_id) == first:
            raise OperationalError("SELECT 1", {}, Exception("the database went away"))
        return real(db_, workspace_id, dashboard_id, now)

    monkeypatch.setattr(feed_realign, "realign", realign)

    failed = feed_realign.realign_all(db, [(owner.workspace_id, first), (owner.workspace_id, second)], MOMENT)

    assert [str(dashboard_id) for _ws, dashboard_id in failed] == [first]


def test_a_pause_locks_its_rows_in_one_query_in_the_order_a_save_takes_them(db, owner, shop, engine, monkeypatch):
    first, second = _due(db, owner, shop, feeds=2), _due(db, owner, shop, feeds=2)
    monkeypatch.setattr(feed_claims, "background_allowed", lambda _db, _ws: False)

    with _statements(engine) as seen:
        counts = asyncio.run(timer.run_tick(MOMENT, executor=r.FakeExecutor(), db_work=r.inline_work(db)))

    assert counts["paused"] == 4
    (lock,) = _feed_row_locks(seen)
    assert ORDERED_ACROSS in lock
    assert {row.status for key in (first, second) for row in r.rows(db, key).values()} == {"unavailable"}


def test_a_refresh_locks_the_dashboards_feed_rows_in_feed_key_order(db, owner, shop, engine):
    dashboard_id = _due(db, owner, shop, feeds=3)

    with _statements(engine) as seen:
        answer = refresh_dashboard(db, owner, dashboard_id)

    (lock,) = _feed_row_locks(seen)
    assert "ORDER BY dashboard_feed_values.feed_key" in lock
    assert answer["feeds"] == ["orders_0", "orders_1", "orders_2"]


def test_a_datasource_purge_locks_its_rows_in_one_query_in_the_order_a_save_takes_them(
        db, owner, shop, engine, monkeypatch):
    from services.dashboards.telemetry import datasources

    first, second = _due(db, owner, shop, feeds=2), _due(db, owner, shop)
    pairs = [(second, "orders_0"), (first, "orders_1"), (first, "orders_0")]
    monkeypatch.setattr(datasources, "_dependent_feeds", lambda *_a, **_k: ([], pairs))

    with _statements(engine) as seen:
        purged = datasources._purge_dependent_cache(db, owner.workspace_id, "any", MOMENT)

    assert purged == 3
    (lock,) = _feed_row_locks(seen)
    assert ORDERED_ACROSS in lock


def test_locked_rows_reads_only_the_callers_workspace(db, owner, shop):
    dashboard_id = _due(db, owner, shop)
    other_ws = h.workspace(db)

    assert list(locked_rows(db, owner.workspace_id, [(dashboard_id, "orders_0")])) == [(dashboard_id, "orders_0")]
    assert locked_rows(db, other_ws, [(dashboard_id, "orders_0")]) == {}
    assert locked_rows(db, owner.workspace_id, []) == {}


# --------------------------------------------------------------------------- every writer, one order

DASHBOARD_ROW, PAGE_ROWS, FEED_ROWS = 0, 1, 2
TABLES = (("FROM dashboard_feed_values", FEED_ROWS), ("FROM page_documents", PAGE_ROWS),
          ("FROM dashboards", DASHBOARD_ROW))


def _lock_order(seen):
    """The level of each kind of row a block locks, in the order it first locks it (a claim's ``SKIP LOCKED``,
    which waits on nobody, left out). A later lock on rows of a kind already locked is the same rows again, which
    the transaction holds and waits on nobody for: the audit log's capture locks a watched table's rows before a
    bulk delete of them (``core.workspaces.audit_capture``), after the delete itself has locked them."""
    levels = []
    for statement in seen:
        if ("FOR UPDATE" not in statement and "FOR NO KEY UPDATE" not in statement) or "SKIP LOCKED" in statement:
            continue
        level = next((level for table, level in TABLES if table in statement), None)
        if level is not None and level not in levels:
            levels.append(level)
    return levels


def _made(db, owner, shop, feeds=2):
    made = r.make(db, owner, {f"orders_{n}": r.orders_feed(*shop, every=EVERY) for n in range(feeds)})
    return r.dashboard_id_of(made)


def _another(shop):
    from tests import helpers_prd300_dashboards as d

    return d.document({"orders_9": r.orders_feed(*shop, every=EVERY, params={"limit": 2})})


def test_a_save_locks_the_dashboard_then_its_versions_then_its_feed_rows(db, owner, shop, engine):
    from services.dashboards.versions import save_dashboard_version

    dashboard_id = _made(db, owner, shop)

    with _statements(engine) as seen:
        save_dashboard_version(db, owner, dashboard_id, _another(shop))

    assert _lock_order(seen) == [DASHBOARD_ROW, PAGE_ROWS, FEED_ROWS]


def test_going_back_locks_in_the_same_order(db, owner, shop, engine):
    from services.dashboards.access import dashboard_key
    from services.dashboards.restore import restore_version
    from services.dashboards.versions import save_dashboard_version
    from services.page_documents import store

    dashboard_id = _made(db, owner, shop)
    first = store.history(db, dashboard_key(owner.workspace_id, dashboard_id))[0].id
    save_dashboard_version(db, owner, dashboard_id, _another(shop))
    db.commit()

    with _statements(engine) as seen:
        restore_version(db, owner, dashboard_id, first)

    assert _lock_order(seen) == [DASHBOARD_ROW, PAGE_ROWS, FEED_ROWS]


def test_a_delete_locks_the_dashboard_then_its_versions_then_its_feed_rows(db, owner, shop, engine):
    from services.dashboards.records import delete_dashboard

    dashboard_id = _made(db, owner, shop)

    with _statements(engine) as seen:
        delete_dashboard(db, owner, dashboard_id)

    assert _lock_order(seen) == [DASHBOARD_ROW, PAGE_ROWS, FEED_ROWS]


def test_a_refresh_locks_the_dashboard_then_its_feed_rows(db, owner, shop, engine):
    dashboard_id = _made(db, owner, shop)

    with _statements(engine) as seen:
        refresh_dashboard(db, owner, dashboard_id)

    assert _lock_order(seen) == [DASHBOARD_ROW, FEED_ROWS]


def test_a_claims_realignment_locks_the_dashboard_then_its_versions_then_its_feed_rows(db, owner, shop, engine):
    dashboard_id = _due(db, owner, shop)
    row = r.rows(db, dashboard_id)["orders_0"]
    row.definition_digest = "an older definition"
    db.commit()

    with _statements(engine) as seen:
        feed_claims.claim_due(db, MOMENT)

    assert _lock_order(seen) == [DASHBOARD_ROW, PAGE_ROWS, FEED_ROWS]


def test_a_pause_and_a_purge_lock_feed_rows_alone(db, owner, shop, engine, monkeypatch):
    from services.dashboards.telemetry import datasources

    dashboard_id = _due(db, owner, shop, feeds=2)
    monkeypatch.setattr(feed_claims, "background_allowed", lambda _db, _ws: False)
    monkeypatch.setattr(datasources, "_dependent_feeds", lambda *_a, **_k: ([], [(dashboard_id, "orders_1")]))

    with _statements(engine) as paused:
        asyncio.run(timer.run_tick(MOMENT, executor=r.FakeExecutor(), db_work=r.inline_work(db)))
    with _statements(engine) as purged:
        datasources._purge_dependent_cache(db, owner.workspace_id, "any", MOMENT)

    assert _lock_order(paused) == [FEED_ROWS] and _lock_order(purged) == [FEED_ROWS]


# --------------------------------------------------------------------------- two sessions at once


def _version(db, ws, dashboard_id, feeds, earlier=None):
    """A shown version of ``feeds`` (the one shown before it replaced) and its feed rows, as a save stores them."""
    from core.models.module_host import PAGE_REPLACED, PAGE_SHOWN
    from services.a2ui_pages.document import digest_of
    from services.dashboards.access import dashboard_key
    from services.dashboards.feed_rows import follow_shown
    from services.dashboards.feeds.definition import checked_feed
    from services.page_documents import store
    from tests import helpers_prd300_dashboards as d

    document = d.document(feeds)
    if earlier is not None:
        store.retire(db, earlier, PAGE_REPLACED, decided_by=None)
    store.add_row(db, dashboard_key(ws, dashboard_id), document=document, default_digest=digest_of(document),
                  status=PAGE_SHOWN, note=None, created_by=None)
    follow_shown(db, ws, dashboard_id, [checked_feed(key, definition) for key, definition in feeds.items()])


def test_a_realignment_waits_for_a_save_in_hand_and_keeps_the_rows_it_made(test_engine, monkeypatch):
    """Two connections, so the locks are what decide; the rows are committed, and removed after."""
    import threading
    import time
    import uuid

    from sqlalchemy import text
    from sqlalchemy.orm import Session

    from core.models.dashboards import Dashboard, DashboardFeedValue
    from services.dashboards.access import dashboard_key, dashboard_row
    from services.page_documents import store

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws, done = uuid.uuid4(), threading.Event()
    with Session(test_engine) as db:
        db.execute(text("INSERT INTO workspaces (id, name) VALUES (:w, 'prd300-lock-order')"), {"w": ws})
        dashboard = Dashboard(workspace_id=ws, title="Race", audience="managers")
        db.add(dashboard)
        db.flush()
        dashboard_id = dashboard.id
        _version(db, ws, dashboard_id, {"first": r.orders_feed("Shop", "SHOP_LIST_ORDERS")})
        db.commit()

    def realign():
        with Session(test_engine) as other:
            feed_realign.realign(other, ws, dashboard_id, MOMENT)
        done.set()

    try:
        with Session(test_engine) as saving:
            assert dashboard_row(saving, ws, dashboard_id, locked=True) is not None
            shown = store.locked_live_rows(saving, dashboard_key(ws, dashboard_id)).shown
            _version(saving, ws, dashboard_id, {"second": r.orders_feed("Shop", "SHOP_LIST_ORDERS")}, shown)
            thread = threading.Thread(target=realign)
            thread.start()
            time.sleep(0.5)
            waited = not done.is_set()
            saving.commit()
        thread.join(timeout=20)
        with Session(test_engine) as db:
            keys = {row.feed_key for row in db.query(DashboardFeedValue).filter_by(dashboard_id=dashboard_id)}
        assert waited and done.is_set()
        assert keys == {"second"}
    finally:
        with Session(test_engine) as db:
            db.execute(text("DELETE FROM page_documents WHERE workspace_id = :w"), {"w": ws})
            db.execute(text("DELETE FROM dashboards WHERE workspace_id = :w"), {"w": ws})
            db.execute(text("DELETE FROM workspaces WHERE id = :w"), {"w": ws})
            db.commit()
