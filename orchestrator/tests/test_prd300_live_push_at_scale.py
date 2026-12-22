"""PRD-300 dashboards review, package 4: live (telemetry) feeds and their push at scale.

* Each live feed runs within ``DASHBOARD_LIVE_FEED_DEADLINE_SECONDS``: a slow datasource's run has failed with a
  plain sentence (and counts a failure), and the feeds that answered are pushed to viewers as each settles, before
  the slow one ends.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``); the runner is a fake, so no
datasource is called.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from config import config
from core.models.dashboards import Dashboard, DashboardFeedValue
from services.a2ui_pages.catalogue import A2UI_VERSION, CATALOG_ID, FEEDS_EXTENSION
from services.a2ui_pages.document import dashboard_surface_id
from services.dashboards.checks import checked_version
from services.dashboards.feed_run import STATUS_OK, FeedOutcome
from services.dashboards.telemetry import ticker
from services.dashboards.telemetry.datasources import NewDatasource, create_datasource
from services.dashboards.telemetry.stream_hub import DashboardStreamHub
from services.dashboards.versions import store_version
from services.module_host.module_pages import PageCaller
from tests import helpers_prd288_w1_modules as h

SLOW, FAST = "a_slow", "b_fast"
ROWS = {"rows": [], "total": 0}


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", True)
    monkeypatch.setattr("services.dashboards.telemetry.stream_hub._redis_configured", lambda: False)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


def _table(key):
    return {"id": f"{key}_tbl", "component": "Table", "label": key,
            "columns": [{"key": "timestamp", "label": "Time"}, {"key": "message", "label": "Message"}],
            "rows": {"@path": f"/feeds/{key}/data/rows"}, "feed": key, "presentation": "log"}


def _live_doc(dash_id, conn_id, keys):
    feeds = {key: {"source": {"kind": "datasource", "connection_id": str(conn_id), "engine": "loki",
                              "query": '{app="api"}'},
                   "shape": {"kind": "table"}, "every": 10} for key in keys}
    return {"version": A2UI_VERSION, "createSurface": {
        "surfaceId": dashboard_surface_id(dash_id), "catalogId": CATALOG_ID,
        "components": [{"id": "root", "component": "Stack", "children": [f"{key}_tbl" for key in keys]},
                       *(_table(key) for key in keys)],
        "metadata": {"extensions": {FEEDS_EXTENSION: feeds}}}}


def live_dashboard(db, keys=(SLOW, FAST)):
    """A shown dashboard in a new workspace with one Loki table feed for each of ``keys``: (workspace, dashboard,
    its owner as a caller, the datasource's view)."""
    ws = h.workspace(db)
    caller = PageCaller(workspace_id=ws, user_id=h.member(db, ws, "owner")[1], role="owner")
    ds = create_datasource(db, caller, NewDatasource(name="Loki Live", engine="loki", base_url="http://127.0.0.1:3100",
                                                     tenant_label="workspace", tenant_values=["ws-alpha"]))
    dash = Dashboard(workspace_id=ws, title="Live Ops", audience="workspace", created_by=caller.user_id)
    db.add(dash)
    db.flush()
    store_version(db, caller, dash, checked_version(db, ws, dash.id, _live_doc(dash.id, ds["id"], keys)), None)
    db.commit()
    return ws, dash, caller, ds


def inline(db):
    async def work(fn, *args):
        answer = fn(db, *args)
        db.commit()
        return answer
    return work


def _row(db, dash, key):
    db.expire_all()
    return db.query(DashboardFeedValue).filter_by(dashboard_id=dash.id, feed_key=key).one()


def test_a_slow_live_feed_fails_at_its_deadline_and_the_others_are_pushed_first(db, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_LIVE_FEED_DEADLINE_SECONDS", 0.2)
    _ws, dash, _caller, _ds = live_dashboard(db)
    hub = DashboardStreamHub(grace_seconds=30.0)
    sub = hub.subscribe(dash.workspace_id, dash.id, "viewer")

    async def runner(feed, workspace_id, *, db_work, now=None, with_outline=False):
        if feed.key == SLOW:
            await asyncio.sleep(5)
        return FeedOutcome(STATUS_OK, ROWS, None, 3)

    now = datetime.now(timezone.utc) + timedelta(seconds=1)
    ran = asyncio.run(ticker.run_telemetry_tick(db_work=inline(db), hub=hub, now=now, runner=runner,
                                                active_dashboards={dash.id}))

    assert ran == 2
    frames = [sub.queue.get_nowait().message["updateDataModel"]["path"] for _ in range(sub.queue.qsize())]
    assert frames == [f"/feeds/{FAST}", f"/feeds/{SLOW}"]
    slow = _row(db, dash, SLOW)
    assert (slow.status, slow.failures) == ("failed", 1)
    assert slow.error == ticker.LIVE_TIMED_OUT.format(seconds="0.2")
    assert _row(db, dash, FAST).status == "ok"
