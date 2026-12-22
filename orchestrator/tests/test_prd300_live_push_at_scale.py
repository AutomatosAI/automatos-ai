"""PRD-300 dashboards review, package 4: live (telemetry) feeds and their push at scale.

* Each live feed runs within ``DASHBOARD_LIVE_FEED_DEADLINE_SECONDS``: a slow datasource's run has failed with a
  plain sentence (and counts a failure), and the feeds that answered are pushed to viewers as each settles, before
  the slow one ends.
* A datasource switched off or deleted pushes its feeds' cleared state to open tabs (``purge_push``): one frame
  per feed, no data, the purge's state and sentence.
* A stream starts with a snapshot of every live feed's stored state, sent with no ``id``, and a stop signal ends
  the worker's open streams before it reaches the server's own handler.
* With several workers (``WEB_CONCURRENCY``) and no Redis, the stream is refused with 503 and a sentence, boot
  says so in the log, and a read of the dashboard's figures keeps it viewed on that worker for a while.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``); the runner is a fake, so no
datasource is called.
"""
from __future__ import annotations

import asyncio
import logging
import signal
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import config as config_module
from api import dashboard_stream as stream_api
from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.models.dashboards import Dashboard, DashboardFeedValue
from services.a2ui_pages.catalogue import A2UI_VERSION, CATALOG_ID, FEEDS_EXTENSION
from services.a2ui_pages.document import dashboard_surface_id
from services.dashboards.checks import checked_version
from services.dashboards.feed_run import STATUS_OK, FeedOutcome
from services.dashboards.telemetry import stream_hub, stream_snapshot, ticker
from services.dashboards.telemetry.datasources import (
    DISABLED_FEED_MSG, REMOVED_FEED_MSG, NewDatasource, create_datasource, delete_datasource, update_datasource,
)
from services.dashboards.telemetry.purge_push import publish_purge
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


def test_a_live_claim_holds_its_row_while_its_run_may_still_go_and_a_good_run_is_due_its_interval_after(db):
    _ws, dash, _caller, _ds = live_dashboard(db, keys=(FAST,))
    now = datetime.now(timezone.utc) + timedelta(seconds=1)
    lease = ticker.telemetry_lease_seconds(10)

    (item,) = ticker.claim_due_telemetry(db, now, {dash.id})

    assert _row(db, dash, FAST).next_run_at == now + timedelta(seconds=lease) and lease > 10
    assert ticker.claim_due_telemetry(db, now + timedelta(seconds=10), {dash.id}) == ()  # still running: not again
    settled, _transition = ticker._settle_if_current(db, item, FeedOutcome(STATUS_OK, ROWS, None, 3), now, None)
    assert settled and _row(db, dash, FAST).next_run_at == now + timedelta(seconds=10)


# --------------------------------------------------------------------------- several workers and no Redis


@pytest.mark.parametrize("raw, workers", [("4", 4), ("1", 1), ("0", 1), ("auto", 1), ("", 1), (None, 1)])
def test_the_worker_count_is_read_as_a_whole_number_of_at_least_one(monkeypatch, raw, workers):
    if raw is None:
        monkeypatch.delenv("WEB_CONCURRENCY", raising=False)
    else:
        monkeypatch.setenv("WEB_CONCURRENCY", raw)
    assert config_module._worker_count() == workers


@pytest.mark.parametrize("workers, redis, refused", [(4, False, True), (1, False, False), (4, True, False)])
def test_live_streaming_is_refused_only_with_several_workers_and_no_redis(monkeypatch, workers, redis, refused):
    monkeypatch.setattr(config, "WEB_CONCURRENCY", workers)
    monkeypatch.setattr(stream_hub, "_redis_configured", lambda: redis)
    assert stream_hub.live_push_refused() is refused


def test_a_refused_stream_answers_503_with_its_sentence_and_boot_logs_it(monkeypatch, caplog):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", True)
    monkeypatch.setattr(config, "WEB_CONCURRENCY", 4)
    monkeypatch.setattr(stream_hub, "_redis_configured", lambda: False)
    app = FastAPI()
    app.include_router(stream_api.router)
    ws_uuid, dash_id = uuid4(), str(uuid4())
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=ws_uuid, user=SimpleNamespace(clerk_user_id="local-operator", system_role=None),
        auth_type="anonymous")

    def never(_ctx, _dash):
        raise AssertionError("a refused stream checks nothing further")

    monkeypatch.setattr(stream_api, "_check_viewer_access_sync", never)

    answer = TestClient(app).get(f"/api/dashboards/{dash_id}/stream")

    assert answer.status_code == 503
    assert answer.json()["detail"] == stream_hub.LIVE_PUSH_REFUSED.format(workers=4)
    with caplog.at_level(logging.WARNING, logger=ticker.logger.name):
        assert ticker.warn_if_live_push_refused() is True
    assert "Set REDIS_URL, or run one worker" in caplog.text


def test_a_read_of_the_figures_keeps_a_dashboard_viewed_for_a_while():
    hub = DashboardStreamHub(grace_seconds=30.0)
    ws, dash = uuid4(), uuid4()

    hub.note_polled(ws, dash, now_monotonic=100.0)

    assert dash in hub.active_viewer_dashboard_ids(now_monotonic=100.0 + stream_hub.POLLED_VIEW_SECONDS - 1)
    assert dash not in hub.active_viewer_dashboard_ids(now_monotonic=100.0 + stream_hub.POLLED_VIEW_SECONDS + 1)


# --------------------------------------------------------------------------- a purge is pushed


def _seen(db, dash, keys):
    """A viewer of ``dash`` whose feeds of ``keys`` showed figures: its hub and subscriber."""
    for key in keys:
        row = _row(db, dash, key)
        row.status, row.data = "ok", {"rows": [{"message": "old"}], "total": 1}
    db.commit()
    hub = DashboardStreamHub(grace_seconds=30.0)
    return hub, hub.subscribe(dash.workspace_id, dash.id, "viewer")


def _pushed(sub):
    return {frame.message["updateDataModel"]["path"]: frame.message["updateDataModel"]["value"]
            for frame in (sub.queue.get_nowait() for _ in range(sub.queue.qsize()))}


def test_switching_a_datasource_off_pushes_its_feeds_cleared_state(db):
    ws, dash, caller, ds = live_dashboard(db)
    hub, sub = _seen(db, dash, (SLOW, FAST))
    update_datasource(db, caller, ds["id"], {"is_enabled": False})
    db.commit()

    assert asyncio.run(publish_purge(ws, ds["id"], db_work=inline(db), hub=hub)) is True

    pushed = _pushed(sub)
    assert set(pushed) == {f"/feeds/{SLOW}", f"/feeds/{FAST}"}
    for state in pushed.values():
        assert (state["status"], state["data"]) == ("unavailable", None)
        assert state["error"] == DISABLED_FEED_MSG.format(name="Loki Live")


def test_deleting_a_datasource_pushes_its_feeds_as_not_connected(db):
    ws, dash, caller, ds = live_dashboard(db, keys=(FAST,))
    hub, sub = _seen(db, dash, (FAST,))
    delete_datasource(db, caller, ds["id"], force=True)
    db.commit()

    asyncio.run(publish_purge(ws, ds["id"], db_work=inline(db), hub=hub))

    state = _pushed(sub)[f"/feeds/{FAST}"]
    assert (state["status"], state["data"], state["error"]) == ("not_connected", None, REMOVED_FEED_MSG)


# --------------------------------------------------------------------------- a snapshot first, an end on a stop


def test_a_stream_starts_with_a_snapshot_of_every_live_feeds_stored_state(db):
    ws, dash, _caller, _ds = live_dashboard(db)
    _seen(db, dash, (FAST,))

    message = stream_snapshot.snapshot_message(db, ws, dash.id, datetime.now(timezone.utc))
    frame = stream_snapshot.snapshot_sse(message)

    update = message["updateDataModel"]
    assert (update["path"], set(update["value"])) == ("/feeds", {SLOW, FAST})
    assert update["value"][FAST]["status"] == "ok" and update["value"][SLOW]["status"] == "pending"
    assert frame.startswith("event: updateDataModel\ndata: ") and "\nid:" not in frame and not frame.startswith("id:")
    assert stream_snapshot.snapshot_message(db, ws, uuid4(), datetime.now(timezone.utc)) is None


class _OpenRequest:
    async def is_disconnected(self):
        return False


def test_the_snapshot_is_sent_right_after_the_first_line_and_ending_the_streams_ends_it():
    hub = DashboardStreamHub(grace_seconds=5.0)
    ws, dash = str(uuid4()), str(uuid4())
    sub = hub.subscribe(ws, dash, "viewer")

    async def stream():
        gen = stream_api.dashboard_sse_generator(
            request=_OpenRequest(), ctx=SimpleNamespace(workspace_id=ws), workspace_id=ws, dashboard_id=dash, sub=sub,
            hub=hub, access_checker=lambda _c, _d: (ws, dash, "viewer"), heartbeat_seconds=10.0,
            recheck_seconds=60.0, snapshot="event: updateDataModel\ndata: {}\n\n")
        first, second = await gen.__anext__(), await gen.__anext__()
        hub.end_streams()
        return [first, second, *[chunk async for chunk in gen]]

    assert asyncio.run(stream()) == [": connected\n\n", "event: updateDataModel\ndata: {}\n\n"]
    assert hub._user_counts == {}


def test_a_stop_signal_ends_the_streams_then_reaches_the_servers_own_handler():
    kept = {signum: signal.getsignal(signum) for signum in stream_snapshot.DRAIN_SIGNALS}
    seen, drained = [], []
    try:
        signal.signal(signal.SIGTERM, lambda signum, _frame: seen.append(signum))

        async def stop():
            assert stream_snapshot.install_stream_drain(lambda: drained.append(True), asyncio.get_running_loop())
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            await asyncio.sleep(0)

        asyncio.run(stop())
    finally:
        for signum, handler in kept.items():
            signal.signal(signum, handler)

    assert drained == [True] and seen == [signal.SIGTERM]
