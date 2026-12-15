"""PRD-308 Wave 2: fast telemetry ticker, viewer-gated SSE fan-out, revocation, and compact log Table."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import dashboard_stream as stream_api
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.models.dashboards import Dashboard, DashboardFeedValue
from services.a2ui_pages.catalogue import A2UI_VERSION, CATALOG_ID, DASHBOARD, FEEDS_EXTENSION
from services.a2ui_pages.document import checked_page, dashboard_surface_id
from services.dashboards.checks import checked_version
from services.dashboards.feed_run import STATUS_OK, FeedOutcome
from services.dashboards.telemetry.datasources import NewDatasource, create_datasource
from services.dashboards.telemetry.stream_hub import (
    SUBSCRIBER_QUEUE_MAX,
    DashboardStreamHub,
    StreamCapacityExceeded,
)
from services.dashboards.telemetry.ticker import claim_due_telemetry, run_telemetry_tick
from services.dashboards.versions import store_version
from services.module_host.module_pages import NOT_FOUND, PageCaller, PageProblem
from tests import helpers_prd288_w1_modules as h


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", True)
    monkeypatch.setattr("services.dashboards.telemetry.stream_hub._redis_configured", lambda: False)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


def _caller(db, ws, role="owner"):
    _, user_id = h.member(db, ws, role)
    return PageCaller(workspace_id=ws, user_id=user_id, role=role)


def _live_doc(dash_id, conn_id):
    return {
        "version": A2UI_VERSION,
        "createSurface": {
            "surfaceId": dashboard_surface_id(dash_id),
            "catalogId": CATALOG_ID,
            "components": [
                {"id": "root", "component": "Stack", "children": ["logs_tbl"]},
                {
                    "id": "logs_tbl",
                    "component": "Table",
                    "label": "Live Error Logs",
                    "columns": [
                        {"key": "timestamp", "label": "Time"},
                        {"key": "level", "label": "Level"},
                        {"key": "message", "label": "Message"},
                    ],
                    "rows": {"@path": "/feeds/err_logs/data/rows"},
                    "feed": "err_logs",
                    "presentation": "log",
                },
            ],
            "metadata": {
                "extensions": {
                    FEEDS_EXTENSION: {
                        "err_logs": {
                            "source": {
                                "kind": "datasource",
                                "connection_id": str(conn_id),
                                "engine": "loki",
                                "query": '{app="api"}',
                            },
                            "shape": {"kind": "table"},
                            "every": 10,
                        }
                    }
                }
            },
        },
    }


def test_five_tab_fanout_single_fetch_and_zero_queries_after_grace(db, monkeypatch):
    ws = h.workspace(db)
    caller = _caller(db, ws, "owner")
    ds = create_datasource(
        db,
        caller,
        NewDatasource(
            name="Loki Live",
            engine="loki",
            base_url="http://127.0.0.1:3100",
            tenant_label="workspace",
            tenant_values=["ws-alpha"],
        ),
    )
    dash = Dashboard(workspace_id=ws, title="Live Ops", audience="managers", created_by=caller.user_id)
    db.add(dash)
    db.flush()
    checked = checked_version(db, ws, dash.id, _live_doc(dash.id, ds["id"]))
    store_version(db, caller, dash, checked, None)

    hub = DashboardStreamHub(grace_seconds=30.0)
    subs = [hub.subscribe(ws, dash.id, f"user-{i}") for i in range(5)]

    upstream_calls = 0

    async def fake_runner(feed, workspace_id, *, db_work, now=None, with_outline=False):
        nonlocal upstream_calls
        upstream_calls += 1
        return FeedOutcome(
            STATUS_OK,
            {"rows": [{"timestamp": "2026-12-15T00:00:00Z", "level": "error", "message": "boom"}], "total": 1},
            None,
            12,
        )

    async def db_work(fn, *args):
        return fn(db, *args)

    now = datetime.now(timezone.utc) + timedelta(seconds=1)
    ran = asyncio.run(run_telemetry_tick(db_work=db_work, hub=hub, now=now, runner=fake_runner))
    assert ran == 1
    assert upstream_calls == 1

    # All 5 tabs received the exact same A2UI updateDataModel frame for /feeds/err_logs
    for sub in subs:
        frame = sub.queue.get_nowait()
        assert frame.seq == 1
        assert frame.message["updateDataModel"]["path"] == "/feeds/err_logs"
        assert frame.message["updateDataModel"]["value"]["data"]["total"] == 1

    # Disconnect all 5 tabs at t=100; still active during grace (t=110), 0 active post-grace (t=131)
    for sub in subs:
        hub.unsubscribe(sub, now_monotonic=100.0)
    assert dash.id in hub.active_viewer_dashboard_ids(now_monotonic=110.0)
    assert dash.id not in hub.active_viewer_dashboard_ids(now_monotonic=131.0)

    # Post-grace tick claims 0 rows and makes 0 upstream calls
    later = now + timedelta(seconds=60)
    claimed = claim_due_telemetry(db, later, hub.active_viewer_dashboard_ids(now_monotonic=131.0))
    assert claimed == ()

    # With has_alert_rule=True, ticker STILL claims the feed even at 0 viewers
    fv = db.query(DashboardFeedValue).filter_by(dashboard_id=dash.id, feed_key="err_logs").one()
    fv.has_alert_rule = True
    db.flush()
    claimed_alert = claim_due_telemetry(db, later, set())
    assert len(claimed_alert) == 1 and claimed_alert[0].feed.key == "err_logs"


def test_last_event_id_replay_backpressure_and_capacity_caps(monkeypatch):
    monkeypatch.setattr("services.dashboards.telemetry.stream_hub._redis_configured", lambda: False)
    monkeypatch.setattr(config, "DASHBOARD_SSE_MAX_PER_USER", 2)
    monkeypatch.setattr(config, "DASHBOARD_SSE_MAX_PER_WORKSPACE", 3)

    hub = DashboardStreamHub(grace_seconds=5.0)
    ws, dash = str(uuid4()), str(uuid4())
    s1 = hub.subscribe(ws, dash, "u1")

    # Publish 12 frames -> queue maxsize=8 drops oldest, retains frames 5..12
    for seq in range(1, 13):
        hub.publish_local(ws, dash, {"version": "1.0", "updateDataModel": {"surfaceId": "s", "path": "/feeds/a", "value": seq}})
    assert s1.queue.qsize() == SUBSCRIBER_QUEUE_MAX
    drained = [s1.queue.get_nowait().seq for _ in range(SUBSCRIBER_QUEUE_MAX)]
    assert drained == list(range(5, 13))

    # Reconnect with Last-Event-ID=10 immediately replays latest frame (seq=12)
    s2 = hub.subscribe(ws, dash, "u1", last_event_id=10)
    replayed = s2.queue.get_nowait()
    assert replayed.seq == 12

    # 3rd connection for u1 hits per-user cap (2)
    with pytest.raises(StreamCapacityExceeded):
        hub.subscribe(ws, dash, "u1")

    # u2 takes 3rd workspace slot; u3 hits per-workspace cap (3)
    hub.subscribe(ws, dash, "u2")
    with pytest.raises(StreamCapacityExceeded):
        hub.subscribe(ws, dash, "u3")


def test_revoked_viewer_stream_emits_revoked_and_closes(monkeypatch):
    monkeypatch.setattr("services.dashboards.telemetry.stream_hub._redis_configured", lambda: False)
    hub = DashboardStreamHub(grace_seconds=5.0)
    ws, dash = str(uuid4()), str(uuid4())
    sub = hub.subscribe(ws, dash, "u1")

    class _FakeReq:
        async def is_disconnected(self):
            return False

    def revoked_checker(_ctx, _dash_id):
        raise PageProblem(NOT_FOUND, "Access revoked")

    async def run():
        gen = stream_api.dashboard_sse_generator(
            request=_FakeReq(),
            ctx=SimpleNamespace(workspace_id=ws),
            workspace_id=ws,
            dashboard_id=dash,
            sub=sub,
            hub=hub,
            access_checker=revoked_checker,
            heartbeat_seconds=0.05,
            recheck_seconds=0.02,
        )
        chunks = []
        async for chunk in gen:
            chunks.append(chunk)
            if "event: revoked" in chunk or len(chunks) > 5:
                break
        return chunks

    chunks = asyncio.run(run())
    assert any("event: revoked" in c for c in chunks), chunks
    # Unsubscribed cleanly in finally
    assert hub._user_counts == {}


def test_stream_route_enforces_switch_and_no_key(monkeypatch):
    app = FastAPI()
    app.include_router(stream_api.router)
    client = TestClient(app)

    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", False)
    assert client.get(f"/api/dashboards/{uuid4()}/stream").status_code == 404

    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", True)
    app.dependency_overrides[get_request_context_hybrid] = lambda: SimpleNamespace(
        workspace_id=uuid4(), role="owner", auth_type="sdk_key"
    )
    assert client.get(f"/api/dashboards/{uuid4()}/stream").status_code == 403


def test_table_log_presentation_passes_a2ui_checked_page():
    dash_id = uuid4()
    page = checked_page(_live_doc(dash_id, uuid4()), kind=DASHBOARD, surface_id=dashboard_surface_id(dash_id), where="doc")
    tbl = next(c for c in page.document["createSurface"]["components"] if c["id"] == "logs_tbl")
    assert tbl["presentation"] == "log"
