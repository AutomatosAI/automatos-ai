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
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.models.dashboards import Dashboard, DashboardFeedValue
from core.models.workspaces import Workspace
from core.workspaces.models import WorkspaceMember
from services.a2ui_pages.catalogue import A2UI_VERSION, CATALOG_ID, DASHBOARD, FEEDS_EXTENSION
from services.a2ui_pages.document import checked_page, dashboard_surface_id
from services.dashboards.checks import checked_version
from services.dashboards.feed_run import STATUS_OK, FeedOutcome
from services.dashboards.telemetry.datasources import (
    NewDatasource,
    create_datasource,
    update_datasource,
)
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


def _seed_live_dashboard(db, ws, caller, *, audience="managers"):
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
    dash = Dashboard(workspace_id=ws, title="Live Ops", audience=audience, created_by=caller.user_id)
    db.add(dash)
    db.flush()
    checked = checked_version(db, ws, dash.id, _live_doc(dash.id, ds["id"]))
    store_version(db, caller, dash, checked, None)
    return ds, dash


def test_five_tab_fanout_single_fetch_and_zero_queries_after_grace(db):
    ws = h.workspace(db)
    caller = _caller(db, ws, "owner")
    _, dash = _seed_live_dashboard(db, ws, caller)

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

    for sub in subs:
        frame = sub.queue.get_nowait()
        assert frame.seq == 1
        assert frame.message["updateDataModel"]["path"] == "/feeds/err_logs"
        assert frame.message["updateDataModel"]["value"]["data"]["total"] == 1

    for sub in subs:
        hub.unsubscribe(sub, now_monotonic=100.0)
    assert dash.id in hub.active_viewer_dashboard_ids(now_monotonic=110.0)
    assert dash.id not in hub.active_viewer_dashboard_ids(now_monotonic=131.0)

    later = now + timedelta(seconds=60)
    claimed = claim_due_telemetry(db, later, hub.active_viewer_dashboard_ids(now_monotonic=131.0))
    assert claimed == ()

    fv = db.query(DashboardFeedValue).filter_by(dashboard_id=dash.id, feed_key="err_logs").one()
    fv.has_alert_rule = True
    db.flush()
    claimed_alert = claim_due_telemetry(db, later, set())
    assert len(claimed_alert) == 1 and claimed_alert[0].feed.key == "err_logs"


def test_last_event_id_ring_replay_backpressure_caps_and_zero_viewer_no_leak(monkeypatch):
    monkeypatch.setattr("services.dashboards.telemetry.stream_hub._redis_configured", lambda: False)
    monkeypatch.setattr(config, "DASHBOARD_SSE_MAX_PER_USER", 2)
    monkeypatch.setattr(config, "DASHBOARD_SSE_MAX_PER_WORKSPACE", 3)

    hub = DashboardStreamHub(grace_seconds=5.0)
    ws, dash = str(uuid4()), str(uuid4())

    # Publishing to a 0-viewer alerting dashboard never leaks an orphaned channel
    orphan = hub.publish_local(ws, str(uuid4()), {"version": "1.0", "updateDataModel": {"surfaceId": "s", "path": "/feeds/a", "value": {}}})
    assert orphan.seq == 0
    assert hub._channels == {}

    s1 = hub.subscribe(ws, dash, "u1")
    for seq in range(1, 13):
        hub.publish_local(ws, dash, {"version": "1.0", "updateDataModel": {"surfaceId": "s", "path": "/feeds/a", "value": seq}})
    assert s1.queue.qsize() == SUBSCRIBER_QUEUE_MAX
    drained = [s1.queue.get_nowait().seq for _ in range(SUBSCRIBER_QUEUE_MAX)]
    assert drained == list(range(5, 13))

    # Reconnect with Last-Event-ID=10 replays BOTH missed frames (11 and 12) in order
    s2 = hub.subscribe(ws, dash, "u1", last_event_id=10)
    assert [s2.queue.get_nowait().seq, s2.queue.get_nowait().seq] == [11, 12]

    with pytest.raises(StreamCapacityExceeded):
        hub.subscribe(ws, dash, "u1")
    hub.subscribe(ws, dash, "u2")
    with pytest.raises(StreamCapacityExceeded):
        hub.subscribe(ws, dash, "u3")


def test_real_db_live_revocation_soft_delete_demotion_audience_and_paused_workspace(db, monkeypatch):
    ws = h.workspace(db)
    owner = _caller(db, ws, "owner")
    member_user, member_id = h.member(db, ws, "admin")
    _, dash = _seed_live_dashboard(db, ws, owner, audience="workspace")
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")

    # Point SessionLocal in dashboard_stream at our savepoint session (no close)
    class _SessionProxy:
        def __getattr__(self, name):
            return getattr(db, name)

        def close(self):
            pass

    monkeypatch.setattr(stream_api, "SessionLocal", lambda: _SessionProxy())
    ctx = member_user

    # Initially allowed
    ws_id, dash_id, user_key = stream_api._check_viewer_access_sync(ctx, str(dash.id))
    assert ws_id == str(ws) and dash_id == str(dash.id) and user_key == str(member_id)

    # 1. Soft-deactivating WorkspaceMember (is_active=False) revokes access
    wm = db.query(WorkspaceMember).filter_by(workspace_id=ws, user_id=member_id).one()
    wm.is_active = False
    db.flush()
    with pytest.raises(PageProblem) as exc:
        stream_api._check_viewer_access_sync(ctx, str(dash.id))
    assert exc.value.status == NOT_FOUND

    # Reactivate as viewer; change dashboard audience to managers -> revoked
    wm.is_active = True
    wm.role = "viewer"
    dash.audience = "managers"
    db.flush()
    with pytest.raises(PageProblem):
        stream_api._check_viewer_access_sync(ctx, str(dash.id))

    # Restore audience=workspace, then pause workspace -> revoked
    dash.audience = "workspace"
    ws_row = db.query(Workspace).filter_by(id=ws).one()
    ws_row.paused_at = datetime.now(timezone.utc)
    db.flush()
    with pytest.raises(PageProblem):
        stream_api._check_viewer_access_sync(ctx, str(dash.id))

    # Unpause, then delete dashboard -> revoked
    ws_row.paused_at = None
    db.delete(dash)
    db.flush()
    with pytest.raises(PageProblem):
        stream_api._check_viewer_access_sync(ctx, str(dash.id))


def test_local_install_null_user_id_does_not_crash_on_sse_connect(db, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws = h.workspace(db)
    owner = _caller(db, ws, "owner")
    _, dash = _seed_live_dashboard(db, ws, owner, audience="workspace")

    class _SessionProxy:
        def __getattr__(self, name):
            return getattr(db, name)

        def close(self):
            pass

    monkeypatch.setattr(stream_api, "SessionLocal", lambda: _SessionProxy())
    local_user = SimpleNamespace(clerk_user_id="local-operator", system_role=None)
    ctx = RequestContext(workspace_id=ws, user=local_user, auth_type="anonymous")
    _, _, user_key = stream_api._check_viewer_access_sync(ctx, str(dash.id))
    assert user_key == "local-operator"


def test_ticker_isolates_failing_feed_and_discards_stale_outcome_after_datasource_patch(db):
    ws = h.workspace(db)
    caller = _caller(db, ws, "owner")
    ds, dash = _seed_live_dashboard(db, ws, caller)

    hub = DashboardStreamHub(grace_seconds=30.0)
    sub = hub.subscribe(ws, dash.id, "u1")

    async def db_work(fn, *args):
        return fn(db, *args)

    # 1. Datasource patched mid-flight (tenant_values changed) -> stale outcome discarded, 0 frames broadcast
    async def mutating_runner(feed, workspace_id, *, db_work, now=None, with_outline=False):
        update_datasource(db, caller, ds["id"], {"tenant_values": ["ws-beta"]})
        return FeedOutcome(STATUS_OK, {"rows": [{"message": "old-tenant-leak"}], "total": 1}, None, 5)

    now = datetime.now(timezone.utc) + timedelta(seconds=1)
    ran = asyncio.run(run_telemetry_tick(db_work=db_work, hub=hub, now=now, runner=mutating_runner))
    assert ran == 1
    assert sub.queue.empty()
    fv = db.query(DashboardFeedValue).filter_by(dashboard_id=dash.id, feed_key="err_logs").one()
    assert fv.data is None

    # 2. Unexpected exception in runner settles STATUS_FAILED without crashing the tick
    fv.next_run_at = now
    db.flush()

    async def crashing_runner(feed, workspace_id, *, db_work, now=None, with_outline=False):
        raise RuntimeError("boom encryption key")

    ran2 = asyncio.run(run_telemetry_tick(db_work=db_work, hub=hub, now=now + timedelta(seconds=1), runner=crashing_runner))
    assert ran2 == 1
    db.refresh(fv)
    assert fv.status == "failed"


def test_revoked_viewer_stream_emits_revoked_and_shutdown_closes_generator(monkeypatch):
    monkeypatch.setattr("services.dashboards.telemetry.stream_hub._redis_configured", lambda: False)
    hub = DashboardStreamHub(grace_seconds=5.0)
    ws, dash = str(uuid4()), str(uuid4())
    sub = hub.subscribe(ws, dash, "u1")

    class _FakeReq:
        async def is_disconnected(self):
            return False

    def revoked_checker(_ctx, _dash_id):
        raise PageProblem(NOT_FOUND, "Access revoked")

    async def run_revoked():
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
        return [chunk async for chunk in gen]

    chunks = asyncio.run(run_revoked())
    assert any("event: revoked" in c for c in chunks), chunks
    assert hub._user_counts == {}

    # Graceful shutdown sentinel terminates an active generator immediately
    sub2 = hub.subscribe(ws, dash, "u2")

    async def run_shutdown():
        gen = stream_api.dashboard_sse_generator(
            request=_FakeReq(),
            ctx=SimpleNamespace(workspace_id=ws),
            workspace_id=ws,
            dashboard_id=dash,
            sub=sub2,
            hub=hub,
            access_checker=lambda _c, _d: (ws, dash, "u2"),
            heartbeat_seconds=10.0,
            recheck_seconds=60.0,
        )
        first = await gen.__anext__()
        await hub.shutdown_all()
        rest = [chunk async for chunk in gen]
        return [first, *rest]

    shutdown_chunks = asyncio.run(run_shutdown())
    assert shutdown_chunks == [": connected\n\n"]


def test_stream_route_enforces_switch_no_key_and_retry_after_on_429(monkeypatch):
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

    # 429 includes Retry-After header
    ws_uuid, dash_id = uuid4(), str(uuid4())
    ws_id = str(ws_uuid)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=ws_uuid,
        user=SimpleNamespace(clerk_user_id="local-operator", system_role=None),
        auth_type="anonymous",
    )
    monkeypatch.setattr(stream_api, "_check_viewer_access_sync", lambda _c, _d: (ws_id, dash_id, "u1"))
    monkeypatch.setattr(config, "DASHBOARD_SSE_MAX_PER_USER", 1)
    monkeypatch.setattr("services.dashboards.telemetry.stream_hub._redis_configured", lambda: False)
    hub = DashboardStreamHub(grace_seconds=5.0)
    hub.subscribe(ws_id, dash_id, "u1")
    monkeypatch.setattr(stream_api, "get_dashboard_stream_hub", lambda: hub)

    resp = client.get(f"/api/dashboards/{dash_id}/stream")
    assert resp.status_code == 429
    assert resp.headers.get("retry-after") == stream_api.RETRY_AFTER_429_SECONDS


def test_table_log_presentation_passes_a2ui_checked_page():
    dash_id = uuid4()
    page = checked_page(_live_doc(dash_id, uuid4()), kind=DASHBOARD, surface_id=dashboard_surface_id(dash_id), where="doc")
    tbl = next(c for c in page.document["createSurface"]["components"] if c["id"] == "logs_tbl")
    assert tbl["presentation"] == "log"


def test_stream_route_releases_request_db_session_before_streaming(monkeypatch):
    """F105 regression: request-scoped get_db opened by MEMBERS must close before StreamingResponse."""
    from core.database.database import get_db

    closed = {"count": 0}

    class _TrackedSession:
        def close(self):
            closed["count"] += 1

    app = FastAPI()
    app.include_router(stream_api.router)
    ws_uuid, dash_id = uuid4(), str(uuid4())
    ws_id = str(ws_uuid)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", True)
    monkeypatch.setattr("services.dashboards.telemetry.stream_hub._redis_configured", lambda: False)
    app.dependency_overrides[get_db] = lambda: _TrackedSession()
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=ws_uuid,
        user=SimpleNamespace(clerk_user_id="local-operator", system_role=None),
        auth_type="anonymous",
    )
    monkeypatch.setattr(stream_api, "_check_viewer_access_sync", lambda _c, _d: (ws_id, dash_id, "u1"))
    hub = DashboardStreamHub(grace_seconds=5.0)
    monkeypatch.setattr(stream_api, "get_dashboard_stream_hub", lambda: hub)

    async def _one_chunk_gen(**kwargs):
        assert closed["count"] == 1
        yield ": connected\n\n"
        hub.unsubscribe(kwargs["sub"])

    monkeypatch.setattr(stream_api, "dashboard_sse_generator", _one_chunk_gen)
    client = TestClient(app)
    resp = client.get(f"/api/dashboards/{dash_id}/stream")
    assert resp.status_code == 200
    assert closed["count"] == 1


def test_pubsub_redis_client_omits_socket_timeout_and_guards_finally_identity(monkeypatch):
    from core.redis import connection as redis_conn
    from services.dashboards.telemetry import stream_hub as sh

    captured = {}
    monkeypatch.setattr(sh, "_redis_target", lambda: redis_conn.RedisTarget(host="127.0.0.1", port=6379))

    def _fake_new_async(target, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(redis_conn, "new_async_client", _fake_new_async)
    sh._new_async_pubsub_redis()
    assert "socket_timeout" not in captured
    assert captured["socket_connect_timeout"] == 2.0
    assert captured["socket_keepalive"] is True
    assert captured["health_check_interval"] == 30

    # Identity-guarded finally must not delete a replacement subscriber task on rapid resubscribe.
    async def _run():
        hub = DashboardStreamHub(grace_seconds=5.0)
        key = ("ws1", "dash1")
        ev1 = asyncio.Event()
        ev2 = asyncio.Event()
        release = asyncio.Event()

        async def _slow_consume(ws, dash, ready, on_ready):
            try:
                await asyncio.sleep(10)
            finally:
                await release.wait()

        monkeypatch.setattr(hub, "_consume_pubsub_once", _slow_consume)
        hub._channels[key] = sh._DashboardChannel(workspace_id="ws1", dashboard_id="dash1")
        sub = sh._Subscriber("u1", "ws1", "dash1", asyncio.Queue(maxsize=8))
        hub._channels[key].subscribers.add(sub)
        t1 = asyncio.create_task(hub._redis_listener(key, ev1))
        hub._redis_ready[key] = ev1
        hub._redis_tasks[key] = t1
        await asyncio.sleep(0)

        # Rapid unsubscribe + resubscribe replaces entries while t1 is still cleaning up
        t1.cancel()
        t2 = asyncio.create_task(asyncio.sleep(10))
        hub._redis_ready[key] = ev2
        hub._redis_tasks[key] = t2
        release.set()
        await asyncio.gather(t1, return_exceptions=True)

        assert hub._redis_ready.get(key) is ev2
        assert hub._redis_tasks.get(key) is t2
        t2.cancel()
        await asyncio.gather(t2, return_exceptions=True)

    asyncio.run(_run())
