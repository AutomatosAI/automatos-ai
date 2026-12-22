"""PRD-308 Wave 3: feed threshold state machine, anti-flap, outage safety, delete auto-resolve, workspace alerts API & dedupe index."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from api import workspace_alerts as ws_alerts_api
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import BoardTask
from core.models.dashboards import Dashboard, DashboardFeedValue
from core.monitoring.automatos_alerts import upsert_workspace_alert
from modules.tools.discovery.handlers_monitoring import get_alerts as monitoring_get_alerts
from services.a2ui_pages.catalogue import A2UI_VERSION, CATALOG_ID, FEEDS_EXTENSION
from services.a2ui_pages.document import dashboard_surface_id
from services.dashboards.checks import checked_version
from services.dashboards.feed_rows import follow_shown
from services.dashboards.feed_run import STATUS_OK, FeedOutcome
from services.dashboards.feeds.definition import checked_feed
from services.dashboards.feeds.errors import FeedRefused
from services.dashboards.feeds.problem import STATUS_FAILED, STATUS_NOT_CONNECTED, STATUS_UNAVAILABLE
from services.dashboards.records import delete_dashboard
from services.dashboards.telemetry.datasources import (
    NewDatasource,
    create_datasource,
    delete_datasource,
    update_datasource,
)
from services.dashboards.telemetry.threshold_alerts import (
    ALERT_STATUS_FIRING,
    ALERT_STATUS_OK,
    ALERT_STATUS_PENDING,
    ALERT_STATUS_RESOLVED,
    evaluate_threshold_tick,
    extract_observed_value,
    fingerprint_for,
)
from services.dashboards.telemetry.ticker import run_telemetry_tick
from services.dashboards.versions import store_version
from services.module_host.module_pages import PageCaller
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


def _alert_doc(dash_id, conn_id, *, with_alert=True, for_seconds=60, cooldown_seconds=300, resolve_ticks=2):
    feed_def = {
        "source": {
            "kind": "datasource",
            "connection_id": str(conn_id),
            "engine": "prometheus",
            "query": 'rate(http_requests_total{status=~"5.."}[5m])',
        },
        "shape": {"kind": "value"},
        "every": 10,
        "thresholds": {"warn": 0.05, "critical": 0.1},
    }
    if with_alert:
        feed_def["alert"] = {
            "op": "gt",
            "value": 0.1,
            "for_seconds": for_seconds,
            "cooldown_seconds": cooldown_seconds,
            "resolve_ticks": resolve_ticks,
            "severity": "critical",
            "on_fire": "notify",
        }
    return {
        "version": A2UI_VERSION,
        "createSurface": {
            "surfaceId": dashboard_surface_id(dash_id),
            "catalogId": CATALOG_ID,
            "components": [
                {"id": "root", "component": "Stack", "children": ["err_stat"]},
                {
                    "id": "err_stat",
                    "component": "Stat",
                    "label": "5xx Error Rate",
                    "value": {"@path": "/feeds/err_rate/data/value"},
                    "feed": "err_rate",
                },
            ],
            "metadata": {"extensions": {FEEDS_EXTENSION: {"err_rate": feed_def}}},
        },
    }


def _seed_alert_dashboard(db, ws, caller, **kwargs):
    ds = create_datasource(
        db,
        caller,
        NewDatasource(
            name=f"Prom-{uuid4().hex[:6]}",
            engine="prometheus",
            base_url="http://127.0.0.1:9090",
            tenant_label="workspace",
            tenant_values=["ws-alpha"],
        ),
    )
    dash = Dashboard(workspace_id=ws, title="SLO Watch", audience="managers", created_by=caller.user_id)
    db.add(dash)
    db.flush()
    checked = checked_version(db, ws, dash.id, _alert_doc(dash.id, ds["id"], **kwargs))
    store_version(db, caller, dash, checked, None)
    fv = db.query(DashboardFeedValue).filter_by(dashboard_id=dash.id, feed_key="err_rate").one()
    return ds, dash, checked.feeds[0], fv


def _alert_rows(db, ws_id, fp=None):
    if fp:
        return db.execute(
            text("SELECT id, status, starts_at, resolved_at FROM infrastructure_alerts WHERE workspace_id = CAST(:ws AS uuid) AND fingerprint = :fp"),
            {"ws": str(ws_id), "fp": fp},
        ).fetchall()
    return db.execute(
        text("SELECT id, status, starts_at, resolved_at FROM infrastructure_alerts WHERE workspace_id = CAST(:ws AS uuid)"),
        {"ws": str(ws_id)},
    ).fetchall()


def test_feed_definition_validates_thresholds_and_alert_and_rejects_non_datasource():
    conn_id = str(uuid4())
    feed = checked_feed(
        "err_rate",
        {
            "source": {"kind": "datasource", "connection_id": conn_id, "engine": "prometheus", "query": "up"},
            "shape": {"kind": "value"},
            "every": 60,
            "thresholds": {"warn": 1, "critical": 5},
            "alert": {"op": "gt", "value": 5, "for_seconds": 30, "severity": "critical"},
        },
    )
    assert feed.thresholds == {"warn": 1.0, "critical": 5.0}
    assert feed.alert["op"] == "gt" and feed.alert["resolve_ticks"] == 2 and feed.alert["token_budget_cap"] == 25_000

    with pytest.raises(FeedRefused):
        checked_feed(
            "orders",
            {
                "source": {"kind": "automatos", "read": "board.stats"},
                "shape": {"kind": "value", "value": "count"},
                "alert": {"op": "gt", "value": 1, "for_seconds": 10},
            },
        )


def test_anti_flap_fire_outage_safety_resolve_single_row_and_cooldown(db):
    ws = h.workspace(db)
    caller = _caller(db, ws, "owner")
    _, dash, feed, fv = _seed_alert_dashboard(db, ws, caller, for_seconds=60, cooldown_seconds=300, resolve_ticks=2)
    assert fv.has_alert_rule is True
    fp = fingerprint_for(ws, dash.id, "err_rate", "gt", 0.1)
    t0 = datetime(2026, 12, 15, 0, 0, 0, tzinfo=timezone.utc)

    # 1. Flap: brief breach at t=0 (< 60s), then clean at t=30 -> back to ok, 0 rows written
    assert evaluate_threshold_tick(db, row=fv, feed=feed, outcome=FeedOutcome(STATUS_OK, {"value": 0.2}, None, 5), now=t0) is None
    assert fv.alert_status == ALERT_STATUS_PENDING
    assert evaluate_threshold_tick(db, row=fv, feed=feed, outcome=FeedOutcome(STATUS_OK, {"value": 0.01}, None, 5), now=t0 + timedelta(seconds=30)) is None
    assert fv.alert_status == ALERT_STATUS_OK
    assert _alert_rows(db, ws, fp) == []

    # 2. Outage while ok/pending never fires
    assert evaluate_threshold_tick(db, row=fv, feed=feed, outcome=FeedOutcome(STATUS_OK, {"value": 0.25}, None, 5), now=t0 + timedelta(seconds=40)) is None
    assert fv.alert_status == ALERT_STATUS_PENDING
    assert evaluate_threshold_tick(db, row=fv, feed=feed, outcome=FeedOutcome(STATUS_FAILED, None, "timeout", 5), now=t0 + timedelta(seconds=120)) is None
    assert fv.alert_status == ALERT_STATUS_PENDING
    assert _alert_rows(db, ws, fp) == []

    # 3. Sustained breach >= 60s fires ONCE at t=130
    fired_at = t0 + timedelta(seconds=130)
    tr = evaluate_threshold_tick(db, row=fv, feed=feed, outcome=FeedOutcome(STATUS_OK, {"value": 0.3}, None, 5), now=fired_at)
    assert tr is not None and tr.kind == "fired"
    assert fv.alert_status == ALERT_STATUS_FIRING
    assert fv.alert_active_fired_at == fired_at
    assert fv.alert_cooldown_until == fired_at + timedelta(seconds=300)
    rows = _alert_rows(db, ws, fp)
    assert len(rows) == 1 and rows[0].status == "firing"

    # 4. Outage while firing NEVER increments alert_clean_ticks or resolves
    assert evaluate_threshold_tick(db, row=fv, feed=feed, outcome=FeedOutcome(STATUS_UNAVAILABLE, None, "down", 5), now=fired_at + timedelta(seconds=10)) is None
    assert evaluate_threshold_tick(db, row=fv, feed=feed, outcome=FeedOutcome(STATUS_NOT_CONNECTED, None, "gone", 5), now=fired_at + timedelta(seconds=20)) is None
    assert fv.alert_status == ALERT_STATUS_FIRING and fv.alert_clean_ticks == 0

    # 5. Two consecutive clean ticks resolve the EXACT single row (COUNT(*) == 1)
    assert evaluate_threshold_tick(db, row=fv, feed=feed, outcome=FeedOutcome(STATUS_OK, {"value": 0.02}, None, 5), now=fired_at + timedelta(seconds=30)) is None
    assert fv.alert_status == ALERT_STATUS_FIRING and fv.alert_clean_ticks == 1
    res = evaluate_threshold_tick(db, row=fv, feed=feed, outcome=FeedOutcome(STATUS_OK, {"value": 0.02}, None, 5), now=fired_at + timedelta(seconds=40))
    assert res is not None and res.kind == "resolved"
    assert fv.alert_status == ALERT_STATUS_RESOLVED
    assert fv.alert_active_fired_at is None  # cleared on resolve
    assert fv.alert_cooldown_until == fired_at + timedelta(seconds=300)  # independent cooldown preserved!
    rows_after = _alert_rows(db, ws, fp)
    assert len(rows_after) == 1 and rows_after[0].status == "resolved" and rows_after[0].resolved_at is not None

    # 6. Re-breach inside cooldown does NOT re-fire
    assert evaluate_threshold_tick(db, row=fv, feed=feed, outcome=FeedOutcome(STATUS_OK, {"value": 0.5}, None, 5), now=fired_at + timedelta(seconds=100)) is None
    assert fv.alert_status == ALERT_STATUS_RESOLVED


def test_delete_rule_dashboard_and_force_delete_datasource_resolve_firing_alerts(db):
    ws = h.workspace(db)
    caller = _caller(db, ws, "owner")
    now = datetime(2026, 12, 15, 1, 0, 0, tzinfo=timezone.utc)

    # A. Removing alert rule via follow_shown resolves the firing alert
    ds1, dash1, feed1, fv1 = _seed_alert_dashboard(db, ws, caller, for_seconds=0)
    tr1 = evaluate_threshold_tick(db, row=fv1, feed=feed1, outcome=FeedOutcome(STATUS_OK, {"value": 0.5}, None, 5), now=now)
    assert tr1 is not None and tr1.kind == "fired"
    checked_no_alert = checked_version(db, ws, dash1.id, _alert_doc(dash1.id, ds1["id"], with_alert=False))
    follow_shown(db, ws, dash1.id, checked_no_alert.feeds, now + timedelta(seconds=10))
    r1 = _alert_rows(db, ws, tr1.rule.fingerprint)
    assert len(r1) == 1 and r1[0].status == "resolved"

    # B. Deleting dashboard while firing resolves the alert
    _, dash2, feed2, fv2 = _seed_alert_dashboard(db, ws, caller, for_seconds=0)
    tr2 = evaluate_threshold_tick(db, row=fv2, feed=feed2, outcome=FeedOutcome(STATUS_OK, {"value": 0.5}, None, 5), now=now)
    assert tr2 is not None and tr2.kind == "fired"
    delete_dashboard(db, caller, dash2.id)
    r2 = _alert_rows(db, ws, tr2.rule.fingerprint)
    assert len(r2) == 1 and r2[0].status == "resolved"

    # C. Force-deleting datasource while firing resolves the alert
    ds3, _, feed3, fv3 = _seed_alert_dashboard(db, ws, caller, for_seconds=0)
    tr3 = evaluate_threshold_tick(db, row=fv3, feed=feed3, outcome=FeedOutcome(STATUS_OK, {"value": 0.5}, None, 5), now=now)
    assert tr3 is not None and tr3.kind == "fired"
    delete_datasource(db, caller, ds3["id"], force=True)
    r3 = _alert_rows(db, ws, tr3.rule.fingerprint)
    assert len(r3) == 1 and r3[0].status == "resolved"


def test_workspace_alerts_endpoint_and_monitoring_tool_isolate_workspaces_and_platform(db, monkeypatch):
    ws_a = h.workspace(db)
    ws_b = h.workspace(db)
    admin_ctx_a, _ = h.member(db, ws_a, "admin")
    viewer_ctx_a, _ = h.member(db, ws_a, "viewer")
    now = datetime.now(timezone.utc)

    upsert_workspace_alert(db, workspace_id=ws_a, fingerprint="fp-a-1", alertname="high_5xx_a", severity="critical", status="firing", starts_at=now)
    upsert_workspace_alert(db, workspace_id=ws_b, fingerprint="fp-b-1", alertname="high_5xx_b", severity="critical", status="firing", starts_at=now)
    # Platform alert (workspace_id IS NULL) must remain super-admin only
    db.execute(
        text(
            "INSERT INTO infrastructure_alerts (workspace_id, fingerprint, alertname, severity, status, starts_at) "
            "VALUES (NULL, 'fp-plat-1', 'platform_node_down', 'critical', 'firing', :now)"
        ),
        {"now": now},
    )
    db.flush()

    # Monitoring tool handler: strictly scoped to ws_a, valid interval bind param, no agent_response crash
    tool_res = asyncio.run(monitoring_get_alerts(db, ws_a, {"hours": 24, "status": "firing"}))
    assert tool_res["success"] is True
    assert [a["alert"] for a in tool_res["alerts"]] == ["high_5xx_a"]

    # Workspace alerts HTTP endpoint: workspace:manage + NO_KEY + strict workspace scoping
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    app = FastAPI()
    app.include_router(ws_alerts_api.router)
    app.dependency_overrides[get_db] = lambda: db
    client = TestClient(app)

    # Server key refused (403)
    app.dependency_overrides[get_request_context_hybrid] = lambda: SimpleNamespace(workspace_id=ws_a, auth_type="sdk_key", user=admin_ctx_a.user)
    assert client.get("/api/workspaces/current/alerts").status_code == 403

    # Viewer refused (403, needs workspace:manage)
    app.dependency_overrides[get_request_context_hybrid] = lambda: viewer_ctx_a
    assert client.get("/api/workspaces/current/alerts").status_code == 403

    # Admin sees ONLY ws_a alerts (0 foreign, 0 platform)
    app.dependency_overrides[get_request_context_hybrid] = lambda: admin_ctx_a
    resp = client.get("/api/workspaces/current/alerts")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 1
    assert body["alerts"][0]["alertname"] == "high_5xx_a"


def test_open_alert_fingerprint_partial_unique_index_dedupes_open_tasks_and_allows_after_done(db):
    ws = h.workspace(db)
    t1 = BoardTask(workspace_id=ws, title="Investigate 5xx", status="inbox", source_type="alert", source_id="fp-dedupe-1")
    db.add(t1)
    db.flush()

    # Second open task with same workspace_id + source_id hits uq_board_tasks_open_alert_fingerprint
    with pytest.raises(IntegrityError):
        with db.begin_nested():
            db.add(BoardTask(workspace_id=ws, title="Dup", status="in_progress", source_type="alert", source_id="fp-dedupe-1"))
            db.flush()

    # Once prior task is done, a fresh alert task with same fingerprint succeeds
    t1.status = "done"
    db.flush()
    t2 = BoardTask(workspace_id=ws, title="Re-fired", status="inbox", source_type="alert", source_id="fp-dedupe-1")
    db.add(t2)
    db.flush()
    assert t2.id != t1.id


def test_ticker_evaluates_thresholds_end_to_end_and_broadcasts_alert_status(db):
    from services.dashboards.telemetry.stream_hub import DashboardStreamHub

    ws = h.workspace(db)
    caller = _caller(db, ws, "owner")
    _, dash, _, fv = _seed_alert_dashboard(db, ws, caller, for_seconds=0)
    hub = DashboardStreamHub(grace_seconds=30.0)
    sub = hub.subscribe(ws, dash.id, "u1")

    async def spike_runner(feed, workspace_id, *, db_work, now=None, with_outline=False):
        return FeedOutcome(STATUS_OK, {"value": 0.42}, None, 7)

    async def db_work(fn, *args):
        return fn(db, *args)

    now = datetime.now(timezone.utc) + timedelta(seconds=1)
    ran = asyncio.run(run_telemetry_tick(db_work=db_work, hub=hub, now=now, runner=spike_runner))
    assert ran == 1
    frame = sub.queue.get_nowait()
    val = frame.message["updateDataModel"]["value"]
    assert val["alert_status"] == "firing"
    assert val["thresholds"] == {"warn": 0.05, "critical": 0.1}
    assert val["alert_op"] == "gt"
    assert val["alert_severity"] == "critical"


def test_pass1_regressions_multiseries_post_cooldown_refire_scope_change_and_input_validation(db, monkeypatch):
    ws = h.workspace(db)
    caller = _caller(db, ws, "owner")
    now = datetime(2026, 12, 15, 2, 0, 0, tzinfo=timezone.utc)

    # 1. Multi-series observation picks worst-case series for both gt and lt rules
    multi = {
        "series": [
            {"label": "svc-healthy", "points": [{"x": "t0", "y": 0.01}]},
            {"label": "svc-hot", "points": [{"x": "t0", "y": 0.75}]},
        ]
    }
    assert extract_observed_value(multi, op="gt") == 0.75
    assert extract_observed_value(multi, op="lt") == 0.01

    # 2. Table shape rejects alert rules
    with pytest.raises(FeedRefused):
        checked_feed(
            "logs",
            {
                "source": {"kind": "datasource", "connection_id": str(uuid4()), "engine": "loki", "query": '{app="api"}'},
                "shape": {"kind": "table"},
                "every": 60,
                "alert": {"op": "gt", "value": 1, "for_seconds": 0},
            },
        )

    # 3. Post-cooldown re-fire creates a second distinct row (COUNT(*) == 2)
    ds, dash, feed, fv = _seed_alert_dashboard(db, ws, caller, for_seconds=0, cooldown_seconds=60, resolve_ticks=1)
    tr1 = evaluate_threshold_tick(db, row=fv, feed=feed, outcome=FeedOutcome(STATUS_OK, {"value": 0.5}, None, 5), now=now)
    assert tr1 is not None and tr1.kind == "fired"
    res1 = evaluate_threshold_tick(db, row=fv, feed=feed, outcome=FeedOutcome(STATUS_OK, {"value": 0.01}, None, 5), now=now + timedelta(seconds=10))
    assert res1 is not None and res1.kind == "resolved"
    tr2 = evaluate_threshold_tick(db, row=fv, feed=feed, outcome=FeedOutcome(STATUS_OK, {"value": 0.6}, None, 5), now=now + timedelta(seconds=70))
    assert tr2 is not None and tr2.kind == "fired"
    assert len(_alert_rows(db, ws, tr1.rule.fingerprint)) == 2

    # 4. Datasource scope_changed on enabled datasource resolves firing alert and clears state
    update_datasource(db, caller, ds["id"], {"tenant_values": ["ws-beta"]})
    db.refresh(fv)
    assert fv.alert_status is None and fv.alert_cooldown_until is None
    rows = _alert_rows(db, ws, tr1.rule.fingerprint)
    assert all(r.status == "resolved" for r in rows)

    # 5. Naive starts_at normalized to UTC and malformed hours in handlers_monitoring safely clamped
    naive_ts = datetime(2026, 12, 15, 3, 0, 0)
    upsert_workspace_alert(db, workspace_id=ws, fingerprint="fp-naive", alertname="a", severity="warn", status="firing", starts_at=naive_ts)
    upsert_workspace_alert(db, workspace_id=ws, fingerprint="fp-naive", alertname="a", severity="warn", status="resolved", starts_at=naive_ts.replace(tzinfo=timezone.utc))
    assert len(_alert_rows(db, ws, "fp-naive")) == 1

    res_str = asyncio.run(monitoring_get_alerts(db, ws, {"hours": "24"}))
    assert res_str["success"] is True
    res_neg = asyncio.run(monitoring_get_alerts(db, ws, {"hours": -10}))
    assert res_neg["success"] is True
    res_none = asyncio.run(monitoring_get_alerts(db, ws, {"hours": None}))
    assert res_none["success"] is True

    # 6. Invalid status/severity filter on GET /api/workspaces/current/alerts returns 422
    admin_ctx, _ = h.member(db, ws, "admin")
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    app = FastAPI()
    app.include_router(ws_alerts_api.router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: admin_ctx
    client = TestClient(app)
    assert client.get("/api/workspaces/current/alerts?status=bogus").status_code == 422
    assert client.get("/api/workspaces/current/alerts?severity=bogus").status_code == 422
