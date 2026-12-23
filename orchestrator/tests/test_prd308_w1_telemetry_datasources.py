"""PRD-308 Wave 1: workspace telemetry datasources, query enforcer, egress, and feed partitioning."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import dashboard_datasources as ds_api
from api import dashboards as dashboards_api
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.dashboards import Dashboard, DashboardFeedValue
from core.security.outbound_allow import (
    ALLOWABLE_PRIVATE_PURPOSES,
    OUTBOUND_PURPOSES,
    parse_outbound_private_allow,
)
from services.a2ui_pages.catalogue import A2UI_VERSION, CATALOG_ID, DASHBOARD, FEEDS_EXTENSION
from services.a2ui_pages.document import checked_page, dashboard_surface_id
from services.dashboards.checks import checked_version
from services.dashboards.feed_claims import claim_due
from services.dashboards.feeds.definition import KIND_DATASOURCE, KIND_TOOL, checked_feed
from services.dashboards.feeds.sources import list_sources
from services.dashboards.telemetry.adapters import (
    DatasourceTarget,
    clamp_query_bounds,
    datasource_shape_outline,
    describe_datasource_metadata_async,
)
from services.dashboards.telemetry.datasources import (
    DatasourceInUseError,
    NewDatasource,
    create_datasource,
    datasource_feed_problem,
    delete_datasource,
    list_datasources,
    load_datasource_target,
    update_datasource,
)
from services.dashboards.telemetry.http_client import (
    TelemetryHttpError,
    TelemetryResponseTooLarge,
    TelemetryUrlRefused,
    build_auth_headers,
    resolve_telemetry_target,
    telemetry_get_json_async,
)
from services.dashboards.telemetry.label_enforcer import (
    QueryScopeRefused,
    enforce_logql_tenant,
    enforce_promql_tenant,
    register_ast_hook,
    tenant_matcher_expr,
)
from services.module_host.module_pages import PageCaller, PageProblem
from services.dashboards.versions import store_version
from tests import helpers_prd288_w1_modules as h


# ---------------------------------------------------------------------------
# 1. Adversarial PromQL & LogQL Tenant Label Enforcer (>= 25 bypass cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        'http_requests_total{workspace="ws-beta"}',
        'http_requests_total{workspace!="ws-alpha"}',
        'http_requests_total{workspace=~".*"}',
        'http_requests_total{workspace!~"ws-alpha"}',
        'http_requests_total{service="api", workspace="ws-beta"}',
        'sum(rate(http_requests_total{workspace="ws-beta"}[5m]))',
        'http_requests_total + http_errors_total{workspace="ws-beta"}',
        'label_replace(http_requests_total, "workspace", "ws-beta", "", "")',
        'label_join(http_requests_total, "workspace", ",", "service")',
        'absent(http_requests_total)',
        'absent_over_time(http_requests_total[5m])',
        'http_requests_total @ 1700000000',
        'http_requests_total @ start()',
        'http_requests_total # comment bypass {workspace="ws-beta"}',
        '1 + 1',
        'vector(1)',
        '',
        '   ',
        'http_requests_total{service="api"',
        'http_requests_total{service="unclosed}',
        'http_requests_total; drop table users',
        'http_requests_total{123="bad"}',
        'info(http_requests_total)',
        'count_values("workspace", http_requests_total)',
        'count_values by (job) ("workspace", up)',
        r'count_values("\x77orkspace", up)',
        r'count_values("\u0077orkspace", up)',
        r'count_values("\167orkspace", up)',
        'up + α',
    ],
)
def test_promql_adversarial_bypasses_refused(query: str):
    with pytest.raises(QueryScopeRefused):
        enforce_promql_tenant(query, "workspace", ["ws-alpha"])


def test_promql_keyword_named_bare_metrics_are_scoped():
    # P0-2 & Pass 2 P0-A: PromQL keywords in bare metric positions MUST receive tenant matchers!
    for expr, expected in [
        ("sum(count) or up", 'count{workspace="ws-alpha"}'),
        ("rate(count[5m]) + avg", 'count{workspace="ws-alpha"}[5m]'),
        ("group + up", 'group{workspace="ws-alpha"}'),
        ("offset - 1 + up", 'offset{workspace="ws-alpha"}'),
        ("sum(offset - 0) + up", 'offset{workspace="ws-alpha"}'),
        ("up and offset - 0", 'offset{workspace="ws-alpha"}'),
        ("up > bool and + 1", 'bool{workspace="ws-alpha"}'),
        ("up > bool (and + 1)", 'and{workspace="ws-alpha"}'),
        ("up and on() or + 0", 'or{workspace="ws-alpha"}'),
        ("up and and + 0", 'and{workspace="ws-alpha"}'),
        ("up + ignoring(job) group_left and + 0", 'and{workspace="ws-alpha"}'),
        ("up == bool", 'bool{workspace="ws-alpha"}'),
        ("up > bool", 'bool{workspace="ws-alpha"}'),
        ("up == bool * 1", 'bool{workspace="ws-alpha"}'),
        ("up + on() group_left() group_left", 'group_left{workspace="ws-alpha"}'),
        ("up + on() group_left() group_right", 'group_right{workspace="ws-alpha"}'),
    ]:
        out = enforce_promql_tenant(expr, "workspace", ["ws-alpha"])
        assert expected in out, f"{expr} -> {out}"

    # Genuine offset duration stays a modifier
    valid_off = enforce_promql_tenant("http_requests_total offset 5m", "workspace", ["ws-alpha"])
    assert valid_off == 'http_requests_total{workspace="ws-alpha"} offset 5m'
    valid_neg_off = enforce_promql_tenant("http_requests_total offset -5m", "workspace", ["ws-alpha"])
    assert valid_neg_off == 'http_requests_total{workspace="ws-alpha"} offset -5m'
    # Postfix by/without terminates aggregation operand so following or/and/unless stays an operator
    postfix_or = enforce_promql_tenant("sum(rate(http_requests_total[5m])) by (service) or vector(0)", "workspace", ["ws-alpha"])
    assert postfix_or == 'sum(rate(http_requests_total{workspace="ws-alpha"}[5m])) by (service) or vector(0)'
    postfix_unless = enforce_promql_tenant("sum(http_requests_total) without (instance) unless maintenance", "workspace", ["ws-alpha"])
    assert postfix_unless == 'sum(http_requests_total{workspace="ws-alpha"}) without (instance) unless maintenance{workspace="ws-alpha"}'


@pytest.mark.parametrize(
    "query",
    [
        '{workspace="ws-beta"}',
        '{app="api", workspace!="ws-alpha"}',
        '{workspace=~".*"} |= "error"',
        '{app="api"} | label_format workspace="ws-beta"',
        '{app="api"} | label_format and="x", workspace="ws-beta"',
        '{app="api"} | drop workspace',
        '{app="api"} | drop and, workspace',
        '{app="api"} | drop or, workspace',
        '{app="api"} | keep app',
        '{app="api"} | keep app, workspace=""',
        '{app="api"} | keep app, workspace!="ws-alpha"',
        'sum(rate({app="api"} | keep app [5m])) by (workspace)',
        'rate({app="api"} | keep app [5m]) + on(workspace) rate({app="web"}[5m])',
        'absent_over_time({app="api"}[5m])',
        'label_replace(rate({app="api"}[5m]), "workspace", "ws-beta", "", "")',
        'count_values by (app) ("workspace", count_over_time({app="api"}[5m]))',
        r'count_values("\x77orkspace", count_over_time({app="api"}[5m]))',
        '{app="api"} | regexp "(?P<workspace>.*)"',
        '{app="api"} | regexp "(?<workspace>.*)"',
        '{app="api"} | regexp `(?<workspace>.*)`',
        r'{app="api"} | regexp "(?P<\x77orkspace>.*)"',
        r'{app="api"} | regexp "(?<\x77orkspace>.*)"',
        r'{app="api"} | regexp "(?P<\u0077orkspace>.*)"',
        '{app="api"} | pattern "<workspace> <_>"',
        r'{app="api"} | pattern "<\x77orkspace> <_>"',
        '{app="api"} | unpack',
        '{app="api"} | json workspace',
        '{app="api"} | json workspace="other"',
        '{app="api"} | json and="a", workspace="ws-beta"',
        '{app="api"} | logfmt workspace="other"',
        '{app="api"} | logfmt --strict workspace="ws-beta"',
        '{app="api"} | logfmt --keep-empty workspace="ws-beta"',
        '{app="api"} # comment',
        '{app="api"} @ 1700000000',
        '1 + 1',
        '',
        '{app="api"',
    ],
)
def test_logql_adversarial_bypasses_refused(query: str):
    with pytest.raises(QueryScopeRefused):
        enforce_logql_tenant(query, "workspace", ["ws-alpha"])


def test_promql_valid_rewrites_single_and_multi_tenant_values():
    single = enforce_promql_tenant(
        'sum by (service) (rate(http_requests_total{service="api"}[2m:10s])) / on (service) http_total',
        "namespace",
        ["app-a"],
    )
    assert 'namespace="app-a"' in single
    assert 'http_total{namespace="app-a"}' in single
    assert '[2m:10s]' in single

    multi = enforce_promql_tenant("up", "namespace", ["ns.one", "ns-two"])
    assert multi == 'up{namespace=~"^(ns\\\\.one|ns\\\\-two)$"}'
    assert tenant_matcher_expr("namespace", ["ns-one"]) == 'namespace="ns-one"'


def test_logql_valid_rewrites_and_keep_preserving_tenant():
    rewritten = enforce_logql_tenant('{app="api"} |= "ERROR" | json | keep app, namespace', "namespace", ["prod-a", "prod-b"])
    assert 'app="api",namespace=~"^(prod\\\\-a|prod\\\\-b)$"' in rewritten


def test_pluggable_enterprise_ast_hook():
    calls = []

    def fake_hook(engine, query, label, values):
        calls.append((engine, query, label, values))
        return f"hooked:{query}"

    register_ast_hook(fake_hook)
    try:
        assert enforce_promql_tenant("up", "namespace", ["app-1"]) == "hooked:up"
        assert enforce_logql_tenant('{app="web"}', "namespace", ["app-1"]) == 'hooked:{app="web"}'
        assert len(calls) == 2
    finally:
        register_ast_hook(None)


# ---------------------------------------------------------------------------
# 2. Outbound Purpose, Edition Policy (PRD-277), Size Cap & Redirect Rejection
# ---------------------------------------------------------------------------


def test_telemetry_purpose_registered_in_outbound_allow():
    assert "telemetry" in OUTBOUND_PURPOSES
    assert "telemetry" in ALLOWABLE_PRIVATE_PURPOSES
    entries = parse_outbound_private_allow("telemetry=10.0.1.50:8080", allow_private=True)
    assert len(entries) == 1 and entries[0].purpose == "telemetry"
    with pytest.raises(ValueError):
        parse_outbound_private_allow("telemetry=10.0.1.50:8080", allow_private=False)


def test_edition_http_and_ssrf_policy(monkeypatch):
    # SaaS: unconditionally refuses http:// and loopback/private IPs
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    with pytest.raises(TelemetryUrlRefused):
        resolve_telemetry_target("http://prom.example.com:9090")
    with pytest.raises(TelemetryUrlRefused):
        resolve_telemetry_target("https://127.0.0.1:9090")
    with pytest.raises(TelemetryUrlRefused):
        resolve_telemetry_target("https://169.254.169.254/latest/meta-data")

    # Enterprise: http:// refused unless exact telemetry=host:port in OUTBOUND_PRIVATE_ALLOW
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "OUTBOUND_PRIVATE_ALLOW", "")
    with pytest.raises(TelemetryUrlRefused):
        resolve_telemetry_target("http://10.0.1.50:8080")
    monkeypatch.setattr(config, "OUTBOUND_PRIVATE_ALLOW", "telemetry=10.0.1.50:8080")
    target = resolve_telemetry_target("http://10.0.1.50:8080")
    assert target.ok and target.ip == "10.0.1.50" and target.port == 8080
    # Wrong purpose ("partner") must NOT authorize telemetry http://
    monkeypatch.setattr(config, "OUTBOUND_PRIVATE_ALLOW", "partner=10.0.1.50:8080")
    with pytest.raises(TelemetryUrlRefused):
        resolve_telemetry_target("http://10.0.1.50:8080")

    # Local single-operator: allows loopback http://, still blocks cloud IMDS
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    local_target = resolve_telemetry_target("http://127.0.0.1:9090")
    assert local_target.ok and local_target.ip == "127.0.0.1"
    with pytest.raises(TelemetryUrlRefused):
        resolve_telemetry_target("http://169.254.169.254/")
    with pytest.raises(TelemetryUrlRefused):
        resolve_telemetry_target("http://metadata.google.internal/")
    # P0-1: query strings, fragments, params, and path traversal in base_url refused
    for bad_url in (
        "http://127.0.0.1:9090/api/v1/query?query=up#",
        "http://127.0.0.1:9090?foo=bar",
        "http://127.0.0.1:9090#frag",
        "http://127.0.0.1:9090/a/../b",
        "http://127.0.0.1:9090/%2e%2e/secret",
        "http://@127.0.0.1:9090",
        "http://127.0.0.1:0",
        "http://[2002:a9fe:a9fe::]:9090",
        "http://[64:ff9b::169.254.169.254]:9090",
        "http://0.0.0.0:9090",
    ):
        with pytest.raises(TelemetryUrlRefused):
            resolve_telemetry_target(bad_url)


def test_header_auth_blocks_security_headers_and_loki_uses_series_metadata(monkeypatch):
    # P1-1: auth_mode="header" cannot override Host, Accept-Encoding, or X-Automatos-Workspace-Id
    for bad in (
        "Host: evil.internal",
        "Accept-Encoding: gzip",
        "X-Automatos-Workspace-Id: other",
        "X-Good: val\r\nX-Injected: 1",
    ):
        with pytest.raises(TelemetryHttpError):
            build_auth_headers("header", bad)

    # P1-3: Loki metadata uses strictly scoped /loki/api/v1/series (works on Loki 2.x and 3.x)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    seen = []

    async def fake_get(base_url, path, params, **kwargs):
        seen.append((path, list(params)))
        return {"status": "success", "data": [{"app": "api", "level": "error", "workspace": "ws-alpha"}]}

    monkeypatch.setattr("services.dashboards.telemetry.adapters.telemetry_get_json_async", fake_get)
    loki = DatasourceTarget(
        connection_id=str(uuid4()),
        workspace_id=str(uuid4()),
        name="Loki",
        engine="loki",
        base_url="http://127.0.0.1:3100",
        auth_mode="none",
        credential=None,
        tenant_label="workspace",
        tenant_values=("ws-alpha",),
    )
    outline = asyncio.run(describe_datasource_metadata_async(loki))
    assert seen[0][0] == "/loki/api/v1/series"
    assert ("match[]", '{workspace="ws-alpha"}') in seen[0][1]
    assert outline["label_keys"] == ["app", "level", "workspace"]
    assert outline["values_hidden"] is True
    assert "api" not in str(outline) and "error" not in str(outline)


class _FakeStreamResp:
    def __init__(self, status_code: int, chunks: list[bytes], headers: dict | None = None):
        self.status_code = status_code
        self._chunks = chunks
        self.headers = httpx.Headers(headers or {})

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def aiter_bytes(self):
        for chunk in self._chunks:
            yield chunk


class _FakeStreamClient:
    def __init__(self, resp):
        self._resp = resp

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def build_request(self, method, url, **kwargs):
        return httpx.Request(method, url, headers=kwargs.get("headers"), extensions=kwargs.get("extensions"))

    def stream(self, *args, **kwargs):
        return self._resp


def test_response_size_cap_and_redirect_refused(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    oversized = _FakeStreamResp(200, [b"a" * 600, b"b" * 600])
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: _FakeStreamClient(oversized))
    with pytest.raises(TelemetryResponseTooLarge):
        asyncio.run(telemetry_get_json_async("http://127.0.0.1:9090", "/api/v1/query", [], max_bytes=1024))

    redir = _FakeStreamResp(302, [b""])
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: _FakeStreamClient(redir))
    with pytest.raises(TelemetryHttpError, match="redirect"):
        asyncio.run(telemetry_get_json_async("http://127.0.0.1:9090", "/api/v1/query", []))


def test_query_bounds_and_auth_headers():
    rng, step, lim = clamp_query_bounds(range_seconds=9999999, step_seconds=1, limit=9999)
    assert rng == 604800
    assert step >= 604800 // 300
    assert lim == 200
    hdrs = build_auth_headers("proxy_token", "tok-123", workspace_id="ws-1")
    assert hdrs["Authorization"] == "Bearer tok-123"
    assert hdrs["X-Automatos-Workspace-Id"] == "ws-1"
    assert datasource_shape_outline("value") == {"value": "number"}
    assert datasource_shape_outline("table") == {
        "rows": {"list": 1, "first": {"metric": "text", "label": "text", "value": "number"}},
        "total": "number",
    }
    assert datasource_shape_outline("table", is_log=True) == {
        "rows": {"list": 1, "first": {"timestamp": "text", "level": "text", "app": "text", "message": "text"}},
        "total": "number",
    }


def test_metadata_discovery_preserves_up_beyond_200_metric_cap(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    many_metrics = [f"go_gc_metric_{i:03d}" for i in range(250)] + ["up", "process_resident_memory_bytes"]

    async def fake_get(base_url, path, params, **kwargs):
        if path == "/api/v1/label/__name__/values":
            return {"status": "success", "data": many_metrics}
        if path == "/api/v1/labels":
            return {"status": "success", "data": ["__name__", "job", "namespace"]}
        raise AssertionError(f"Unexpected path called: {path}")

    monkeypatch.setattr("services.dashboards.telemetry.adapters.telemetry_get_json_async", fake_get)
    target = DatasourceTarget(
        connection_id=str(uuid4()),
        workspace_id=str(uuid4()),
        name="Local Prom",
        engine="prometheus",
        base_url="http://127.0.0.1:9090",
        auth_mode="none",
        credential=None,
        tenant_label="namespace",
        tenant_values=("local-demo",),
    )
    outline = asyncio.run(describe_datasource_metadata_async(target))
    assert len(outline["metric_names"]) == 200
    assert "up" in outline["metric_names"]
    assert "process_resident_memory_bytes" in outline["metric_names"]
    assert outline["metric_names"] == sorted(outline["metric_names"])


def test_metadata_discovery_never_calls_unscoped_prometheus_metadata(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    seen_calls = []

    async def fake_get(base_url, path, params, **kwargs):
        seen_calls.append((path, list(params)))
        if path == "/api/v1/label/__name__/values":
            return {"status": "success", "data": ["http_requests_total", "up"]}
        if path == "/api/v1/labels":
            return {"status": "success", "data": ["__name__", "service", "workspace"]}
        raise AssertionError(f"Unexpected path called: {path}")

    monkeypatch.setattr("services.dashboards.telemetry.adapters.telemetry_get_json_async", fake_get)
    target = DatasourceTarget(
        connection_id=str(uuid4()),
        workspace_id=str(uuid4()),
        name="Local Prom",
        engine="prometheus",
        base_url="http://127.0.0.1:9090",
        auth_mode="none",
        credential=None,
        tenant_label="workspace",
        tenant_values=("ws-alpha",),
    )
    outline = asyncio.run(describe_datasource_metadata_async(target))
    assert outline["values_hidden"] is True
    assert outline["metric_names"] == ["http_requests_total", "up"]
    assert outline["label_keys"] == ["service", "workspace"]
    assert all("/api/v1/metadata" not in path for path, _ in seen_calls)
    assert all(("match[]", '{workspace="ws-alpha"}') in params for _, params in seen_calls)


# ---------------------------------------------------------------------------
# 3. DB CRUD, Step-Up/NO_KEY/Feature Flag, Cache Purge, 409/Force, Partitioning
# ---------------------------------------------------------------------------


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", True)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


def _caller(db, ws, role="owner"):
    _, user_id = h.member(db, ws, role)
    return PageCaller(workspace_id=ws, user_id=user_id, role=role)


def _sample_doc(dash_id, conn_id, query='http_requests_total{service="api"}'):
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
                    "label": "Requests",
                    "value": {"@path": "/feeds/req_rate/data/value"},
                },
            ],
            "metadata": {
                "extensions": {
                    FEEDS_EXTENSION: {
                        "req_rate": {
                            "source": {
                                "kind": "datasource",
                                "connection_id": str(conn_id),
                                "engine": "prometheus",
                                "query": query,
                            },
                            "shape": {"kind": "value"},
                            "every": 15,
                        }
                    }
                }
            },
        },
    }


def test_crud_credential_redaction_preserve_clear_and_cache_purge(db):
    ws = h.workspace(db)
    ws_other = h.workspace(db)
    caller = _caller(db, ws, "owner")

    created = create_datasource(
        db,
        caller,
        NewDatasource(
            name="Prod Prom",
            engine="prometheus",
            base_url="http://127.0.0.1:9090",
            auth_mode="bearer",
            credential="super-secret-token",
            tenant_label="workspace",
            tenant_values=["ws-alpha"],
        ),
    )
    assert created["has_credential"] is True
    assert "credential_encrypted" not in created
    assert "super-secret-token" not in str(created)

    # Cross-workspace isolation: ws_other cannot see ws's datasource
    assert list_datasources(db, ws_other) == []
    with pytest.raises(PageProblem) as exc:
        load_datasource_target(db, ws_other, created["id"])
    assert exc.value.status == 404

    # Omitted credential preserves existing secret
    updated = update_datasource(db, caller, created["id"], {"name": "Prod Prom v2"})
    assert updated["has_credential"] is True
    assert load_datasource_target(db, ws, created["id"]).credential == "super-secret-token"

    # Explicit null clears credential
    cleared = update_datasource(db, caller, created["id"], {"credential": None, "auth_mode": "none"})
    assert cleared["has_credential"] is False
    assert load_datasource_target(db, ws, created["id"]).credential is None

    # Create dashboard referencing this datasource & seed cached value
    dash = Dashboard(workspace_id=ws, title="Ops", audience="managers", created_by=caller.user_id)
    db.add(dash)
    db.flush()
    doc = _sample_doc(dash.id, created["id"])
    checked = checked_version(db, ws, dash.id, doc)
    store_version(db, caller, dash, checked, None)

    fv = db.query(DashboardFeedValue).filter_by(dashboard_id=dash.id, feed_key="req_rate").one()
    assert fv.feed_kind == KIND_DATASOURCE
    assert fv.has_alert_rule is False
    fv.status = "ok"
    fv.data = {"value": 42.0}
    fv.fetched_at = datetime.now(timezone.utc)
    db.flush()

    # Changing tenant_values immediately purges cached dashboard_feed_values
    update_datasource(db, caller, created["id"], {"tenant_values": ["ws-alpha-2"]})
    db.refresh(fv)
    assert fv.status == "pending"
    assert fv.data is None
    assert fv.fetched_at is None

    # DELETE without force raises 409 listing dependent dashboard
    with pytest.raises(DatasourceInUseError) as in_use:
        delete_datasource(db, caller, created["id"], force=False)
    assert in_use.value.dependent_dashboards == [{"id": str(dash.id), "title": "Ops"}]

    # DELETE with force=True deletes datasource and marks dependent feeds not_connected
    deleted = delete_datasource(db, caller, created["id"], force=True)
    assert deleted["deleted"] is True and deleted["affected_feeds"] == 1
    db.refresh(fv)
    assert fv.status == "not_connected"
    assert fv.data is None


def test_tool_scheduler_never_claims_datasource_feed_rows(db):
    ws = h.workspace(db)
    caller = _caller(db, ws, "owner")
    created = create_datasource(
        db,
        caller,
        NewDatasource(
            name="Prom Partition",
            engine="prometheus",
            base_url="http://127.0.0.1:9090",
            tenant_label="workspace",
            tenant_values=["ws-part"],
        ),
    )
    dash = Dashboard(workspace_id=ws, title="Partition Test", audience="managers", created_by=caller.user_id)
    db.add(dash)
    db.flush()
    doc = _sample_doc(dash.id, created["id"])
    checked = checked_version(db, ws, dash.id, doc)
    store_version(db, caller, dash, checked, None)

    # Tool scheduler claim_due MUST skip feed_kind='datasource' rows
    claimed = claim_due(db, datetime.now(timezone.utc))
    assert all(item.feed.kind == KIND_TOOL for item in claimed)
    assert not any(item.dashboard_id == dash.id for item in claimed)


def test_list_sources_gating_and_a2ui_checked_page_with_datasource(db, monkeypatch):
    ws = h.workspace(db)
    caller = _caller(db, ws, "owner")
    created = create_datasource(
        db,
        caller,
        NewDatasource(
            name="Local Prom",
            engine="prometheus",
            base_url="http://127.0.0.1:9090",
            tenant_label="workspace",
            tenant_values=["ws-a"],
        ),
    )
    # With telemetry enabled, list_sources includes datasources summary
    listed = list_sources(db, ws, "owner")
    assert listed["datasources"] == [
        {"connection_id": created["id"], "name": "Local Prom", "engine": "prometheus", "name_label": "Local Prom (prometheus)"}
    ]
    # Valid A2UI 1.0 document passes real a2ui-core checked_page
    dash_id = uuid4()
    page = checked_page(_sample_doc(dash_id, created["id"]), kind=DASHBOARD, surface_id=dashboard_surface_id(dash_id), where="doc")
    assert "req_rate" in page.feeds

    # With telemetry disabled, list_sources omits datasources key (preserves PRD-300 contract)
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", False)
    off = list_sources(db, ws, "owner")
    assert list(off) == ["automatos", "modules", "apps", "tools", "app"]


def test_datasource_routes_enforce_switch_and_no_key(monkeypatch):
    app = FastAPI()
    app.include_router(ds_api.router)
    app.include_router(dashboards_api.router)
    client = TestClient(app)

    # Feature flag off -> 404 before auth/DB
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", False)
    assert client.get("/api/dashboards/datasources").status_code == 404

    # Feature flag on, server key -> 403 SERVER_KEY_REFUSED
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", True)
    ws_id = uuid4()
    app.dependency_overrides[get_request_context_hybrid] = lambda: SimpleNamespace(
        user_id=1, workspace_id=ws_id, role="owner", auth_type="sdk_key"
    )
    app.dependency_overrides[get_db] = lambda: None
    res = client.get("/api/dashboards/datasources")
    assert res.status_code == 403


def test_feed_definition_and_problem_reject_bad_promql(db):
    ws = h.workspace(db)
    caller = _caller(db, ws, "owner")
    created = create_datasource(
        db,
        caller,
        NewDatasource(
            name="Prom Guard",
            engine="prometheus",
            base_url="http://127.0.0.1:9090",
            tenant_label="workspace",
            tenant_values=["ws-a"],
        ),
    )
    bad_feed = checked_feed(
        "bad",
        {
            "source": {
                "kind": "datasource",
                "connection_id": created["id"],
                "engine": "prometheus",
                "query": 'http_requests_total{workspace="ws-beta"}',
            },
            "shape": {"kind": "value"},
            "every": 15,
        },
    )
    problem = datasource_feed_problem(db, ws, bad_feed)
    assert problem is not None
    assert problem.status == "failed"
    assert "protected tenant label" in problem.message
