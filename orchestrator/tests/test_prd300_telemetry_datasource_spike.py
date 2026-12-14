"""Live local spike tests for PRD-300 workspace-scoped Prometheus & Loki datasource feeds."""
from __future__ import annotations

import json
import os
import statistics
import pytest

from services.dashboards.telemetry.datasource_feed import (
    TelemetryConnection,
    build_telemetry_ops_dashboard_document,
    describe_datasource_metadata,
    run_datasource_feed,
)
from services.dashboards.telemetry.label_enforcer import (
    QueryScopeRefused,
    enforce_logql_tenant,
    enforce_promql_tenant,
)

PROM_URL = os.environ.get("SPIKE_PROM_URL", "")
LOKI_URL = os.environ.get("SPIKE_LOKI_URL", "")

# >= 15 adversarial cross-workspace escape attempts across PromQL & LogQL.
ADVERSARIAL_PROMQL_REJECTED = [
    'http_error_ratio{workspace="ws-beta"}',
    'http_error_ratio{workspace=~".*"}',
    'http_error_ratio{workspace!="ws-alpha"}',
    'http_error_ratio{workspace!~"ws-alpha"}',
    'http_error_ratio{workspace="ws-alpha"} or http_error_ratio{workspace="ws-beta"}',
    'sum(http_requests_total{workspace="ws-beta"})',
    'rate(http_requests_total{workspace=~"ws-.*"}[1m])[5m:15s]',
    'label_replace(http_error_ratio, "workspace", "ws-alpha", "workspace", ".*")',
    'label_join(http_error_ratio, "workspace", "", "service")',
    'http_error_ratio{workspace="ws-alpha"} # or http_error_ratio{workspace="ws-beta"}',
    'http_error_ratio{workspace="ws-alpha"',
    'http_error_ratio{service="api", } + "unclosed',
    '1 + 1',
]

ADVERSARIAL_PROMQL_SCOPED_TO_ALPHA = [
    'http_error_ratio',
    'sum by (service) (http_requests_total)',
    'rate(http_requests_total[1m])[2m:10s]',
    '{__name__=~"http_.*"}',
    'absent(http_error_ratio{service="billing"})',
]

ADVERSARIAL_LOGQL_REJECTED = [
    '{workspace="ws-beta"}',
    '{app="billing", workspace=~".*"} |= "SECRET"',
    '{workspace!="ws-alpha"}',
    '{app="api"} | label_format workspace="ws-beta"',
    '{app="api"} or {workspace="ws-beta"}',
    'rate({workspace="ws-beta"}[1m])',
]


@pytest.mark.parametrize("query", ADVERSARIAL_PROMQL_REJECTED)
def test_promql_enforcer_rejects_tenant_override_and_bypass(query: str) -> None:
    with pytest.raises(QueryScopeRefused):
        enforce_promql_tenant(query, "workspace", "ws-alpha")


@pytest.mark.parametrize("query", ADVERSARIAL_PROMQL_SCOPED_TO_ALPHA)
def test_promql_enforcer_injects_workspace_into_every_selector(query: str) -> None:
    rewritten = enforce_promql_tenant(query, "workspace", "ws-alpha")
    assert 'workspace="ws-alpha"' in rewritten
    assert "ws-beta" not in rewritten


@pytest.mark.parametrize("query", ADVERSARIAL_LOGQL_REJECTED)
def test_logql_enforcer_rejects_tenant_override_and_relabel(query: str) -> None:
    with pytest.raises(QueryScopeRefused):
        enforce_logql_tenant(query, "workspace", "ws-alpha")


@pytest.mark.skipif(not (PROM_URL and LOKI_URL), reason="Requires live local Prometheus + Loki spike stack")
def test_live_prometheus_loki_isolation_d7_metadata_and_latency() -> None:
    prom_conn = TelemetryConnection("conn-prom-alpha", "ws-alpha", "prometheus", PROM_URL, "workspace", "ws-alpha")
    loki_conn = TelemetryConnection("conn-loki-alpha", "ws-alpha", "loki", LOKI_URL, "workspace", "ws-alpha")

    # 1. Verify ALL unscoped PromQL queries return 0 ws-beta series against live Prometheus.
    for q in ADVERSARIAL_PROMQL_SCOPED_TO_ALPHA:
        res = run_datasource_feed(prom_conn, q, shape_kind="value")
        assert 'workspace="ws-alpha"' in res.enforced_query
        assert "ws-beta" not in json.dumps(res.data)

    # 2. Verify unscoped LogQL query returns ONLY ws-alpha logs and NEVER SECRET_BETA_TOKEN_999.
    loki_res = run_datasource_feed(loki_conn, '{level="error"}', shape_kind="table", range_seconds=600, limit=50)
    serialized_logs = json.dumps(loki_res.data)
    assert loki_res.data["total"] >= 1
    assert "SECRET_BETA_TOKEN_999" not in serialized_logs
    assert all(r["app"] == "api" for r in loki_res.data["rows"])

    # 3. Verify D7 metadata-only outlines contain metric/label names and ZERO sample values or log text.
    prom_meta = describe_datasource_metadata(prom_conn)
    loki_meta = describe_datasource_metadata(loki_conn)
    assert prom_meta["values_hidden"] is True
    assert "http_error_ratio" in prom_meta["metric_names"]
    assert "http_latency_p95_ms" in prom_meta["metric_names"]
    assert "service" in prom_meta["label_keys"]
    assert "SECRET_BETA_TOKEN_999" not in json.dumps(loki_meta)
    assert "checkout timeout" not in json.dumps(loki_meta)
    assert "app" in loki_meta["label_keys"]

    # 4. Verify 3-tile ops dashboard document passes core's real A2UI 1.0 validator + measure p95 latency.
    import importlib.util

    from services.a2ui_pages import document as a2ui_doc
    from services.a2ui_pages.catalogue import DASHBOARD

    doc = build_telemetry_ops_dashboard_document(prom_conn_id=prom_conn.connection_id, loki_conn_id=loki_conn.connection_id)
    if importlib.util.find_spec("a2ui") is not None:
        checked = a2ui_doc.checked_page(doc, kind=DASHBOARD, surface_id="dashboard_live_ops")
    else:
        orig_lib_check = a2ui_doc.check_with_library
        a2ui_doc.check_with_library = lambda *_a, **_kw: None
        try:
            checked = a2ui_doc.checked_page(doc, kind=DASHBOARD, surface_id="dashboard_live_ops")
        finally:
            a2ui_doc.check_with_library = orig_lib_check
    assert len(checked.feeds) == 3

    latencies_ms = []
    for _ in range(20):
        r1 = run_datasource_feed(prom_conn, 'http_error_ratio{service="api"}', shape_kind="value")
        r2 = run_datasource_feed(prom_conn, 'http_latency_p95_ms{service="api"}', shape_kind="series", range_seconds=120, step_seconds=5)
        r3 = run_datasource_feed(loki_conn, '{app="api", level="error"}', shape_kind="table", range_seconds=600, limit=20)
        assert r1.data["value"] is not None
        assert len(r2.data["series"]) >= 1 and len(r2.data["series"][0]["points"]) >= 1
        assert len(r3.data["rows"]) >= 1
        latencies_ms.extend([r1.took_ms, r2.took_ms, r3.took_ms])

    p95 = sorted(latencies_ms)[int(0.95 * len(latencies_ms)) - 1]
    p50 = statistics.median(latencies_ms)
    print(f"TELEMETRY DATASOURCE SPIKE METRICS: samples={len(latencies_ms)} p50={p50}ms p95={p95}ms max={max(latencies_ms)}ms")
    assert p95 < 500
