"""Read-only Prometheus & Loki datasource feed adapter with PRD-300 D7 metadata outlines."""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple

import httpx

from services.dashboards.telemetry.label_enforcer import (
    QueryScopeRefused,
    enforce_logql_tenant,
    enforce_promql_tenant,
)

Engine = Literal["prometheus", "loki"]
ShapeKind = Literal["value", "series", "table"]

DEFAULT_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True)
class TelemetryConnection:
    """Workspace-scoped read-only TSDB or log datasource connection."""

    connection_id: str
    workspace_id: str
    engine: Engine
    base_url: str
    tenant_label: str = "workspace"
    tenant_value: str = ""

    def resolved_tenant_value(self) -> str:
        return self.tenant_value or self.workspace_id


@dataclass(frozen=True)
class DatasourceFeedResult:
    """Result of executing one tenant-scoped telemetry feed query."""

    status: str
    data: Dict[str, Any]
    enforced_query: str
    took_ms: int


def _scoped_matcher(conn: TelemetryConnection) -> str:
    return f'{{{conn.tenant_label}="{conn.resolved_tenant_value()}"}}'


def describe_datasource_metadata(
    conn: TelemetryConnection,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Return D7-compliant metadata outline (metric names / label keys only; ZERO sample values or log lines)."""
    base = conn.base_url.rstrip("/")
    matcher = _scoped_matcher(conn)
    if conn.engine == "prometheus":
        with httpx.Client(timeout=timeout) as client:
            names_resp = client.get(f"{base}/api/v1/label/__name__/values", params={"match[]": matcher})
            names_resp.raise_for_status()
            labels_resp = client.get(f"{base}/api/v1/labels", params={"match[]": matcher})
            labels_resp.raise_for_status()
        metric_names = sorted(names_resp.json().get("data", []))
        label_keys = sorted(k for k in labels_resp.json().get("data", []) if k != "__name__")
        return {
            "connection_id": conn.connection_id,
            "engine": "prometheus",
            "metric_names": metric_names,
            "label_keys": label_keys,
            "supported_shapes": ["value", "series"],
            "values_hidden": True,
        }
    if conn.engine == "loki":
        now_ns = int(time.time() * 1e9)
        start_ns = now_ns - int(3600 * 1e9)
        with httpx.Client(timeout=timeout) as client:
            labels_resp = client.get(
                f"{base}/loki/api/v1/labels",
                params={"start": str(start_ns), "end": str(now_ns)},
            )
            labels_resp.raise_for_status()
        label_keys = sorted(labels_resp.json().get("data", []))
        return {
            "connection_id": conn.connection_id,
            "engine": "loki",
            "label_keys": label_keys,
            "supported_shapes": ["table", "series"],
            "values_hidden": True,
        }
    raise QueryScopeRefused(f"Unsupported telemetry engine: {conn.engine!r}")


def _iso_from_unix(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%H:%M:%S")


def _shape_prometheus_instant(result_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not result_rows:
        return {"value": None}
    raw_val = result_rows[0].get("value", [None, None])[1]
    return {"value": round(float(raw_val), 4) if raw_val is not None else None}


def _shape_prometheus_range(result_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    series = []
    for row in result_rows[:5]:
        metric = row.get("metric", {})
        lbl = metric.get("service") or metric.get("__name__") or "series"
        points = [{"x": _iso_from_unix(float(ts)), "y": round(float(val), 4)} for ts, val in row.get("values", [])]
        series.append({"label": lbl, "points": points})
    return {"series": series}


def _shape_loki_streams(result_rows: List[Dict[str, Any]], limit: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for stream in result_rows:
        labels = stream.get("stream", {})
        for ts_ns, line in stream.get("values", []):
            rows.append({
                "timestamp": _iso_from_unix(int(ts_ns) / 1e9),
                "app": labels.get("app", ""),
                "level": labels.get("level", ""),
                "message": line,
            })
    rows.sort(key=lambda r: r["timestamp"], reverse=True)
    return {"rows": rows[:limit], "total": len(rows)}


def _run_prometheus_feed(
    conn: TelemetryConnection, query: str, *, shape_kind: ShapeKind, range_seconds: int, step_seconds: int, timeout: float
) -> DatasourceFeedResult:
    started = time.monotonic()
    enforced = enforce_promql_tenant(query, conn.tenant_label, conn.resolved_tenant_value())
    base, now = conn.base_url.rstrip("/"), time.time()
    with httpx.Client(timeout=timeout) as client:
        if shape_kind == "series":
            params = {
                "query": enforced,
                "start": f"{now - range_seconds:.3f}",
                "end": f"{now:.3f}",
                "step": str(max(1, step_seconds)),
            }
            resp = client.get(f"{base}/api/v1/query_range", params=params)
        else:
            resp = client.get(f"{base}/api/v1/query", params={"query": enforced})
        resp.raise_for_status()
        rows = resp.json().get("data", {}).get("result", [])
    shaped = _shape_prometheus_range(rows) if shape_kind == "series" else _shape_prometheus_instant(rows)
    return DatasourceFeedResult("ok", shaped, enforced, int((time.monotonic() - started) * 1000))


def _run_loki_feed(
    conn: TelemetryConnection, query: str, *, range_seconds: int, limit: int, timeout: float
) -> DatasourceFeedResult:
    started = time.monotonic()
    enforced = enforce_logql_tenant(query, conn.tenant_label, conn.resolved_tenant_value())
    now_ns = int(time.time() * 1e9)
    params = {
        "query": enforced,
        "start": str(now_ns - int(range_seconds * 1e9)),
        "end": str(now_ns),
        "limit": str(limit),
        "direction": "backward",
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.get(f"{conn.base_url.rstrip('/')}/loki/api/v1/query_range", params=params)
        resp.raise_for_status()
        rows = resp.json().get("data", {}).get("result", [])
    return DatasourceFeedResult("ok", _shape_loki_streams(rows, limit=limit), enforced, int((time.monotonic() - started) * 1000))


def run_datasource_feed(
    conn: TelemetryConnection,
    query: str,
    *,
    shape_kind: ShapeKind = "value",
    range_seconds: int = 300,
    step_seconds: int = 15,
    limit: int = 20,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> DatasourceFeedResult:
    """Enforce tenant scope, execute read-only query against Prometheus/Loki, and shape for A2UI."""
    if conn.engine == "prometheus":
        return _run_prometheus_feed(
            conn, query, shape_kind=shape_kind, range_seconds=range_seconds, step_seconds=step_seconds, timeout=timeout
        )
    if conn.engine == "loki":
        return _run_loki_feed(conn, query, range_seconds=range_seconds, limit=limit, timeout=timeout)
    raise QueryScopeRefused(f"Unsupported telemetry engine: {conn.engine!r}")


def _ops_components() -> List[Dict[str, Any]]:
    return [
        {"id": "root", "component": "Stack", "children": ["title", "top_row", "logs_table"]},
        {"id": "title", "component": "Heading", "text": "Service Operations"},
        {"id": "top_row", "component": "Columns", "children": ["err_stat", "latency_chart"]},
        {
            "id": "err_stat",
            "component": "Stat",
            "label": "API Error Rate",
            "value": {"@path": "/feeds/error_rate/data/value"},
            "format": {"style": "percent", "digits": 2},
            "good": "down",
            "feed": "error_rate",
        },
        {
            "id": "latency_chart",
            "component": "Chart",
            "label": "API p95 Latency (ms)",
            "kind": "line",
            "series": [{"label": "api", "points": {"@path": "/feeds/p95_latency/data/series/0/points"}}],
            "feed": "p95_latency",
        },
        {
            "id": "logs_table",
            "component": "Table",
            "label": "Recent Error Logs",
            "columns": [
                {"key": "timestamp", "label": "Time"},
                {"key": "app", "label": "App"},
                {"key": "level", "label": "Level"},
                {"key": "message", "label": "Message"},
            ],
            "rows": {"@path": "/feeds/error_logs/data/rows"},
            "limit": 20,
            "feed": "error_logs",
        },
    ]


def _ops_feeds(prom_conn_id: str, loki_conn_id: str) -> Dict[str, Any]:
    return {
        "error_rate": {
            "source": {"kind": "datasource", "connection_id": prom_conn_id, "engine": "prometheus", "query": 'http_error_ratio{service="api"}'},
            "every": 10,
            "shape": {"kind": "value"},
        },
        "p95_latency": {
            "source": {"kind": "datasource", "connection_id": prom_conn_id, "engine": "prometheus", "query": 'http_latency_p95_ms{service="api"}', "range_seconds": 300, "step_seconds": 10},
            "every": 10,
            "shape": {"kind": "series"},
        },
        "error_logs": {
            "source": {"kind": "datasource", "connection_id": loki_conn_id, "engine": "loki", "query": '{app="api", level="error"}', "range_seconds": 600},
            "every": 10,
            "shape": {"kind": "table"},
        },
    }


def build_telemetry_ops_dashboard_document(*, prom_conn_id: str, loki_conn_id: str) -> Dict[str, Any]:
    """Compose a valid PRD-300 A2UI 1.0 3-tile ops dashboard document from metadata-only outlines."""
    from services.a2ui_pages.catalogue import A2UI_VERSION, CATALOG_ID

    return {
        "version": A2UI_VERSION,
        "createSurface": {
            "surfaceId": "dashboard_live_ops",
            "catalogId": CATALOG_ID,
            "components": _ops_components(),
            "metadata": {"extensions": {"app_automatos_feeds": _ops_feeds(prom_conn_id, loki_conn_id)}},
        },
    }
