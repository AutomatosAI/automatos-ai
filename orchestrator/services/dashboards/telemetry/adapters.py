"""PRD-308 §5.2: read-only Prometheus and Loki adapters and D7 scoped metadata probes.

Every data query enforces the connection's locked ``tenant_label`` / ``tenant_values``
via ``label_enforcer`` BEFORE outbound HTTP egress, and every metadata discovery call
passes mandatory tenant matchers (never calling unscoped ``/api/v1/metadata`` or
unscoped ``/loki/api/v1/labels``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from services.dashboards.telemetry.http_client import (
    TelemetryHttpError,
    build_auth_headers,
    telemetry_get_json_async,
    telemetry_get_json_sync,
)
from services.dashboards.telemetry.label_enforcer import (
    enforce_logql_tenant,
    enforce_promql_tenant,
    tenant_matcher_expr,
)

ENGINE_PROMETHEUS = "prometheus"
ENGINE_LOKI = "loki"
ENGINES = (ENGINE_PROMETHEUS, ENGINE_LOKI)

DATASOURCE_SHAPES = ("value", "series", "table")
MAX_RANGE_SECONDS = 604800  # 7 days
DEFAULT_RANGE_SECONDS = 300
MIN_STEP_SECONDS = 5
MAX_CHART_POINTS = 300
MAX_LOG_LIMIT = 200
DEFAULT_LOG_LIMIT = 50
MAX_METRICS_RETURNED = 200
MAX_LABELS_RETURNED = 100
VALUES_KEY = "values"  # a value shape's every series' value, beside the first's, when its query answers several
LOKI_METADATA_LOOKBACK_HOURS = 24
_PRIORITY_PROMETHEUS_METRICS = (
    "up",
    "scrape_duration_seconds",
    "scrape_samples_scraped",
    "http_requests_total",
    "http_request_duration_seconds_bucket",
    "process_cpu_seconds_total",
    "process_resident_memory_bytes",
)


@dataclass(frozen=True)
class DatasourceTarget:
    """Decrypted runtime parameters for one telemetry datasource call."""

    connection_id: str
    workspace_id: str
    name: str
    engine: str
    base_url: str
    auth_mode: str
    credential: Optional[str]
    tenant_label: str
    tenant_values: Tuple[str, ...]


def clamp_query_bounds(
    range_seconds: Optional[int] = None,
    step_seconds: Optional[int] = None,
    limit: Optional[int] = None,
) -> Tuple[int, int, int]:
    """Clamp ``(range_seconds, step_seconds, limit)`` to PRD-308 §5.2 hard limits."""
    rng = DEFAULT_RANGE_SECONDS if range_seconds is None else int(range_seconds)
    rng = max(1, min(rng, MAX_RANGE_SECONDS))
    min_step = max(MIN_STEP_SECONDS, math.ceil(rng / MAX_CHART_POINTS))
    step = min_step if step_seconds is None else max(min_step, int(step_seconds))
    lim = DEFAULT_LOG_LIMIT if limit is None else max(1, min(int(limit), MAX_LOG_LIMIT))
    return rng, step, lim


def datasource_shape_outline(shape_kind: str, *, is_log: bool = False) -> Dict[str, Any]:
    """D7 schema-only outline for canonical datasource shapes (zero raw values)."""
    if shape_kind == "value":
        return {"value": "number"}
    if shape_kind == "series":
        return {
            "series": {
                "list": 1,
                "first": {
                    "label": "text",
                    "points": {"list": 1, "first": {"x": "text", "y": "number"}},
                },
            }
        }
    if is_log:
        row_schema: Dict[str, str] = {"timestamp": "text", "level": "text", "app": "text", "message": "text"}
    else:
        row_schema = {"metric": "text", "label": "text", "value": "number"}
    return {
        "rows": {
            "list": 1,
            "first": row_schema,
        },
        "total": "number",
    }


def _safe_float(raw: Any) -> Optional[float]:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _iso_from_unix(ts: Any) -> str:
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OSError, OverflowError):
        return ""


def _iso_from_ns(ts_ns: Any) -> str:
    try:
        return datetime.fromtimestamp(int(ts_ns) / 1_000_000_000, tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OSError, OverflowError):
        return ""


_PREFERRED_LABEL_KEYS = ("service", "pod", "app", "deployment", "container", "job", "instance")


def _series_label(metric: Mapping[str, Any], tenant_label: str) -> str:
    pairs = [
        f"{k}={v}"
        for k, v in sorted(metric.items())
        if k not in ("__name__", tenant_label)
    ]
    if pairs:
        return ", ".join(pairs)
    return str(metric.get("__name__") or "series")


def _batch_series_labels(metrics: Sequence[Mapping[str, Any]], tenant_label: str) -> List[str]:
    """PRD-312 US-312-07: format concise human-readable series labels across a batch while preserving D7 tenant isolation."""
    if not metrics:
        return []
    # Prefer a single canonical identifying label when it uniquely names every series in the batch.
    for key in _PREFERRED_LABEL_KEYS:
        if key == tenant_label:
            continue
        values = [str(m.get(key) or "").strip() for m in metrics]
        if all(values) and len(set(values)) == len(values):
            return values
    # Otherwise, only include keys whose values vary across the batch (or fall back to _series_label).
    if len(metrics) > 1:
        all_keys = sorted({
            k for m in metrics for k in m.keys() if k not in ("__name__", tenant_label)
        })
        varying = [k for k in all_keys if len({str(m.get(k) or "") for m in metrics}) > 1]
        if varying:
            labels = []
            for m in metrics:
                parts = [f"{k}={m[k]}" for k in varying if m.get(k) not in (None, "")]
                labels.append(", ".join(parts) if parts else _series_label(m, tenant_label))
            return labels
    return [_series_label(m, tenant_label) for m in metrics]


def _pair_value(pair: Any) -> Optional[float]:
    if not isinstance(pair, (list, tuple)) or len(pair) < 2:
        return None
    return _safe_float(pair[1])


def _last_pair_value(item: Mapping[str, Any]) -> Optional[float]:
    """A matrix series' newest value, or None when it has none."""
    vals = item.get("values") or []
    return _pair_value(vals[-1]) if vals else None


def _shape_prometheus_instant(payload: Mapping[str, Any], shape_kind: str, tenant_label: str) -> Dict[str, Any]:
    data = payload.get("data") or {}
    results = data.get("result") or []
    if shape_kind == "table":
        rows: List[Dict[str, Any]] = []
        for item in results[:MAX_LOG_LIMIT]:
            metric = item.get("metric") or {}
            rows.append({
                "metric": str(metric.get("__name__") or ""),
                "label": _series_label(metric, tenant_label),
                "value": _pair_value(item.get("value")),
            })
        return {"rows": rows, "total": len(rows)}
    if not results:
        return {"value": None}
    return _value_of_series([_pair_value(item.get("value")) for item in results[:MAX_LOG_LIMIT]])


def _value_of_series(values: Sequence[Optional[float]]) -> Dict[str, Any]:
    """A ``value`` shape's data: the first series' value, as a tile shows it, and with more than one series every
    series' finite value under ``values`` too, so an alert rule watches the worst of them
    (``threshold_alerts.extract_observed_value``), not the first alone."""
    first = values[0] if values else None
    if len(values) <= 1:
        return {"value": first}
    return {"value": first, VALUES_KEY: [value for value in values if value is not None]}


def _shape_prometheus_range(payload: Mapping[str, Any], tenant_label: str) -> Dict[str, Any]:
    data = payload.get("data") or {}
    results = (data.get("result") or [])[:20]
    labels = _batch_series_labels([item.get("metric") or {} for item in results], tenant_label)
    series: List[Dict[str, Any]] = []
    for item, label in zip(results, labels):
        points: List[Dict[str, Any]] = []
        for pair in (item.get("values") or [])[:MAX_CHART_POINTS]:
            if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                continue
            val = _safe_float(pair[1])
            if val is not None:
                points.append({"x": _iso_from_unix(pair[0]), "y": val})
        series.append({"label": label, "points": points})
    return {"series": series}


def _shape_loki_matrix(payload: Mapping[str, Any], shape_kind: str, tenant_label: str) -> Dict[str, Any]:
    results = (payload.get("data") or {}).get("result") or []
    if shape_kind == "value":
        return _value_of_series([_last_pair_value(item) for item in results[:MAX_LOG_LIMIT]])
    if shape_kind == "table":
        rows: List[Dict[str, Any]] = []
        for item in results[:MAX_LOG_LIMIT]:
            metric = item.get("metric") or {}
            vals = item.get("values") or []
            rows.append({
                "metric": str(metric.get("__name__") or ""),
                "label": _series_label(metric, tenant_label),
                "value": _pair_value(vals[-1]) if vals else None,
            })
        return {"rows": rows, "total": len(rows)}
    return _shape_prometheus_range(payload, tenant_label)


def _shape_loki_payload(payload: Mapping[str, Any], shape_kind: str, tenant_label: str, limit: int) -> Dict[str, Any]:
    data = payload.get("data") or {}
    result_type = data.get("resultType")
    results = data.get("result") or []
    if result_type == "matrix":
        return _shape_loki_matrix(payload, shape_kind, tenant_label)
    rows: List[Dict[str, Any]] = []
    for stream in results:
        labels = stream.get("stream") or {}
        level = str(labels.get("level") or labels.get("severity") or "info")
        app = str(labels.get("app") or labels.get("service") or labels.get("job") or "")
        for entry in stream.get("values") or []:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            rows.append({
                "timestamp": _iso_from_ns(entry[0]),
                "level": level,
                "app": app,
                "message": str(entry[1])[:1000],
            })
            if len(rows) >= limit:
                break
        if len(rows) >= limit:
            break
    rows.sort(key=lambda r: r["timestamp"], reverse=True)
    if shape_kind == "value":
        return {"value": float(len(rows))}
    return {"rows": rows, "total": len(rows)}


def _check_upstream_status(payload: Mapping[str, Any], engine: str) -> None:
    if payload.get("status") != "success":
        raise TelemetryHttpError(f"{engine} returned non-success query status")


async def _query_prometheus_async(
    target: DatasourceTarget,
    query: str,
    shape_kind: str,
    rng: int,
    step: int,
    moment: datetime,
    headers: Mapping[str, str],
) -> Tuple[Dict[str, Any], str]:
    enforced = enforce_promql_tenant(query, target.tenant_label, target.tenant_values)
    if shape_kind == "series":
        start_ts = (moment - timedelta(seconds=rng)).timestamp()
        end_ts = moment.timestamp()
        payload = await telemetry_get_json_async(
            target.base_url,
            "/api/v1/query_range",
            [("query", enforced), ("start", f"{start_ts:.3f}"), ("end", f"{end_ts:.3f}"), ("step", str(step))],
            headers=headers,
        )
        _check_upstream_status(payload, ENGINE_PROMETHEUS)
        return _shape_prometheus_range(payload, target.tenant_label), enforced
    payload = await telemetry_get_json_async(
        target.base_url,
        "/api/v1/query",
        [("query", enforced), ("time", f"{moment.timestamp():.3f}")],
        headers=headers,
    )
    _check_upstream_status(payload, ENGINE_PROMETHEUS)
    return _shape_prometheus_instant(payload, shape_kind, target.tenant_label), enforced


async def _query_loki_async(
    target: DatasourceTarget,
    query: str,
    shape_kind: str,
    rng: int,
    step: int,
    lim: int,
    moment: datetime,
    headers: Mapping[str, str],
) -> Tuple[Dict[str, Any], str]:
    enforced = enforce_logql_tenant(query, target.tenant_label, target.tenant_values)
    end_ns = int(moment.timestamp() * 1_000_000_000)
    start_ns = int((moment - timedelta(seconds=rng)).timestamp() * 1_000_000_000)
    params: List[Tuple[str, str]] = [
        ("query", enforced),
        ("start", str(start_ns)),
        ("end", str(end_ns)),
        ("limit", str(lim)),
        ("direction", "backward"),
    ]
    if shape_kind == "series":
        params.append(("step", str(step)))
    payload = await telemetry_get_json_async(
        target.base_url, "/loki/api/v1/query_range", params, headers=headers
    )
    _check_upstream_status(payload, ENGINE_LOKI)
    return _shape_loki_payload(payload, shape_kind, target.tenant_label, lim), enforced


async def query_datasource_async(
    target: DatasourceTarget,
    *,
    query: str,
    shape_kind: str,
    range_seconds: Optional[int] = None,
    step_seconds: Optional[int] = None,
    limit: Optional[int] = None,
    now: Optional[datetime] = None,
) -> Tuple[Dict[str, Any], str]:
    """Execute one tenant-enforced read-only query; returns ``(shaped_data, enforced_query)``."""
    moment = now or datetime.now(timezone.utc)
    rng, step, lim = clamp_query_bounds(range_seconds, step_seconds, limit)
    headers = build_auth_headers(
        target.auth_mode, target.credential, workspace_id=target.workspace_id, base_url=target.base_url
    )
    if target.engine == ENGINE_PROMETHEUS:
        return await _query_prometheus_async(target, query, shape_kind, rng, step, moment, headers)
    if target.engine == ENGINE_LOKI:
        return await _query_loki_async(target, query, shape_kind, rng, step, lim, moment, headers)
    raise TelemetryHttpError(f"Unsupported telemetry engine: {target.engine!r}")


def _select_metric_names(metric_names: Sequence[str], engine: str) -> List[str]:
    unique = sorted({str(m) for m in metric_names if isinstance(m, str)})
    if len(unique) <= MAX_METRICS_RETURNED or engine != ENGINE_PROMETHEUS:
        return unique[:MAX_METRICS_RETURNED]
    unique_set = set(unique)
    preserved = [m for m in _PRIORITY_PROMETHEUS_METRICS if m in unique_set][:MAX_METRICS_RETURNED]
    preserved_set = set(preserved)
    remaining_slots = max(0, MAX_METRICS_RETURNED - len(preserved))
    tail = [m for m in unique if m not in preserved_set][:remaining_slots]
    return sorted([*preserved, *tail])


def _build_metadata_outline(
    target: DatasourceTarget,
    metric_names: Sequence[str],
    label_keys: Sequence[str],
) -> Dict[str, Any]:
    shapes = ["value", "series", "table"] if target.engine == ENGINE_PROMETHEUS else ["table", "series", "value"]
    return {
        "connection_id": target.connection_id,
        "name": target.name,
        "engine": target.engine,
        "metric_names": _select_metric_names(metric_names, target.engine),
        "label_keys": sorted({str(k) for k in label_keys if isinstance(k, str) and k != "__name__"})[:MAX_LABELS_RETURNED],
        "supported_shapes": shapes,
        "values_hidden": True,
    }


def _metadata_requests(target: DatasourceTarget, now: datetime) -> Tuple[str, List[Tuple[str, str]], Optional[str]]:
    matcher = "{" + tenant_matcher_expr(target.tenant_label, target.tenant_values) + "}"
    if target.engine == ENGINE_PROMETHEUS:
        return "/api/v1/label/__name__/values", [("match[]", matcher)], "/api/v1/labels"
    # Loki /loki/api/v1/series?match[]={...} is strictly scoped on both Loki 2.x and 3.x (zero label values returned).
    end_ns = int(now.timestamp() * 1_000_000_000)
    start_ns = int((now - timedelta(hours=LOKI_METADATA_LOOKBACK_HOURS)).timestamp() * 1_000_000_000)
    return "/loki/api/v1/series", [("match[]", matcher), ("start", str(start_ns)), ("end", str(end_ns))], None


def _loki_label_keys_from_series(series_data: Any) -> List[str]:
    if not isinstance(series_data, list):
        return []
    keys = {str(k) for item in series_data if isinstance(item, Mapping) for k in item.keys()}
    return sorted(keys)


async def describe_datasource_metadata_async(
    target: DatasourceTarget, *, now: Optional[datetime] = None
) -> Dict[str, Any]:
    """D7 metadata-only discovery (async): scoped metric names & label keys, zero values."""
    moment = now or datetime.now(timezone.utc)
    headers = build_auth_headers(
        target.auth_mode, target.credential, workspace_id=target.workspace_id, base_url=target.base_url
    )
    primary_path, params, secondary_path = _metadata_requests(target, moment)

    primary = await telemetry_get_json_async(target.base_url, primary_path, params, headers=headers)
    _check_upstream_status(primary, target.engine)
    if target.engine == ENGINE_PROMETHEUS and secondary_path:
        secondary = await telemetry_get_json_async(target.base_url, secondary_path, params, headers=headers)
        _check_upstream_status(secondary, target.engine)
        return _build_metadata_outline(target, primary.get("data") or [], secondary.get("data") or [])
    return _build_metadata_outline(target, [], _loki_label_keys_from_series(primary.get("data")))


def describe_datasource_metadata_sync(
    target: DatasourceTarget, *, now: Optional[datetime] = None
) -> Dict[str, Any]:
    """D7 metadata-only discovery (sync): scoped metric names & label keys, zero values."""
    moment = now or datetime.now(timezone.utc)
    headers = build_auth_headers(
        target.auth_mode, target.credential, workspace_id=target.workspace_id, base_url=target.base_url
    )
    primary_path, params, secondary_path = _metadata_requests(target, moment)

    primary = telemetry_get_json_sync(target.base_url, primary_path, params, headers=headers)
    _check_upstream_status(primary, target.engine)
    if target.engine == ENGINE_PROMETHEUS and secondary_path:
        secondary = telemetry_get_json_sync(target.base_url, secondary_path, params, headers=headers)
        _check_upstream_status(secondary, target.engine)
        return _build_metadata_outline(target, primary.get("data") or [], secondary.get("data") or [])
    return _build_metadata_outline(target, [], _loki_label_keys_from_series(primary.get("data")))


__all__ = [
    "DATASOURCE_SHAPES", "DEFAULT_LOG_LIMIT", "DEFAULT_RANGE_SECONDS", "ENGINES",
    "ENGINE_LOKI", "ENGINE_PROMETHEUS", "MAX_CHART_POINTS", "MAX_LOG_LIMIT",
    "MAX_RANGE_SECONDS", "MIN_STEP_SECONDS", "VALUES_KEY", "DatasourceTarget", "clamp_query_bounds",
    "datasource_shape_outline", "describe_datasource_metadata_async",
    "describe_datasource_metadata_sync", "query_datasource_async",
]
