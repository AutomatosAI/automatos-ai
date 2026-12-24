"""PRD-308 §5.2: read-only Prometheus and Loki adapters and D7 scoped metadata probes.

Every data query enforces the connection's locked ``tenant_label`` / ``tenant_values``
via ``label_enforcer`` BEFORE outbound HTTP egress, and every metadata discovery call
passes mandatory tenant matchers (never calling unscoped ``/api/v1/metadata`` or
unscoped ``/loki/api/v1/labels``).
"""
from __future__ import annotations

import asyncio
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
from services.dashboards.telemetry.series_labels import Labeller, full_labels

ENGINE_PROMETHEUS = "prometheus"
ENGINE_LOKI = "loki"
ENGINES = (ENGINE_PROMETHEUS, ENGINE_LOKI)

DATASOURCE_SHAPES = ("value", "series", "table")
MAX_RANGE_SECONDS = 604800  # 7 days
DEFAULT_RANGE_SECONDS = 300
MIN_STEP_SECONDS = 5
MAX_CHART_POINTS = 300
MAX_SERIES_KEPT = 20
MAX_LOG_LIMIT = 200
DEFAULT_LOG_LIMIT = 50
MAX_METRICS_RETURNED = 200
MAX_LABELS_RETURNED = 100
# Every series' newest value, for an alert rule to watch the worst of: on a value shape whose query answers several
# series, and on a series shape whose query answers more than ``MAX_SERIES_KEPT``, the most a chart is given.
VALUES_KEY = "values"
# Prometheus answers one number (``scalar(...)``) or one text as a single sample, not as a list of series.
SINGLE_SAMPLE_TYPES = ("scalar", "string")
# Two marks for an alert rule, never drawn (``threshold_alerts.extract_observed_value``): ``EMPTY_KEY`` (True) on a
# value or series shape whose query answered no series at all, as an ordinary PromQL comparison does while all is
# well, so the rule counts the run as clean; ``INFINITE_KEY`` for a sample that is +Inf or -Inf, which JSON cannot
# hold as a number: beside ``value`` or ``VALUES_KEY`` the list of the series' infinite values, on a series its newest
# usable sample when that is infinite, each as ``INF_UP`` or ``INF_DOWN``. A sample that is NaN or does not read as a
# number is dropped, as before, and marks nothing: a run whose samples are all such is neither empty nor a value.
EMPTY_KEY = "empty"
INFINITE_KEY = "infinite"
INF_UP, INF_DOWN = "+Inf", "-Inf"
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


def _infinity(raw: Any) -> Optional[str]:
    """``INF_UP`` or ``INF_DOWN`` when ``raw`` reads as an infinite number (Prometheus writes ``+Inf`` and ``-Inf``),
    else None."""
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isinf(val):
        return None
    return INF_UP if val > 0 else INF_DOWN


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


def _metrics_of(results: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    return [item.get("metric") or {} for item in results]


def _pair_value(pair: Any) -> Optional[float]:
    if not isinstance(pair, (list, tuple)) or len(pair) < 2:
        return None
    return _safe_float(pair[1])


def _pair_raw(pair: Any) -> Any:
    """A sample pair's value as the source wrote it, or None when the pair is malformed."""
    if not isinstance(pair, (list, tuple)) or len(pair) < 2:
        return None
    return pair[1]


def _last_pair_raw(item: Mapping[str, Any]) -> Any:
    """A matrix series' newest sample as the source wrote it, or None when it has none."""
    vals = item.get("values") or []
    return _pair_raw(vals[-1]) if vals else None


def _instant_results(data: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    """An instant answer's series: its list, or its one sample (``SINGLE_SAMPLE_TYPES``) as one series with no labels."""
    results = data.get("result") or []
    if data.get("resultType") in SINGLE_SAMPLE_TYPES:
        return [{"metric": {}, "value": results}]
    return results


def _shape_prometheus_instant(
    payload: Mapping[str, Any], shape_kind: str, tenant_label: str, labeller: Labeller = full_labels,
) -> Dict[str, Any]:
    results = _instant_results(payload.get("data") or {})
    if shape_kind == "table":
        rows: List[Dict[str, Any]] = []
        kept = results[:MAX_LOG_LIMIT]
        for item, label in zip(kept, labeller(_metrics_of(kept), tenant_label)):
            metric = item.get("metric") or {}
            rows.append({
                "metric": str(metric.get("__name__") or ""),
                "label": label,
                "value": _pair_value(item.get("value")),
            })
        return {"rows": rows, "total": len(results)}
    return _value_of_samples([_pair_raw(item.get("value")) for item in results[:MAX_LOG_LIMIT]])


def _value_of_series(values: Sequence[Optional[float]]) -> Dict[str, Any]:
    """A ``value`` shape's data: the first series' value, as a tile shows it, and with more than one series every
    series' finite value under ``values`` too, so an alert rule watches the worst of them
    (``threshold_alerts.extract_observed_value``), not the first alone."""
    first = values[0] if values else None
    if len(values) <= 1:
        return {"value": first}
    return {"value": first, VALUES_KEY: [value for value in values if value is not None]}


def _value_of_samples(samples: Sequence[Any]) -> Dict[str, Any]:
    """A ``value`` shape's data from each series' newest sample as the source wrote it (``_value_of_series``), with
    ``EMPTY_KEY`` when there is no series, and ``INFINITE_KEY`` when a series' sample is +Inf or -Inf."""
    if not samples:
        return {"value": None, EMPTY_KEY: True}
    shaped = _value_of_series([_safe_float(raw) for raw in samples])
    infinite = [mark for mark in (_infinity(raw) for raw in samples) if mark is not None]
    return {**shaped, INFINITE_KEY: infinite} if infinite else shaped


def _series_points(pairs: Sequence[Any]) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """A range series' newest ``MAX_CHART_POINTS`` samples as its finite points (a range asked at its smallest step
    answers one sample more, both its ends included), and its newest usable sample's ``INF_UP`` / ``INF_DOWN`` when
    that sample is infinite (a NaN after it is skipped), else None."""
    points: List[Dict[str, Any]] = []
    newest_infinite: Optional[str] = None
    for pair in pairs[-MAX_CHART_POINTS:]:
        raw = _pair_raw(pair)
        val = _safe_float(raw)
        if val is not None:
            points.append({"x": _iso_from_unix(pair[0]), "y": val})
            newest_infinite = None
            continue
        newest_infinite = _infinity(raw) or newest_infinite
    return points, newest_infinite


def _newest_usable_raw(item: Mapping[str, Any]) -> Any:
    """A range series' newest sample that is a number, finite or infinite, as the source wrote it (a NaN after it is
    skipped, as ``_series_points`` skips it), or None when it has none."""
    raws = (_pair_raw(pair) for pair in reversed(item.get("values") or []))
    return next((raw for raw in raws if _safe_float(raw) is not None or _infinity(raw) is not None), None)


def _every_newest(results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """What an alert rule watches of a series shape that keeps only some of its answer's series: the newest value of
    every one, up to ``MAX_LOG_LIMIT`` of them, under the marks a ``value`` shape of several series carries
    (``_value_of_samples``)."""
    marked = _value_of_samples([_newest_usable_raw(item) for item in results[:MAX_LOG_LIMIT]])
    return {key: marked[key] for key in (VALUES_KEY, INFINITE_KEY) if key in marked}


def _shape_prometheus_range(
    payload: Mapping[str, Any], tenant_label: str, labeller: Labeller = full_labels,
) -> Dict[str, Any]:
    results = (payload.get("data") or {}).get("result") or []
    kept = results[:MAX_SERIES_KEPT]
    if not kept:
        return {"series": [], EMPTY_KEY: True}
    series: List[Dict[str, Any]] = []
    for item, label in zip(kept, labeller(_metrics_of(kept), tenant_label)):
        points, newest_infinite = _series_points(item.get("values") or [])
        entry: Dict[str, Any] = {"label": label, "points": points}
        series.append({**entry, INFINITE_KEY: newest_infinite} if newest_infinite else entry)
    if len(results) == len(kept):
        return {"series": series}
    return {"series": series, **_every_newest(results)}


def _shape_loki_matrix(
    payload: Mapping[str, Any], shape_kind: str, tenant_label: str, labeller: Labeller = full_labels,
) -> Dict[str, Any]:
    results = (payload.get("data") or {}).get("result") or []
    if shape_kind == "value":
        return _value_of_samples([_last_pair_raw(item) for item in results[:MAX_LOG_LIMIT]])
    if shape_kind == "table":
        rows: List[Dict[str, Any]] = []
        kept = results[:MAX_LOG_LIMIT]
        for item, label in zip(kept, labeller(_metrics_of(kept), tenant_label)):
            metric = item.get("metric") or {}
            vals = item.get("values") or []
            rows.append({
                "metric": str(metric.get("__name__") or ""),
                "label": label,
                "value": _pair_value(vals[-1]) if vals else None,
            })
        return {"rows": rows, "total": len(results)}
    return _shape_prometheus_range(payload, tenant_label, labeller=labeller)


def _shape_loki_payload(
    payload: Mapping[str, Any], shape_kind: str, tenant_label: str, limit: int, labeller: Labeller = full_labels,
) -> Dict[str, Any]:
    data = payload.get("data") or {}
    result_type = data.get("resultType")
    results = data.get("result") or []
    if result_type == "matrix":
        return _shape_loki_matrix(payload, shape_kind, tenant_label, labeller=labeller)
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
    labeller: Labeller = full_labels,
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
        shaped = await asyncio.to_thread(_shape_prometheus_range, payload, target.tenant_label, labeller)
        return shaped, enforced
    payload = await telemetry_get_json_async(
        target.base_url,
        "/api/v1/query",
        [("query", enforced), ("time", f"{moment.timestamp():.3f}")],
        headers=headers,
    )
    _check_upstream_status(payload, ENGINE_PROMETHEUS)
    shaped = await asyncio.to_thread(_shape_prometheus_instant, payload, shape_kind, target.tenant_label, labeller)
    return shaped, enforced


async def _query_loki_async(
    target: DatasourceTarget,
    query: str,
    shape_kind: str,
    rng: int,
    step: int,
    lim: int,
    moment: datetime,
    headers: Mapping[str, str],
    labeller: Labeller = full_labels,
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
    shaped = await asyncio.to_thread(_shape_loki_payload, payload, shape_kind, target.tenant_label, lim, labeller)
    return shaped, enforced


async def query_datasource_async(
    target: DatasourceTarget,
    *,
    query: str,
    shape_kind: str,
    range_seconds: Optional[int] = None,
    step_seconds: Optional[int] = None,
    limit: Optional[int] = None,
    now: Optional[datetime] = None,
    labeller: Labeller = full_labels,
) -> Tuple[Dict[str, Any], str]:
    """Execute one tenant-enforced read-only query; returns ``(shaped_data, enforced_query)``."""
    moment = now or datetime.now(timezone.utc)
    rng, step, lim = clamp_query_bounds(range_seconds, step_seconds, limit)
    headers = build_auth_headers(
        target.auth_mode, target.credential, workspace_id=target.workspace_id, base_url=target.base_url
    )
    if target.engine == ENGINE_PROMETHEUS:
        return await _query_prometheus_async(target, query, shape_kind, rng, step, moment, headers, labeller=labeller)
    if target.engine == ENGINE_LOKI:
        return await _query_loki_async(target, query, shape_kind, rng, step, lim, moment, headers, labeller=labeller)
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
    "EMPTY_KEY", "ENGINE_LOKI", "ENGINE_PROMETHEUS", "INFINITE_KEY", "INF_DOWN", "INF_UP", "MAX_CHART_POINTS",
    "MAX_LOG_LIMIT", "MAX_RANGE_SECONDS", "MIN_STEP_SECONDS", "VALUES_KEY", "DatasourceTarget", "clamp_query_bounds",
    "datasource_shape_outline", "describe_datasource_metadata_async",
    "describe_datasource_metadata_sync", "query_datasource_async",
]
