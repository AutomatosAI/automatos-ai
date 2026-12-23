"""PRD-311 Wave 3: handlers for ``telemetry_list_metrics`` and ``telemetry_query``.

Security & DPO invariants enforced here (in addition to surface/RBAC gates in ``runner.py``):
1. Per-agent datasource authorization checked BEFORE loading the datasource snapshot (zero oracle).
   On unattended runs (``unattended=True``), only explicit ``configuration["telemetry_datasources"]`` grants
   are permitted (never Auto's implicit workspace access).
2. ``telemetry_query`` fails closed with 403 whenever ``snapshot.allow_agent_read`` is False (D7).
3. Short-lived DB read releases connection/transaction BEFORE external vault & telemetry HTTP I/O.
4. All queries run through ``query_datasource_async`` (PromQL/LogQL AST tenant enforcer + DNS-pinned egress).
5. Outputs are strictly bounded (<=25 rows, <=5 series, <=30 points/series, <=50 metrics, <=30 labels,
   guaranteed <=8000 serialized chars) and tagged with ``EXTERNAL_SOURCE_KEY = f"telemetry:{engine}"`` on BOTH
   success and upstream error responses so ``ToolResultFormatter.format_for_llm`` fences them.
6. Structured audit rows written via ``audit_workspace`` on both successes (``ok: True``) and failures
   (``ok: False``), attributed as ``actor_type="agent"`` on unattended runs (never logging raw secrets/values).
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from modules.tools.discovery.dashboard_standing import AGENT, IDENT, KIND, caller_of_maker
from modules.tools.partner.store import on_own_session
from modules.tools.untrusted_output import EXTERNAL_SOURCE_KEY
from services.dashboards.audit import audit_workspace
from services.dashboards.telemetry.adapters import (
    ENGINE_LOKI,
    describe_datasource_metadata_async,
    query_datasource_async,
)
from services.dashboards.telemetry.agent_datasources import (
    AGENT_DATASOURCE_DENIED_GENERIC,
    agent_can_use_telemetry_datasource,
    authorized_datasources_for_agent,
    load_workspace_agent,
)
from services.dashboards.telemetry.datasources import (
    DatasourceSnapshot,
    load_enabled_datasource_snapshot,
    materialize_target_async,
)
from services.dashboards.telemetry.http_client import TelemetryHttpError
from services.dashboards.telemetry.label_enforcer import QueryScopeRefused
from services.module_host.module_pages import PageCaller, PageProblem

logger = logging.getLogger(__name__)

MAX_ROWS = 25
MAX_SERIES = 5
MAX_POINTS = 30
MAX_OUTPUT_CHARS = 8000
MAX_QUERY_CHARS = 2000
MAX_RANGE_SECONDS = 86400
DEFAULT_RANGE_SECONDS = 300
MAX_METRICS_OUT = 50
MAX_LABELS_OUT = 30
MAX_TEXT_FIELD = 300
MAX_NAME_CHARS = 160
MAX_ROW_KEYS = 20
MAX_KEY_CHARS = 64

AUDIT_METRICS_LISTED = "telemetry_tool.metrics_listed"
AUDIT_QUERIED = "telemetry_tool.queried"
VALID_MODES = frozenset({"instant", "range", "logs"})

AGENT_READ_DISABLED_MSG = (
    "Conversational Q&A (allow_agent_read) is disabled for this telemetry datasource by workspace policy (D7). "
    "You can still visualize it with platform_show_dashboard_tile or dashboards, or ask a workspace admin to "
    "enable 'Allow agents to read query values in chat' under Tools."
)


def _err(
    message: str,
    *,
    code: str = "telemetry_error",
    status: int = 400,
    external_source: Optional[str] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"success": False, "error": message, "error_code": code, "status": status}
    if external_source:
        out[EXTERNAL_SOURCE_KEY] = external_source
    return out


def _parse_uuid(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return str(UUID(value.strip()))
    except ValueError:
        return None


def _extract_datasource_id(parameters: Mapping[str, Any]) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """Read ``datasource_id`` or PRD D4.2 alias ``connection_id``; refuse conflicting pair."""
    raw_ds = parameters.get("datasource_id")
    raw_conn = parameters.get("connection_id")
    has_ds = raw_ds is not None and raw_ds != ""
    has_conn = raw_conn is not None and raw_conn != ""
    if has_ds and has_conn:
        if (_parse_uuid(raw_ds) or str(raw_ds).strip()) != (_parse_uuid(raw_conn) or str(raw_conn).strip()):
            return None, _err("datasource_id and connection_id conflict; pass only one.", code="telemetry_bad_datasource_id", status=422)
        return raw_ds, None
    return (raw_ds if has_ds else raw_conn), None


def _auto_select_datasource(
    candidates: List[Any],
    *,
    require_agent_read: bool,
) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    if not candidates:
        return None, _err(AGENT_DATASOURCE_DENIED_GENERIC, code="telemetry_agent_denied", status=403)
    pool = [c for c in candidates if bool(c.allow_agent_read)] if require_agent_read else candidates
    if require_agent_read and not pool:
        return None, _err(AGENT_READ_DISABLED_MSG, code="telemetry_agent_read_disabled", status=403)
    if len(pool) == 1:
        return str(pool[0].id), None
    choices = ", ".join(f"{c.name} ({c.id})" for c in pool[:10])
    return None, _err(
        f"Multiple telemetry datasources are authorized; specify datasource_id: {choices}.",
        code="telemetry_ambiguous_datasource",
        status=422,
    )


def _resolve_snapshot_sync(
    db: Any,
    workspace_id: Any,
    agent_id: Any,
    raw_ds_id: Any,
    *,
    require_agent_read: bool,
    explicit_only: bool = False,
) -> Tuple[Optional[DatasourceSnapshot], Optional[Dict[str, Any]]]:
    """Load & authorize datasource snapshot inside a short-lived DB session (closed before any HTTP I/O)."""
    agent = load_workspace_agent(db, workspace_id, agent_id)
    if agent is None:
        return None, _err(AGENT_DATASOURCE_DENIED_GENERIC, code="telemetry_agent_denied", status=403)

    ds_id = _parse_uuid(raw_ds_id)
    if raw_ds_id is not None and ds_id is None:
        return None, _err("datasource_id must be a valid UUID.", code="telemetry_bad_datasource_id", status=422)
    if ds_id is None:
        candidates = authorized_datasources_for_agent(db, workspace_id, agent, explicit_only=explicit_only)
        ds_id, auto_err = _auto_select_datasource(candidates, require_agent_read=require_agent_read)
        if auto_err is not None or ds_id is None:
            return None, auto_err
    elif not agent_can_use_telemetry_datasource(db, agent, ds_id, explicit_only=explicit_only):
        return None, _err(AGENT_DATASOURCE_DENIED_GENERIC, code="telemetry_agent_denied", status=403)

    try:
        snapshot = load_enabled_datasource_snapshot(db, workspace_id, ds_id)
    except PageProblem as exc:
        return None, _err(exc.message, code="telemetry_unavailable", status=exc.status)
    if require_agent_read and not snapshot.allow_agent_read:
        return None, _err(AGENT_READ_DISABLED_MSG, code="telemetry_agent_read_disabled", status=403)
    return snapshot, None


def _write_audit_sync(
    db: Any,
    workspace_id: Any,
    user_id: Optional[int],
    agent_id: Any,
    unattended: bool,
    action: str,
    details: Dict[str, Any],
) -> None:
    if unattended and isinstance(agent_id, int) and not isinstance(agent_id, bool) and agent_id > 0:
        caller = caller_of_maker(db, workspace_id, {KIND: AGENT, IDENT: str(agent_id)})
    else:
        caller = PageCaller(workspace_id=workspace_id, user_id=user_id, role="editor")
    audit_workspace(db, caller, action, details)
    db.commit()


async def _record_audit(
    workspace_id: Any,
    user_id: Optional[int],
    agent_id: Any,
    unattended: bool,
    action: str,
    details: Dict[str, Any],
) -> None:
    try:
        await asyncio.to_thread(
            on_own_session, _write_audit_sync, workspace_id, user_id, agent_id, unattended, action, details
        )
    except Exception:  # noqa: BLE001 — audit best-effort after read-only query; never leak internals
        logger.warning("[telemetry-tools] failed to write audit row for %s", action, exc_info=True)


def _clamp_str(val: Any, max_len: int = MAX_TEXT_FIELD) -> str:
    text = str(val or "")
    return text if len(text) <= max_len else text[: max(1, max_len - 1)] + "…"


def _clamp_cell(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, str):
        return _clamp_str(val, MAX_TEXT_FIELD)
    return _clamp_str(json.dumps(val, default=str, ensure_ascii=False), MAX_TEXT_FIELD)


def _clamp_rows(raw_rows: List[Any], total: Any) -> Tuple[Dict[str, Any], bool]:
    rows: List[Dict[str, Any]] = []
    truncated = len(raw_rows) > MAX_ROWS
    for row in raw_rows[:MAX_ROWS]:
        if not isinstance(row, Mapping):
            continue
        items = list(row.items())
        if len(items) > MAX_ROW_KEYS:
            truncated = True
        rows.append({_clamp_str(k, MAX_KEY_CHARS): _clamp_cell(v) for k, v in items[:MAX_ROW_KEYS]})
    return {"rows": rows, "total": int(total if total is not None else len(raw_rows))}, truncated


def _clamp_point(pt: Any) -> Any:
    if not isinstance(pt, Mapping):
        return _clamp_str(pt, 64)
    y_val = pt.get("y")
    safe_y = y_val if isinstance(y_val, (int, float)) and not isinstance(y_val, bool) else _clamp_str(y_val, 64)
    return {"x": _clamp_str(pt.get("x"), 64), "y": safe_y}


def _downsample_points(pts: List[Any], cap: int) -> List[Any]:
    if len(pts) <= cap:
        return pts
    last = len(pts) - 1
    return [pts[round(i * last / (cap - 1))] for i in range(cap)]


def _clamp_series(raw_series: List[Any]) -> Tuple[Dict[str, Any], bool]:
    truncated = len(raw_series) > MAX_SERIES
    clamped: List[Dict[str, Any]] = []
    for item in raw_series[:MAX_SERIES]:
        if not isinstance(item, Mapping):
            continue
        pts = item.get("points") if isinstance(item.get("points"), list) else []
        if len(pts) > MAX_POINTS:
            truncated = True
            pts = _downsample_points(pts, MAX_POINTS)
        clamped.append({"label": _clamp_str(item.get("label"), 120), "points": [_clamp_point(p) for p in pts]})
    return {"series": clamped}, truncated


def _serialized_len(obj: Any) -> int:
    return len(json.dumps(obj, default=str, ensure_ascii=False))


def _halve_series_points(series: List[Dict[str, Any]]) -> bool:
    changed = False
    for item in series:
        pts = item.get("points", [])
        if len(pts) > 1:
            item["points"] = pts[::2]
            changed = True
    return changed


def _shrink_one_step(out: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    rows = out.get("rows")
    if isinstance(rows, list) and rows:
        out["rows"] = rows[: len(rows) // 2] if len(rows) > 1 else []
        return out, True
    series = out.get("series")
    if isinstance(series, list) and series:
        if len(series) > 1:
            out["series"] = series[: len(series) // 2]
        elif not _halve_series_points(series):
            out["series"] = []
        return out, True
    return {"truncated_payload": True}, False


def _shrink_to_char_budget(out: Dict[str, Any], truncated: bool) -> Tuple[Dict[str, Any], bool]:
    budget = MAX_OUTPUT_CHARS - 512
    while _serialized_len(out) > budget:
        truncated = True
        out, keep_going = _shrink_one_step(out)
        if not keep_going:
            break
    return out, truncated


def _count_output_items(out: Mapping[str, Any]) -> int:
    if isinstance(out.get("rows"), list):
        return len(out["rows"])
    if isinstance(out.get("series"), list):
        return len(out["series"])
    return 1 if out.get("value") is not None else 0


def _clamp_query_data(data: Mapping[str, Any]) -> Tuple[Dict[str, Any], bool, int]:
    """Clamp shaped telemetry payload to hard caps (<=25 rows, <=5 series, <=30 points/series, <=8000 chars)."""
    if "rows" in data and isinstance(data["rows"], list):
        out, truncated = _clamp_rows(data["rows"], data.get("total"))
    elif "series" in data and isinstance(data["series"], list):
        out, truncated = _clamp_series(data["series"])
    elif "value" in data:
        out, truncated = {"value": _clamp_cell(data.get("value"))}, False
    else:
        out, truncated = {}, False
    out, truncated = _shrink_to_char_budget(out, truncated)
    return out, truncated, _count_output_items(out)


def _clamp_metadata_lists(
    metrics: List[str],
    labels: List[str],
) -> Tuple[List[str], List[str], bool]:
    truncated = len(metrics) > MAX_METRICS_OUT or len(labels) > MAX_LABELS_OUT
    out_m = [_clamp_str(m, MAX_NAME_CHARS) for m in metrics[:MAX_METRICS_OUT]]
    out_l = [_clamp_str(k, MAX_NAME_CHARS) for k in labels[:MAX_LABELS_OUT]]
    budget = MAX_OUTPUT_CHARS - 512
    while _serialized_len({"metrics": out_m, "labels": out_l}) > budget:
        truncated = True
        if len(out_m) > len(out_l) and out_m:
            out_m = out_m[: len(out_m) // 2]
        elif out_l:
            out_l = out_l[: len(out_l) // 2]
        else:
            break
    return out_m, out_l, truncated


def _int_param(params: Mapping[str, Any], key: str, default: Optional[int], low: int, high: int) -> Optional[int]:
    raw = params.get(key)
    if raw is None or isinstance(raw, bool) or not isinstance(raw, int):
        return default
    return max(low, min(raw, high))


def _resolve_mode_and_shape(engine: str, raw_mode: Any) -> Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]:
    if raw_mode is None:
        mode = "logs" if engine == ENGINE_LOKI else "instant"
    elif isinstance(raw_mode, str) and raw_mode.strip():
        mode = raw_mode.strip().lower()
    else:
        return None, None, _err(f"mode must be one of {sorted(VALID_MODES)}.", code="telemetry_bad_mode", status=422)
    if mode not in VALID_MODES:
        return None, None, _err(f"mode must be one of {sorted(VALID_MODES)}.", code="telemetry_bad_mode", status=422)
    if mode == "logs" and engine != ENGINE_LOKI:
        return None, None, _err("mode='logs' is only supported for Loki datasources.", code="telemetry_bad_mode", status=422)
    shape_kind = "series" if mode == "range" else "table"
    return mode, shape_kind, None


async def _fetch_metadata_upstream(
    snapshot: DatasourceSnapshot,
    *,
    workspace_id: Any,
    user_id: Optional[int],
    agent_id: Any,
    unattended: bool,
    started: float,
) -> Tuple[Optional[Mapping[str, Any]], Optional[Dict[str, Any]]]:
    ext_source = f"telemetry:{snapshot.engine}"
    try:
        target = await materialize_target_async(snapshot)
        return await describe_datasource_metadata_async(target), None
    except (TelemetryHttpError, QueryScopeRefused, PageProblem) as exc:
        msg = exc.message if isinstance(exc, PageProblem) else str(exc)
        took_ms = int((time.monotonic() - started) * 1000)
        await _record_audit(
            workspace_id, user_id, agent_id, unattended, AUDIT_METRICS_LISTED,
            {"datasource_id": snapshot.connection_id, "engine": snapshot.engine, "agent_id": agent_id, "ok": False, "error_code": "telemetry_upstream_error", "took_ms": took_ms},
        )
        return None, _err(msg, code="telemetry_upstream_error", status=502, external_source=ext_source)


async def run_telemetry_list_metrics(
    workspace_id: Any,
    agent_id: Any,
    parameters: Mapping[str, Any],
    *,
    user_id: Optional[int] = None,
    unattended: bool = False,
) -> Dict[str, Any]:
    """Execute ``telemetry_list_metrics`` (D7 scoped metric names & label keys, zero raw values)."""
    started = time.monotonic()
    raw_ds_id, id_err = _extract_datasource_id(parameters)
    if id_err is not None:
        return id_err
    snapshot, err = await asyncio.to_thread(
        on_own_session, _resolve_snapshot_sync, workspace_id, agent_id, raw_ds_id,
        require_agent_read=False, explicit_only=unattended,
    )
    if err is not None or snapshot is None:
        return err or _err(AGENT_DATASOURCE_DENIED_GENERIC, code="telemetry_agent_denied", status=403)

    outline, upstream_err = await _fetch_metadata_upstream(
        snapshot, workspace_id=workspace_id, user_id=user_id, agent_id=agent_id, unattended=unattended, started=started
    )
    if upstream_err is not None or outline is None:
        return upstream_err or _err("Metadata probe failed.", code="telemetry_upstream_error", status=502)

    needle = str(parameters.get("search") or "").strip().lower()
    raw_metrics = [m for m in (outline.get("metric_names") or []) if not needle or needle in str(m).lower()]
    raw_labels = [k for k in (outline.get("label_keys") or []) if not needle or needle in str(k).lower()]
    metrics, labels, truncated = _clamp_metadata_lists(raw_metrics, raw_labels)
    took_ms = int((time.monotonic() - started) * 1000)
    await _record_audit(
        workspace_id, user_id, agent_id, unattended, AUDIT_METRICS_LISTED,
        {"datasource_id": snapshot.connection_id, "engine": snapshot.engine, "agent_id": agent_id, "ok": True, "metric_count": len(metrics), "took_ms": took_ms},
    )
    return {
        "success": True,
        EXTERNAL_SOURCE_KEY: f"telemetry:{snapshot.engine}",
        "datasource": {
            "id": snapshot.connection_id,
            "name": snapshot.name,
            "engine": snapshot.engine,
            "tenant_label": snapshot.tenant_label,
            "allow_agent_read": bool(snapshot.allow_agent_read),
        },
        "metrics": metrics,
        "labels": labels,
        "total_metrics": len(raw_metrics),
        "truncated": truncated,
        "values_hidden": True,
        "took_ms": took_ms,
    }


def _validate_query(parameters: Mapping[str, Any]) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    raw_query = parameters.get("query")
    if not isinstance(raw_query, str) or not raw_query.strip():
        return None, _err("query must be a non-empty PromQL or LogQL string.", code="telemetry_bad_query", status=422)
    query = raw_query.strip()
    if len(query) > MAX_QUERY_CHARS:
        return None, _err(f"query exceeds maximum length of {MAX_QUERY_CHARS} characters.", code="telemetry_bad_query", status=422)
    return query, None


async def _execute_query_upstream(
    snapshot: DatasourceSnapshot,
    *,
    query: str,
    shape_kind: str,
    mode: str,
    parameters: Mapping[str, Any],
    workspace_id: Any,
    user_id: Optional[int],
    agent_id: Any,
    unattended: bool,
    started: float,
) -> Tuple[Optional[Mapping[str, Any]], Optional[Dict[str, Any]]]:
    ext_source = f"telemetry:{snapshot.engine}"
    rng = _int_param(parameters, "range_seconds", DEFAULT_RANGE_SECONDS, 1, MAX_RANGE_SECONDS)
    step = _int_param(parameters, "step_seconds", None, 5, MAX_RANGE_SECONDS)
    limit = _int_param(parameters, "limit", MAX_ROWS, 1, MAX_ROWS)
    try:
        target = await materialize_target_async(snapshot)
        raw_data, _enforced = await query_datasource_async(
            target, query=query, shape_kind=shape_kind, range_seconds=rng, step_seconds=step, limit=limit
        )
        return raw_data, None
    except QueryScopeRefused as exc:
        took_ms = int((time.monotonic() - started) * 1000)
        await _record_audit(
            workspace_id, user_id, agent_id, unattended, AUDIT_QUERIED,
            {"datasource_id": snapshot.connection_id, "engine": snapshot.engine, "mode": mode, "agent_id": agent_id, "ok": False, "error_code": "telemetry_scope_refused", "took_ms": took_ms},
        )
        return None, _err(str(exc), code="telemetry_scope_refused", status=422)
    except (TelemetryHttpError, PageProblem) as exc:
        msg = exc.message if isinstance(exc, PageProblem) else str(exc)
        took_ms = int((time.monotonic() - started) * 1000)
        await _record_audit(
            workspace_id, user_id, agent_id, unattended, AUDIT_QUERIED,
            {"datasource_id": snapshot.connection_id, "engine": snapshot.engine, "mode": mode, "agent_id": agent_id, "ok": False, "error_code": "telemetry_upstream_error", "took_ms": took_ms},
        )
        return None, _err(msg, code="telemetry_upstream_error", status=502, external_source=ext_source)


def _query_response(snapshot: DatasourceSnapshot, mode: str, clamped: Dict[str, Any], truncated: bool, took_ms: int) -> Dict[str, Any]:
    return {
        "success": True,
        EXTERNAL_SOURCE_KEY: f"telemetry:{snapshot.engine}",
        "datasource": {
            "id": snapshot.connection_id,
            "name": snapshot.name,
            "engine": snapshot.engine,
            "tenant_label": snapshot.tenant_label,
        },
        "mode": mode,
        "data": clamped,
        "truncated": truncated,
        "took_ms": took_ms,
    }


async def run_telemetry_query(
    workspace_id: Any,
    agent_id: Any,
    parameters: Mapping[str, Any],
    *,
    user_id: Optional[int] = None,
    unattended: bool = False,
) -> Dict[str, Any]:
    """Execute ``telemetry_query`` (read-only tenant-enforced PromQL/LogQL Q&A gated by ``allow_agent_read``)."""
    started = time.monotonic()
    query, q_err = _validate_query(parameters)
    if q_err is not None or query is None:
        return q_err or _err("Invalid query.", code="telemetry_bad_query", status=422)
    raw_ds_id, id_err = _extract_datasource_id(parameters)
    if id_err is not None:
        return id_err
    snapshot, err = await asyncio.to_thread(
        on_own_session, _resolve_snapshot_sync, workspace_id, agent_id, raw_ds_id,
        require_agent_read=True, explicit_only=unattended,
    )
    if err is not None or snapshot is None:
        return err or _err(AGENT_DATASOURCE_DENIED_GENERIC, code="telemetry_agent_denied", status=403)
    mode, shape_kind, mode_err = _resolve_mode_and_shape(snapshot.engine, parameters.get("mode"))
    if mode_err is not None or mode is None or shape_kind is None:
        return mode_err or _err("Invalid query mode.", code="telemetry_bad_mode", status=422)
    raw_data, upstream_err = await _execute_query_upstream(
        snapshot, query=query, shape_kind=shape_kind, mode=mode, parameters=parameters,
        workspace_id=workspace_id, user_id=user_id, agent_id=agent_id, unattended=unattended, started=started,
    )
    if upstream_err is not None or raw_data is None:
        return upstream_err or _err("Telemetry query failed.", code="telemetry_upstream_error", status=502)
    clamped, truncated, count = _clamp_query_data(raw_data)
    took_ms = int((time.monotonic() - started) * 1000)
    await _record_audit(
        workspace_id, user_id, agent_id, unattended, AUDIT_QUERIED,
        {"datasource_id": snapshot.connection_id, "engine": snapshot.engine, "mode": mode, "agent_id": agent_id, "ok": True, "result_count": count, "truncated": truncated, "took_ms": took_ms},
    )
    return _query_response(snapshot, mode, clamped, truncated, took_ms)


__all__ = [
    "AGENT_READ_DISABLED_MSG",
    "AUDIT_METRICS_LISTED",
    "AUDIT_QUERIED",
    "MAX_LABELS_OUT",
    "MAX_METRICS_OUT",
    "MAX_OUTPUT_CHARS",
    "MAX_POINTS",
    "MAX_ROWS",
    "MAX_SERIES",
    "run_telemetry_list_metrics",
    "run_telemetry_query",
]
