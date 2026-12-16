"""PRD-311 Wave 3: handlers for ``telemetry_list_metrics`` and ``telemetry_query``.

Security & DPO invariants enforced here (in addition to surface/RBAC gates in ``runner.py``):
1. Per-agent datasource authorization checked BEFORE loading the datasource snapshot (zero oracle).
2. ``telemetry_query`` fails closed with 403 whenever ``snapshot.allow_agent_read`` is False (D7).
3. Short-lived DB read releases connection/transaction BEFORE external vault & telemetry HTTP I/O.
4. All queries run through ``query_datasource_async`` (PromQL/LogQL AST tenant enforcer + DNS-pinned egress).
5. Outputs are strictly bounded (<=25 rows, <=5 series, <=30 points/series, <=8000 chars) and tagged with
   ``EXTERNAL_SOURCE_KEY = f"telemetry:{engine}"`` so ``ToolResultFormatter.format_for_llm`` fences them.
6. Structured audit rows written via ``audit_workspace`` (never logging raw secrets or raw metric/log values).
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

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
MAX_METRICS_OUT = 100
MAX_LABELS_OUT = 50
MAX_TEXT_FIELD = 300

AUDIT_METRICS_LISTED = "telemetry_tool.metrics_listed"
AUDIT_QUERIED = "telemetry_tool.queried"
VALID_MODES = frozenset({"instant", "range", "logs"})

AGENT_READ_DISABLED_MSG = (
    "Conversational Q&A (allow_agent_read) is disabled for this telemetry datasource by workspace policy (D7). "
    "You can still visualize it with platform_show_dashboard_tile or dashboards, or ask a workspace admin to "
    "enable 'Allow agents to read query values in chat' under Tools."
)


def _err(message: str, *, code: str = "telemetry_error", status: int = 400) -> Dict[str, Any]:
    return {"success": False, "error": message, "error_code": code, "status": status}


def _parse_uuid(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return str(UUID(value.strip()))
    except ValueError:
        return None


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
) -> Tuple[Optional[DatasourceSnapshot], Optional[Dict[str, Any]]]:
    """Load & authorize datasource snapshot inside a short-lived DB session (closed before any HTTP I/O)."""
    agent = load_workspace_agent(db, workspace_id, agent_id)
    if agent is None:
        return None, _err(AGENT_DATASOURCE_DENIED_GENERIC, code="telemetry_agent_denied", status=403)

    ds_id = _parse_uuid(raw_ds_id)
    if raw_ds_id is not None and ds_id is None:
        return None, _err("datasource_id must be a valid UUID.", code="telemetry_bad_datasource_id", status=422)
    if ds_id is None:
        candidates = authorized_datasources_for_agent(db, workspace_id, agent)
        ds_id, auto_err = _auto_select_datasource(candidates, require_agent_read=require_agent_read)
        if auto_err is not None or ds_id is None:
            return None, auto_err
    elif not agent_can_use_telemetry_datasource(db, agent, ds_id):
        return None, _err(AGENT_DATASOURCE_DENIED_GENERIC, code="telemetry_agent_denied", status=403)

    try:
        snapshot = load_enabled_datasource_snapshot(db, workspace_id, ds_id)
    except PageProblem as exc:
        return None, _err(exc.message, code="telemetry_unavailable", status=exc.status)
    if require_agent_read and not snapshot.allow_agent_read:
        return None, _err(AGENT_READ_DISABLED_MSG, code="telemetry_agent_read_disabled", status=403)
    return snapshot, None


def _write_audit_sync(db: Any, workspace_id: Any, user_id: Optional[int], action: str, details: Dict[str, Any]) -> None:
    caller = PageCaller(workspace_id=workspace_id, user_id=user_id, role="editor")
    audit_workspace(db, caller, action, details)
    db.commit()


async def _record_audit(workspace_id: Any, user_id: Optional[int], action: str, details: Dict[str, Any]) -> None:
    try:
        await asyncio.to_thread(on_own_session, _write_audit_sync, workspace_id, user_id, action, details)
    except Exception:  # noqa: BLE001 — audit best-effort after read-only query; never leak internals
        logger.warning("[telemetry-tools] failed to write audit row for %s", action, exc_info=True)


def _clamp_str(val: Any, max_len: int = MAX_TEXT_FIELD) -> str:
    text = str(val or "")
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


def _clamp_rows(raw_rows: List[Any], total: Any) -> Tuple[Dict[str, Any], bool, int]:
    rows = [
        {k: (_clamp_str(v) if isinstance(v, str) else v) for k, v in row.items()}
        for row in raw_rows[:MAX_ROWS]
        if isinstance(row, Mapping)
    ]
    return {"rows": rows, "total": int(total if total is not None else len(raw_rows))}, len(raw_rows) > MAX_ROWS, len(rows)


def _clamp_series(raw_series: List[Any]) -> Tuple[Dict[str, Any], bool, int]:
    truncated = len(raw_series) > MAX_SERIES
    clamped: List[Dict[str, Any]] = []
    for item in raw_series[:MAX_SERIES]:
        if not isinstance(item, Mapping):
            continue
        pts = item.get("points") if isinstance(item.get("points"), list) else []
        if len(pts) > MAX_POINTS:
            truncated = True
            step = max(1, len(pts) // MAX_POINTS)
            pts = pts[::step][:MAX_POINTS]
        clamped.append({"label": _clamp_str(item.get("label"), 120), "points": pts})
    return {"series": clamped}, truncated, len(clamped)


def _shrink_to_char_budget(out: Dict[str, Any], truncated: bool) -> Tuple[Dict[str, Any], bool]:
    serialized = json.dumps(out, default=str, ensure_ascii=False)
    while len(serialized) > MAX_OUTPUT_CHARS:
        truncated = True
        if "rows" in out and len(out["rows"]) > 1:
            out["rows"] = out["rows"][: max(1, len(out["rows"]) // 2)]
        elif "series" in out and len(out["series"]) > 1:
            out["series"] = out["series"][: max(1, len(out["series"]) // 2)]
        elif "series" in out and out["series"] and len(out["series"][0].get("points", [])) > 2:
            for item in out["series"]:
                item["points"] = item["points"][: max(2, len(item["points"]) // 2)]
        else:
            break
        serialized = json.dumps(out, default=str, ensure_ascii=False)
    return out, truncated


def _clamp_query_data(data: Mapping[str, Any]) -> Tuple[Dict[str, Any], bool, int]:
    """Clamp shaped telemetry payload to hard caps (<=25 rows, <=5 series, <=30 points/series, <=8000 chars)."""
    if "rows" in data and isinstance(data["rows"], list):
        out, truncated, count = _clamp_rows(data["rows"], data.get("total"))
    elif "series" in data and isinstance(data["series"], list):
        out, truncated, count = _clamp_series(data["series"])
    elif "value" in data:
        val = data.get("value")
        out, truncated, count = {"value": val}, False, (1 if val is not None else 0)
    else:
        out, truncated, count = {}, False, 0
    out, truncated = _shrink_to_char_budget(out, truncated)
    return out, truncated, count


def _int_param(params: Mapping[str, Any], key: str, default: Optional[int], low: int, high: int) -> Optional[int]:
    raw = params.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        return default
    return max(low, min(raw, high))


def _resolve_mode_and_shape(engine: str, raw_mode: Any) -> Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]:
    mode = str(raw_mode).strip().lower() if isinstance(raw_mode, str) and raw_mode.strip() else (
        "logs" if engine == ENGINE_LOKI else "instant"
    )
    if mode not in VALID_MODES:
        return None, None, _err(f"mode must be one of {sorted(VALID_MODES)}.", code="telemetry_bad_mode", status=422)
    if mode == "logs" and engine != ENGINE_LOKI:
        return None, None, _err("mode='logs' is only supported for Loki datasources.", code="telemetry_bad_mode", status=422)
    shape_kind = "series" if mode == "range" else "table"
    return mode, shape_kind, None


async def run_telemetry_list_metrics(
    workspace_id: Any,
    agent_id: Any,
    parameters: Mapping[str, Any],
    *,
    user_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute ``telemetry_list_metrics`` (D7 scoped metric names & label keys, zero raw values)."""
    started = time.monotonic()
    snapshot, err = await asyncio.to_thread(
        on_own_session, _resolve_snapshot_sync, workspace_id, agent_id, parameters.get("datasource_id"), require_agent_read=False
    )
    if err is not None or snapshot is None:
        return err or _err(AGENT_DATASOURCE_DENIED_GENERIC, code="telemetry_agent_denied", status=403)

    try:
        target = await materialize_target_async(snapshot)
        outline = await describe_datasource_metadata_async(target)
    except (TelemetryHttpError, QueryScopeRefused, PageProblem) as exc:
        msg = exc.message if isinstance(exc, PageProblem) else str(exc)
        return _err(msg, code="telemetry_upstream_error", status=502)

    needle = str(parameters.get("search") or "").strip().lower()
    metrics = [m for m in outline.get("metric_names", []) if not needle or needle in m.lower()]
    labels = [k for k in outline.get("label_keys", []) if not needle or needle in k.lower()]
    took_ms = int((time.monotonic() - started) * 1000)

    await _record_audit(
        workspace_id,
        user_id,
        AUDIT_METRICS_LISTED,
        {
            "datasource_id": snapshot.connection_id,
            "engine": snapshot.engine,
            "agent_id": agent_id,
            "metric_count": len(metrics),
            "took_ms": took_ms,
        },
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
        "metrics": metrics[:MAX_METRICS_OUT],
        "labels": labels[:MAX_LABELS_OUT],
        "total_metrics": len(metrics),
        "truncated": len(metrics) > MAX_METRICS_OUT or len(labels) > MAX_LABELS_OUT,
        "values_hidden": True,
        "took_ms": took_ms,
    }


async def run_telemetry_query(
    workspace_id: Any,
    agent_id: Any,
    parameters: Mapping[str, Any],
    *,
    user_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute ``telemetry_query`` (read-only tenant-enforced PromQL/LogQL Q&A gated by ``allow_agent_read``)."""
    started = time.monotonic()
    raw_query = parameters.get("query")
    if not isinstance(raw_query, str) or not raw_query.strip():
        return _err("query must be a non-empty PromQL or LogQL string.", code="telemetry_bad_query", status=422)
    query = raw_query.strip()
    if len(query) > MAX_QUERY_CHARS:
        return _err(f"query exceeds maximum length of {MAX_QUERY_CHARS} characters.", code="telemetry_bad_query", status=422)

    snapshot, err = await asyncio.to_thread(
        on_own_session, _resolve_snapshot_sync, workspace_id, agent_id, parameters.get("datasource_id"), require_agent_read=True
    )
    if err is not None or snapshot is None:
        return err or _err(AGENT_DATASOURCE_DENIED_GENERIC, code="telemetry_agent_denied", status=403)

    mode, shape_kind, mode_err = _resolve_mode_and_shape(snapshot.engine, parameters.get("mode"))
    if mode_err is not None or mode is None or shape_kind is None:
        return mode_err or _err("Invalid query mode.", code="telemetry_bad_mode", status=422)

    rng = _int_param(parameters, "range_seconds", DEFAULT_RANGE_SECONDS, 1, MAX_RANGE_SECONDS)
    step = _int_param(parameters, "step_seconds", None, 5, MAX_RANGE_SECONDS)
    limit = _int_param(parameters, "limit", MAX_ROWS, 1, MAX_ROWS)

    try:
        target = await materialize_target_async(snapshot)
        raw_data, _enforced = await query_datasource_async(
            target, query=query, shape_kind=shape_kind, range_seconds=rng, step_seconds=step, limit=limit
        )
    except QueryScopeRefused as exc:
        return _err(str(exc), code="telemetry_scope_refused", status=422)
    except (TelemetryHttpError, PageProblem) as exc:
        msg = exc.message if isinstance(exc, PageProblem) else str(exc)
        return _err(msg, code="telemetry_upstream_error", status=502)

    clamped, truncated, count = _clamp_query_data(raw_data)
    took_ms = int((time.monotonic() - started) * 1000)
    await _record_audit(
        workspace_id,
        user_id,
        AUDIT_QUERIED,
        {
            "datasource_id": snapshot.connection_id,
            "engine": snapshot.engine,
            "mode": mode,
            "agent_id": agent_id,
            "result_count": count,
            "truncated": truncated,
            "took_ms": took_ms,
        },
    )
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


__all__ = [
    "AGENT_READ_DISABLED_MSG",
    "AUDIT_METRICS_LISTED",
    "AUDIT_QUERIED",
    "MAX_OUTPUT_CHARS",
    "MAX_POINTS",
    "MAX_ROWS",
    "MAX_SERIES",
    "run_telemetry_list_metrics",
    "run_telemetry_query",
]
