"""
Automatos Loki Query API — Log Search for SENTINEL

Proxies LogQL queries to Loki for agent-based log investigation.
Provides both raw LogQL pass-through and convenience parameters
that auto-build queries from workspace_id, service, level, etc.

Usage:
    from core.monitoring.automatos_logs_api import create_logs_router
    app.include_router(create_logs_router(), prefix="/api")
"""

import asyncio
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Optional
from urllib.error import URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from fastapi import APIRouter, Depends, HTTPException, Query

from config import config
from core.auth.super_admin import require_super_admin

logger = logging.getLogger(__name__)

# PRD-142 W3-S5 / G7 — env reads routed through config.
LOKI_URL = (config.LOKI_QUERY_URL or "").rstrip("/")

_LOKI_LABEL_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,63}$")
_RELATIVE_DURATION_RE = re.compile(r"^[0-9]{1,6}[smhdw]$")
_VALID_DIRECTIONS = frozenset({"backward", "forward"})
_MAX_LOKI_RESPONSE_BYTES = 10 * 1024 * 1024  # 10 MiB safety cap


def _escape_logql_value(value: str) -> str:
    """Escape a string value for safe interpolation inside a double-quoted LogQL literal."""
    cleaned = str(value).replace("\r", "").replace("\n", "").replace("\x00", "")
    return cleaned.replace("\\", "\\\\").replace('"', '\\"')


def _build_logql(
    query: Optional[str],
    service: Optional[str],
    level: Optional[str],
    workspace_id: Optional[str],
    error_fingerprint: Optional[str],
    request_id: Optional[str],
    module: Optional[str],
) -> str:
    """Build LogQL query from convenience parameters or pass through raw query."""
    if query:
        return query

    labels = []
    if service:
        labels.append(f'service="{_escape_logql_value(service)}"')
    if level:
        labels.append(f'level="{_escape_logql_value(level)}"')
    if module:
        labels.append(f'module="{_escape_logql_value(module)}"')

    label_selector = "{" + ", ".join(labels) + "}" if labels else '{service=~".+"}'

    pipeline = ["json"]
    if workspace_id:
        pipeline.append(f'ctx_ws="{_escape_logql_value(workspace_id)}"')
    if error_fingerprint:
        pipeline.append(f'err_fp="{_escape_logql_value(error_fingerprint)}"')
    if request_id:
        pipeline.append(f'ctx_rid="{_escape_logql_value(request_id)}"')

    return f"{label_selector} | " + " | ".join(pipeline)


def _parse_iso_or_relative(value: Optional[str], default_delta: timedelta) -> str:
    """Parse ISO8601 timestamp or validated relative duration as Loki query param."""
    if not value:
        dt = datetime.now(timezone.utc) - default_delta
        return str(int(dt.timestamp() * 1e9))
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return str(int(dt.timestamp() * 1e9))
    except (ValueError, AttributeError):
        if _RELATIVE_DURATION_RE.fullmatch(value):
            return value
        raise HTTPException(status_code=422, detail="Invalid timestamp or duration format") from None


def _validate_label_name(label_name: str) -> str:
    """Validate a Loki/Prometheus label name to prevent path traversal."""
    if not _LOKI_LABEL_RE.fullmatch(label_name or ""):
        raise HTTPException(status_code=422, detail="Invalid label name")
    return label_name


def _parse_loki_streams(loki_response: dict) -> list:
    results = []
    if not isinstance(loki_response, dict):
        return results
    data = loki_response.get("data")
    if not isinstance(data, dict) or data.get("resultType", "streams") != "streams":
        return results
    for stream in data.get("result", []):
        if not isinstance(stream, dict):
            continue
        labels = stream.get("stream", {})
        for pair in stream.get("values", []):
            if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                continue
            ts_ns, line = pair[0], pair[1]
            try:
                ts_iso = datetime.fromtimestamp(int(ts_ns) / 1e9, tz=timezone.utc).isoformat()
            except (ValueError, TypeError, OverflowError):
                continue
            entry = {"timestamp": ts_iso, "labels": labels, "line": line}
            try:
                entry["parsed"] = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                pass
            results.append(entry)
    return results


def _read_loki_url(req: Request, timeout: int) -> str:
    parsed = urlparse(req.full_url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported Loki URL scheme: {parsed.scheme!r}")
    with urlopen(req, timeout=timeout) as resp:
        raw = resp.read(_MAX_LOKI_RESPONSE_BYTES + 1)
        if len(raw) > _MAX_LOKI_RESPONSE_BYTES:
            raise ValueError("Loki response exceeded size cap")
        return raw.decode("utf-8")


async def _fetch_loki_json(url: str, *, timeout: int, error_label: str) -> dict:
    try:
        req = Request(url, method="GET")
        loop = asyncio.get_running_loop()
        resp_body = await loop.run_in_executor(None, _read_loki_url, req, timeout)
        return json.loads(resp_body)
    except URLError as exc:
        logger.error("%s failed: %s", error_label, exc)
        raise HTTPException(status_code=502, detail=f"{error_label} failed") from None
    except Exception as exc:  # noqa: BLE001
        logger.error("%s error: %s", error_label, exc)
        raise HTTPException(status_code=502, detail=f"{error_label} failed") from None


def create_logs_router() -> APIRouter:
    """Create the logs query router (super-admin only — PRD-172 F007)."""
    router = APIRouter(tags=["logs"], dependencies=[Depends(require_super_admin)])

    @router.get("/logs/query")
    async def query_logs(
        query: Optional[str] = Query(None, description="Raw LogQL query"),
        service: Optional[str] = Query(None, description="Filter by service label"),
        level: Optional[str] = Query(None, description="Filter by log level"),
        workspace_id: Optional[str] = Query(None, description="Filter by workspace ID"),
        error_fingerprint: Optional[str] = Query(None, description="Filter by error fingerprint"),
        request_id: Optional[str] = Query(None, description="Filter by request ID"),
        module: Optional[str] = Query(None, description="Filter by module"),
        start: Optional[str] = Query(None, description="Start time (ISO8601 or relative)"),
        end: Optional[str] = Query(None, description="End time (ISO8601 or relative)"),
        limit: int = Query(100, ge=1, le=1000, description="Max entries to return"),
        direction: str = Query("backward", description="Sort direction: backward or forward"),
    ):
        if direction not in _VALID_DIRECTIONS:
            raise HTTPException(status_code=422, detail="direction must be 'backward' or 'forward'")

        logql = _build_logql(query, service, level, workspace_id, error_fingerprint, request_id, module)
        start_ns = _parse_iso_or_relative(start, timedelta(hours=1))
        end_ns = _parse_iso_or_relative(end, timedelta(seconds=0))
        params = {
            "query": logql,
            "start": start_ns,
            "end": end_ns,
            "limit": str(limit),
            "direction": direction,
        }
        loki_url = f"{LOKI_URL}/loki/api/v1/query_range?{urlencode(params)}"
        loki_response = await _fetch_loki_json(loki_url, timeout=10, error_label="Loki query")
        results = _parse_loki_streams(loki_response)
        return {
            "status": "ok",
            "query": logql,
            "results": results,
            "stats": {
                "entries_returned": len(results),
                "loki_status": loki_response.get("status", "unknown") if isinstance(loki_response, dict) else "unknown",
            },
        }

    @router.get("/logs/labels")
    async def list_labels():
        """List available Loki label names (super-admin only)."""
        return await _fetch_loki_json(f"{LOKI_URL}/loki/api/v1/labels", timeout=5, error_label="Loki labels query")

    @router.get("/logs/label/{label_name}/values")
    async def label_values(label_name: str):
        """List values for a specific Loki label (super-admin only)."""
        safe_label = _validate_label_name(label_name)
        return await _fetch_loki_json(
            f"{LOKI_URL}/loki/api/v1/label/{safe_label}/values",
            timeout=5,
            error_label="Loki label values query",
        )

    return router
