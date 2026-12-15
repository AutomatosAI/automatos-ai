"""PRD-309 Wave 2 / ENT-021 D-193: Locked Enterprise cluster telemetry proxy defaults & validation.

Prevents SSRF token exfiltration and cross-workspace namespace escalation when
``auth_mode == "cluster_proxy"``:
- Fail-closed 422 unless BOTH ``TELEMETRY_PROXY_URL`` and ``TELEMETRY_PROXY_AUTH_FILE`` are set.
- ``base_url`` is server-locked to ``TELEMETRY_PROXY_URL`` (never caller-overrideable).
- ``tenant_label`` is server-locked to the platform label (default ``"namespace"``).
- ``tenant_values`` must be a non-empty subset of the workspace's platform-allowed namespaces.
- ``credential_id`` and inline ``credential`` must be omitted/NULL.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from config import config
from services.dashboards.telemetry.http_client import (
    TelemetryHttpError,
    build_auth_headers,
    telemetry_get_json_async,
    telemetry_get_json_sync,
)
from services.module_host.module_pages import UNFIT, PageProblem

logger = logging.getLogger(__name__)

_UNAVAILABLE: Dict[str, Any] = {
    "available": False,
    "engine": "prometheus",
    "base_url": None,
    "tenant_label": None,
    "allowed_tenant_values": [],
}


def cluster_proxy_configured() -> bool:
    """True only when both the locked proxy URL and ESO-mounted auth file path are set."""
    return bool(
        (getattr(config, "TELEMETRY_PROXY_URL", "") or "").strip()
        and (getattr(config, "TELEMETRY_PROXY_AUTH_FILE", "") or "").strip()
    )


def _static_workspace_namespaces(workspace_id: Any) -> Optional[List[str]]:
    raw = (getattr(config, "TELEMETRY_PROXY_ALLOWED_WORKSPACES", "") or "").strip()
    if not raw:
        return None
    try:
        mapping = json.loads(raw)
    except ValueError:
        logger.warning("TELEMETRY_PROXY_ALLOWED_WORKSPACES is not valid JSON; ignoring static hint")
        return None
    if not isinstance(mapping, dict):
        return None
    values = mapping.get(str(workspace_id))
    if not isinstance(values, list):
        return None
    cleaned = sorted({str(v).strip() for v in values if str(v).strip()})
    return cleaned or None


def _parse_proxy_namespaces_response(payload: Any) -> Tuple[str, List[str]]:
    default_label = (getattr(config, "TELEMETRY_PROXY_TENANT_LABEL", "") or "namespace").strip() or "namespace"
    if not isinstance(payload, dict):
        return default_label, []
    label = str(payload.get("tenant_label") or default_label).strip() or default_label
    raw_ns = payload.get("allowed_namespaces") or payload.get("namespaces") or []
    if not isinstance(raw_ns, list):
        return label, []
    cleaned = sorted({str(v).strip() for v in raw_ns if str(v).strip()})
    return label, cleaned


def _defaults_payload(label: str, allowed: List[str]) -> Dict[str, Any]:
    if not allowed:
        return dict(_UNAVAILABLE)
    return {
        "available": True,
        "engine": "prometheus",
        "base_url": config.TELEMETRY_PROXY_URL.rstrip("/"),
        "tenant_label": label,
        "allowed_tenant_values": allowed,
    }


def get_cluster_proxy_defaults_sync(workspace_id: Any) -> Dict[str, Any]:
    """Return locked cluster telemetry defaults for ``workspace_id`` (synchronous)."""
    if not cluster_proxy_configured() or workspace_id is None:
        return dict(_UNAVAILABLE)
    default_label = (getattr(config, "TELEMETRY_PROXY_TENANT_LABEL", "") or "namespace").strip() or "namespace"
    static_ns = _static_workspace_namespaces(workspace_id)
    if static_ns is not None:
        return _defaults_payload(default_label, static_ns)
    try:
        headers = build_auth_headers(
            "cluster_proxy", None, workspace_id=str(workspace_id), base_url=config.TELEMETRY_PROXY_URL
        )
        payload = telemetry_get_json_sync(
            config.TELEMETRY_PROXY_URL,
            "/api/v1/workspaces/current/namespaces",
            [],
            headers=headers,
        )
    except TelemetryHttpError as exc:
        logger.debug("Cluster telemetry proxy defaults lookup unavailable: %s", exc)
        return dict(_UNAVAILABLE)
    label, allowed = _parse_proxy_namespaces_response(payload)
    return _defaults_payload(label, allowed)


async def get_cluster_proxy_defaults_async(workspace_id: Any) -> Dict[str, Any]:
    """Return locked cluster telemetry defaults for ``workspace_id`` (asynchronous)."""
    if not cluster_proxy_configured() or workspace_id is None:
        return dict(_UNAVAILABLE)
    default_label = (getattr(config, "TELEMETRY_PROXY_TENANT_LABEL", "") or "namespace").strip() or "namespace"
    static_ns = _static_workspace_namespaces(workspace_id)
    if static_ns is not None:
        return _defaults_payload(default_label, static_ns)
    try:
        headers = build_auth_headers(
            "cluster_proxy", None, workspace_id=str(workspace_id), base_url=config.TELEMETRY_PROXY_URL
        )
        payload = await telemetry_get_json_async(
            config.TELEMETRY_PROXY_URL,
            "/api/v1/workspaces/current/namespaces",
            [],
            headers=headers,
        )
    except TelemetryHttpError as exc:
        logger.debug("Cluster telemetry proxy defaults lookup unavailable: %s", exc)
        return dict(_UNAVAILABLE)
    label, allowed = _parse_proxy_namespaces_response(payload)
    return _defaults_payload(label, allowed)


def validate_cluster_proxy_binding(
    workspace_id: Any,
    *,
    engine: str,
    base_url: str,
    tenant_label: str,
    tenant_values: Sequence[str],
    credential_id: Optional[int],
    credential: Optional[str],
    defaults: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str, List[str]]:
    """Enforce server-locked ``cluster_proxy`` invariants (raises 422 ``PageProblem`` on violation)."""
    if not cluster_proxy_configured():
        raise PageProblem(
            UNFIT,
            "auth_mode='cluster_proxy' is unavailable because TELEMETRY_PROXY_URL or TELEMETRY_PROXY_AUTH_FILE is not configured.",
        )
    if credential_id is not None or (credential is not None and str(credential).strip()):
        raise PageProblem(UNFIT, "auth_mode='cluster_proxy' uses the cluster-mounted proxy token; omit credential and credential_id.")
    if engine != "prometheus":
        raise PageProblem(UNFIT, "auth_mode='cluster_proxy' currently supports the 'prometheus' engine only.")

    resolved_defaults = defaults if defaults is not None else get_cluster_proxy_defaults_sync(workspace_id)
    if not resolved_defaults.get("available"):
        raise PageProblem(UNFIT, "This workspace has no platform-configured cluster telemetry namespaces.")

    locked_url = str(resolved_defaults["base_url"]).rstrip("/")
    if (base_url or "").strip().rstrip("/") != locked_url:
        raise PageProblem(UNFIT, "auth_mode='cluster_proxy' locks base_url to the platform TELEMETRY_PROXY_URL.")

    locked_label = str(resolved_defaults["tenant_label"])
    if (tenant_label or "").strip() != locked_label:
        raise PageProblem(UNFIT, f"auth_mode='cluster_proxy' locks tenant_label to '{locked_label}'.")

    allowed = set(resolved_defaults["allowed_tenant_values"])
    requested = [str(v).strip() for v in (tenant_values or []) if str(v).strip()]
    if not requested or not set(requested).issubset(allowed):
        raise PageProblem(
            UNFIT,
            "tenant_values for auth_mode='cluster_proxy' must be a non-empty subset of this workspace's allowed cluster namespaces.",
        )
    return locked_url, locked_label, sorted(set(requested))
