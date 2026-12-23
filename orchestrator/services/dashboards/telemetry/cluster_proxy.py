"""PRD-309 Wave 2 / ENT-021 D-193: Locked Enterprise cluster telemetry proxy defaults & validation.

Prevents SSRF token exfiltration and cross-workspace namespace escalation when
``auth_mode == "cluster_proxy"``:
- Fail-closed 422 unless BOTH ``TELEMETRY_PROXY_URL`` and ``TELEMETRY_PROXY_AUTH_FILE`` are set.
- ``base_url`` is server-locked to ``TELEMETRY_PROXY_URL`` (never caller-overrideable).
- ``tenant_label`` is server-locked to the platform label (default ``"namespace"``).
- ``tenant_values`` must be a non-empty subset of the workspace's platform-allowed namespaces.
- ``credential_id`` and inline ``credential`` must be omitted/NULL.

Each run checks the datasource again (``check_namespaces_now_sync`` / ``_async``): its label and namespaces against
those the workspace may read now, the proxy's answer kept ``TELEMETRY_PROXY_NAMESPACES_CACHE_SECONDS``. A namespace
taken away since the datasource was saved is no longer read (``NamespacesGone``: its feeds' stored figures are
cleared, ``feed_claims.store_outcome``), and when the proxy gives no answer nothing is read (a plain refusal: a run that
failed, which keeps the last figures, as any failed run does).
"""
from __future__ import annotations

import json
import logging
import time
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

# ``answered``: whether an answer was had (the static list, or a well-formed or refusing reply from the proxy). An
# answer that allows nothing is ``available`` False and ``answered`` True; nobody answering leaves both False.
_UNAVAILABLE: Dict[str, Any] = {
    "available": False,
    "answered": False,
    "engine": "prometheus",
    "base_url": None,
    "tenant_label": None,
    "allowed_tenant_values": [],
}


# The proxy's status for a workspace it refuses: an answer, that the workspace may read no namespace.
PROXY_REFUSES = 403

NAMESPACES_GONE = ("This datasource reads cluster namespaces this workspace may no longer read, so nothing was read. "
                   "Choose its namespaces again on the Datasources page.")
NAMESPACES_UNKNOWN = ("The cluster's telemetry proxy did not say which namespaces this workspace may read, so nothing "
                      "was read. It is asked again at the next run.")


class NamespacesGone(PageProblem):
    """A definite answer: the datasource's namespaces are not all the workspace's now (not a check that failed)."""

    def __init__(self) -> None:
        super().__init__(UNFIT, NAMESPACES_GONE)


# The proxy's answers, by workspace: (when it was read, by ``time.monotonic``, the answer).
_ANSWERED: Dict[str, Tuple[float, Dict[str, Any]]] = {}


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
        return []
    return sorted({str(v).strip() for v in values if str(v).strip()})


def _parse_proxy_namespaces_response(payload: Any) -> Tuple[str, Optional[List[str]]]:
    """The proxy's label and namespaces; ``None`` namespaces for a reply that is not the proxy's shape."""
    default_label = (getattr(config, "TELEMETRY_PROXY_TENANT_LABEL", "") or "namespace").strip() or "namespace"
    if not isinstance(payload, dict):
        return default_label, None
    label = str(payload.get("tenant_label") or default_label).strip() or default_label
    key = "allowed_namespaces" if "allowed_namespaces" in payload else "namespaces"
    raw_ns = payload.get(key)
    if not isinstance(raw_ns, list):
        return label, None
    cleaned = sorted({str(v).strip() for v in raw_ns if str(v).strip()})
    return label, cleaned


def _defaults_payload(label: str, allowed: List[str], *, answered: bool = True) -> Dict[str, Any]:
    """The defaults of an answer that allows ``allowed``; with nothing allowed, not ``available``."""
    if not allowed:
        return dict(_UNAVAILABLE, answered=answered)
    return {
        "available": True,
        "answered": True,
        "engine": "prometheus",
        "base_url": config.TELEMETRY_PROXY_URL.rstrip("/"),
        "tenant_label": label,
        "allowed_tenant_values": allowed,
    }


def _proxy_answer(payload: Any) -> Dict[str, Any]:
    """The defaults of the proxy's reply: an answer when well-formed (an empty list allows nothing), else none."""
    label, allowed = _parse_proxy_namespaces_response(payload)
    if allowed is None:
        logger.warning("The cluster telemetry proxy's namespaces reply is not in its shape; read as no answer")
        return dict(_UNAVAILABLE)
    return _defaults_payload(label, allowed)


def _failed_answer(label: str, exc: TelemetryHttpError) -> Dict[str, Any]:
    """The defaults of a request that failed: the proxy refusing the workspace answers that nothing is allowed;
    any other failure is no answer."""
    if exc.status_code == PROXY_REFUSES:
        return _defaults_payload(label, [])
    logger.debug("Cluster telemetry proxy defaults lookup unavailable: %s", exc)
    return dict(_UNAVAILABLE)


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
        return _failed_answer(default_label, exc)
    return _proxy_answer(payload)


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
        return _failed_answer(default_label, exc)
    return _proxy_answer(payload)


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


def _kept(workspace_id: Any) -> Optional[Dict[str, Any]]:
    """The proxy's answer for the workspace while it is younger than the cache's seconds, else None."""
    kept = _ANSWERED.get(str(workspace_id))
    ttl = int(config.TELEMETRY_PROXY_NAMESPACES_CACHE_SECONDS)
    if kept is None or time.monotonic() - kept[0] >= ttl:
        return None
    return kept[1]


def _keep(workspace_id: Any, defaults: Dict[str, Any]) -> Dict[str, Any]:
    """Keep an answer, also one allowing nothing (a static list is read anew each time, and costs nothing)."""
    if defaults.get("answered") and _static_workspace_namespaces(workspace_id) is None:
        _ANSWERED[str(workspace_id)] = (time.monotonic(), defaults)
    return defaults


def _check_against(defaults: Dict[str, Any], tenant_label: str, tenant_values: Sequence[str]) -> None:
    """Refuse a run whose label or namespaces are not the workspace's now (``NamespacesGone``, also when the answer
    allows none); refuse too when nobody answered (``NAMESPACES_UNKNOWN``)."""
    if not defaults.get("answered"):
        raise PageProblem(UNFIT, NAMESPACES_UNKNOWN)
    if not defaults.get("available"):
        raise NamespacesGone()
    allowed = set(defaults.get("allowed_tenant_values") or ())
    wanted = {str(value).strip() for value in tenant_values}
    if (tenant_label or "").strip() != str(defaults.get("tenant_label")) or not wanted or not wanted <= allowed:
        raise NamespacesGone()


def check_namespaces_now_sync(workspace_id: Any, tenant_label: str, tenant_values: Sequence[str]) -> None:
    """Before a cluster datasource is read: its namespaces are still the workspace's (module docstring)."""
    defaults = _kept(workspace_id) or _keep(workspace_id, get_cluster_proxy_defaults_sync(workspace_id))
    _check_against(defaults, tenant_label, tenant_values)


async def check_namespaces_now_async(workspace_id: Any, tenant_label: str, tenant_values: Sequence[str]) -> None:
    """``check_namespaces_now_sync``, asking the proxy without holding the event loop."""
    defaults = _kept(workspace_id) or _keep(workspace_id, await get_cluster_proxy_defaults_async(workspace_id))
    _check_against(defaults, tenant_label, tenant_values)
