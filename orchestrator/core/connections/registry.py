"""PRD-322 Wave 1 (US-103) — Unified read-only connections registry orchestrator."""
from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core import editions
from core.connections.silos import (
    project_composio_and_cloud_sync,
    project_databases_codegraph_and_channels,
    project_managed_credentials,
    project_sandboxes_and_cli_hosts,
    project_telemetry_datasources,
    project_tool_configs,
)


class ConnectionRecord(BaseModel):
    """One projected external connection record (PRD-318 D8/D12 role-safe)."""

    id: str
    name: str
    display_name: str
    domain_category: str
    capabilities: List[str]
    provider_kind: str
    status: str
    source_silo: str
    scope_tier: Optional[str] = None
    alias: Optional[str] = None
    can_manage: bool = False
    metadata: Optional[Dict[str, Any]] = None


class ConnectionSuggestion(BaseModel):
    """Auto-detected connection suggestion (returned ONLY to workspace:manage callers)."""

    suggestion_id: str
    name: str
    display_name: str
    domain_category: str
    provider_kind: str
    capabilities: List[str]
    one_click: bool = True
    action_label: str
    reason: str
    prefill: Optional[Dict[str, Any]] = None


class ConnectionsListResponse(BaseModel):
    """Response payload for ``GET /api/v1/connections``."""

    workspace_id: str
    edition: str
    composio_enabled: bool
    total: int
    silo_counts: Dict[str, int] = Field(default_factory=dict)
    connections: List[ConnectionRecord]
    suggestions: List[ConnectionSuggestion] = Field(default_factory=list)


def _matches_filters(
    item: Dict[str, Any],
    *,
    category: Optional[str],
    capability: Optional[str],
    provider: Optional[str],
) -> bool:
    if category and item["domain_category"].lower() != category.strip().lower():
        return False
    if capability and capability.strip().lower() not in [c.lower() for c in item["capabilities"]]:
        return False
    if provider and item["provider_kind"].lower() != provider.strip().lower():
        return False
    return True


def _cluster_prometheus_suggestion(
    probe: Optional[Dict[str, Any]],
) -> Optional[ConnectionSuggestion]:
    if not probe or not probe.get("available"):
        return None
    return ConnectionSuggestion(
        suggestion_id="auto:cluster_prometheus",
        name="cluster_prometheus",
        display_name="Cluster Prometheus (Auto-Detected)",
        domain_category="observability",
        provider_kind="automatos_native",
        capabilities=["data_source"],
        one_click=True,
        action_label="Connect Cluster Prometheus",
        reason="Local Kubernetes telemetry proxy detected for this workspace.",
        prefill={
            "engine": probe.get("engine", "prometheus"),
            "auth_mode": "cluster_proxy",
            "base_url": probe.get("base_url"),
            "tenant_label": probe.get("tenant_label", "namespace"),
            "tenant_values": list(probe.get("allowed_tenant_values") or []),
        },
    )


def list_workspace_connections(
    db: Session,
    workspace_id: UUID,
    *,
    viewer_user_id: Optional[int],
    can_manage: bool,
    category: Optional[str] = None,
    capability: Optional[str] = None,
    provider: Optional[str] = None,
    edition_override: Optional[str] = None,
    cluster_proxy_probe: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
) -> ConnectionsListResponse:
    """Project all non-LLM workspace connections with zero DB writes and strict role redaction."""
    caps = editions.capabilities_for(edition_override) if edition_override else editions.current()
    composio_enabled = bool(caps.calls_composio)

    raw_items: List[Dict[str, Any]] = []
    if composio_enabled:
        raw_items.extend(project_composio_and_cloud_sync(db, workspace_id, can_manage=can_manage))
    raw_items.extend(project_tool_configs(db, workspace_id, can_manage=can_manage))
    telemetry_items, has_cluster_proxy = project_telemetry_datasources(db, workspace_id, can_manage=can_manage)
    raw_items.extend(telemetry_items)
    raw_items.extend(
        project_sandboxes_and_cli_hosts(
            db, workspace_id, viewer_user_id=viewer_user_id, can_manage=can_manage
        )
    )
    raw_items.extend(project_managed_credentials(db, workspace_id, can_manage=can_manage))
    raw_items.extend(project_databases_codegraph_and_channels(db, workspace_id, can_manage=can_manage))

    filtered = [
        item for item in raw_items
        if _matches_filters(item, category=category, capability=capability, provider=provider)
    ]
    counts = dict(Counter(item["source_silo"] for item in filtered))

    suggestions: List[ConnectionSuggestion] = []
    # Cluster Prometheus auto-detection runs and returns ONLY for workspace:manage callers.
    if can_manage and not has_cluster_proxy and cluster_proxy_probe is not None:
        suggestion = _cluster_prometheus_suggestion(cluster_proxy_probe())
        if suggestion is not None and _matches_filters(
            suggestion.model_dump(), category=category, capability=capability, provider=provider
        ):
            suggestions.append(suggestion)

    edition_name = (edition_override or editions.current_name()).strip().lower()
    return ConnectionsListResponse(
        workspace_id=str(workspace_id),
        edition=edition_name,
        composio_enabled=composio_enabled,
        total=len(filtered),
        silo_counts=counts,
        connections=[ConnectionRecord(**item) for item in filtered],
        suggestions=suggestions,
    )
