"""PRD-327 Wave 1 (US-101) — Unified Deploy Target provider registry and workspace query façade.

Unifies active cloud hosting ``Credential`` rows matching registered hosting providers and
outbound ``PdlcClusterAgent`` rows into one workspace-scoped query & probe surface without
requiring database schema migrations.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.credentials.encryption import get_encryption_service
from core.credentials.external_sources import SOURCE_INTERNAL
from core.credentials.resolver import resolve_credential_row_sync
from core.models.credentials import Credential, CredentialType
from core.models.pdlc_clusters import (
    CLUSTER_STATUS_ONLINE,
    PdlcClusterAgent,
)
from services.deploy_targets.aws_amplify_hosting import AwsAmplifyHostingProvider
from services.deploy_targets.firebase_provider import FirebaseHostingProvider
from services.deploy_targets.protocol import (
    CLUSTER_AGENT_PROVIDER_ID,
    KIND_CLOUD_HOSTING,
    KIND_CLUSTER_AGENT,
    DeployTargetProvider,
    DeployTargetSummary,
    ProbeResult,
    ProviderDescriptor,
)

logger = logging.getLogger(__name__)

CLUSTER_AGENT_CONNECT_HREF = "/pdlc/targets?connect=cluster"

_HOSTING_PROVIDERS: Dict[str, DeployTargetProvider] = {}


def register_hosting_provider(provider: DeployTargetProvider) -> None:
    """Register (or replace) a cloud hosting ``DeployTargetProvider`` by its ``provider_id``."""
    pid = str(provider.provider_id or "").strip().lower()
    if not pid:
        raise ValueError("DeployTargetProvider.provider_id must be non-empty.")
    _HOSTING_PROVIDERS[pid] = provider


def unregister_hosting_provider(provider_id: str) -> None:
    """Remove a registered hosting provider by ID (primarily for isolated test cleanup)."""
    _HOSTING_PROVIDERS.pop(str(provider_id or "").strip().lower(), None)


def get_hosting_provider(provider_id: str) -> Optional[DeployTargetProvider]:
    """Return the registered hosting provider for ``provider_id``, or ``None``."""
    return _HOSTING_PROVIDERS.get(str(provider_id or "").strip().lower())


def list_hosting_provider_ids() -> Tuple[str, ...]:
    """Return all registered cloud hosting provider IDs in registration order."""
    return tuple(_HOSTING_PROVIDERS.keys())


def is_hosting_provider(provider_id: Optional[str]) -> bool:
    """Return True when ``provider_id`` is a registered cloud hosting deploy target provider."""
    if not provider_id:
        return False
    return str(provider_id).strip().lower() in _HOSTING_PROVIDERS


def list_provider_descriptors() -> List[ProviderDescriptor]:
    """Return catalog descriptors for all registered hosting providers plus Cluster Agents."""
    descriptors: List[ProviderDescriptor] = [
        ProviderDescriptor(
            provider_id=p.provider_id,
            display_name=p.display_name,
            kind=p.kind,
            supports_static_bundle=bool(p.supports_static_bundle),
            connect_href=str(getattr(p, "connect_href", "") or f"/tools?capability=deploy_target&connect={p.provider_id}"),
        )
        for p in _HOSTING_PROVIDERS.values()
    ]
    descriptors.append(
        ProviderDescriptor(
            provider_id=CLUSTER_AGENT_PROVIDER_ID,
            display_name="Kubernetes Cluster Agent",
            kind=KIND_CLUSTER_AGENT,
            supports_static_bundle=False,
            connect_href=CLUSTER_AGENT_CONNECT_HREF,
        )
    )
    return descriptors


def _safe_decrypt_internal_metadata(cred: Credential) -> Optional[Dict[str, Any]]:
    """Best-effort decrypt of internal credentials for non-secret summary fields (never dials network)."""
    source_kind = getattr(cred, "source_kind", SOURCE_INTERNAL) or SOURCE_INTERNAL
    raw_enc = getattr(cred, "encrypted_data", None)
    if source_kind != SOURCE_INTERNAL or not raw_enc:
        return None
    try:
        data = get_encryption_service().decrypt_dict(raw_enc)
        return dict(data) if isinstance(data, Mapping) else None
    except (ValueError, TypeError, RuntimeError):
        logger.debug("Skipping metadata decrypt for credential #%s during target listing", getattr(cred, "id", "?"))
        return None


def _summarize_cluster_agent(agent: PdlcClusterAgent) -> DeployTargetSummary:
    """Convert a ``PdlcClusterAgent`` row into a unified secret-free ``DeployTargetSummary``."""
    from services.pdlc.cluster_agent_policy import serialize_cluster_agent

    data = serialize_cluster_agent(agent)
    return DeployTargetSummary(
        id=data["id"],
        provider=CLUSTER_AGENT_PROVIDER_ID,
        kind=KIND_CLUSTER_AGENT,
        name=str(data["name"]),
        status=str(data["status"]),
        region_or_location=str(data["cluster_slug"]),
        url_or_endpoint=None,
        capabilities=tuple(data["capabilities"]),
        metadata={
            "cluster_slug": data["cluster_slug"],
            "allowed_namespaces": data["allowed_namespaces"],
            "sandbox_namespace": data["sandbox_namespace"],
            "managed_secret_names": data["managed_secret_names"],
            "key_id": data["key_id"],
            "agent_version": data["agent_version"],
            "rotation_requested": data["rotation_requested"],
            "last_heartbeat_at": data["last_heartbeat_at"],
            "revoked_at": data["revoked_at"],
        },
        created_at=data["created_at"],
        updated_at=data["updated_at"],
    )


def _list_hosting_targets(
    db: Session,
    workspace_id: UUID,
    *,
    provider_filter: Optional[str] = None,
) -> List[DeployTargetSummary]:
    provider_ids = list_hosting_provider_ids()
    if not provider_ids:
        return []
    if provider_filter and provider_filter not in provider_ids:
        return []
    allowed = (provider_filter,) if provider_filter else provider_ids
    rows = (
        db.query(Credential, CredentialType.name)
        .join(CredentialType, CredentialType.id == Credential.credential_type_id)
        .filter(
            Credential.workspace_id == workspace_id,
            Credential.is_active.is_(True),
            CredentialType.name.in_(allowed),
        )
        .order_by(Credential.updated_at.desc(), Credential.id.desc())
        .all()
    )
    summaries: List[DeployTargetSummary] = []
    for cred, type_name in rows:
        provider = get_hosting_provider(type_name)
        if provider is None:
            continue
        cred_data = _safe_decrypt_internal_metadata(cred)
        summaries.append(provider.summarize_credential(cred, cred_data=cred_data))
    return summaries


def _list_cluster_targets(
    db: Session,
    workspace_id: UUID,
    *,
    provider_filter: Optional[str] = None,
) -> List[DeployTargetSummary]:
    if provider_filter and provider_filter != CLUSTER_AGENT_PROVIDER_ID:
        return []
    agents = (
        db.query(PdlcClusterAgent)
        .filter(PdlcClusterAgent.workspace_id == workspace_id)
        .order_by(PdlcClusterAgent.created_at.desc(), PdlcClusterAgent.id.desc())
        .all()
    )
    return [_summarize_cluster_agent(agent) for agent in agents]


def list_workspace_deploy_targets(
    db: Session,
    workspace_id: UUID,
    *,
    provider: Optional[str] = None,
    kind: Optional[str] = None,
) -> List[DeployTargetSummary]:
    """Return all workspace-scoped deploy targets (cloud hosting + cluster agents) in one sorted list."""
    clean_provider = str(provider or "").strip().lower() or None
    clean_kind = str(kind or "").strip().lower() or None
    targets: List[DeployTargetSummary] = []
    if clean_kind in (None, KIND_CLOUD_HOSTING):
        targets.extend(_list_hosting_targets(db, workspace_id, provider_filter=clean_provider))
    if clean_kind in (None, KIND_CLUSTER_AGENT):
        targets.extend(_list_cluster_targets(db, workspace_id, provider_filter=clean_provider))
    targets.sort(key=lambda item: (0 if item.kind == KIND_CLOUD_HOSTING else 1, item.name.lower(), item.id))
    return targets


def _parse_target_identifier(raw_target_id: str) -> Tuple[Optional[int], Optional[UUID]]:
    cleaned = str(raw_target_id or "").strip()
    if not cleaned:
        return None, None
    if cleaned.isdigit():
        parsed_int = int(cleaned)
        return (parsed_int if parsed_int > 0 else None), None
    try:
        return None, UUID(cleaned)
    except (ValueError, TypeError):
        return None, None


def _probe_cluster_agent(agent: PdlcClusterAgent) -> ProbeResult:
    from services.pdlc.cluster_agent_policy import serialize_cluster_agent

    data = serialize_cluster_agent(agent)
    status_val = str(data["status"])
    ok = status_val == CLUSTER_STATUS_ONLINE
    heartbeat = data["last_heartbeat_at"]
    if ok:
        hb_suffix = f" (last heartbeat {heartbeat})" if heartbeat else ""
        message = f"Cluster agent '{data['cluster_slug']}' is online{hb_suffix}."
    else:
        message = f"Cluster agent '{data['cluster_slug']}' status is '{status_val}'."
    return ProbeResult(
        target_id=data["id"],
        provider=CLUSTER_AGENT_PROVIDER_ID,
        kind=KIND_CLUSTER_AGENT,
        ok=ok,
        status=status_val,
        message=message,
        details={
            "cluster_slug": data["cluster_slug"],
            "last_heartbeat_at": heartbeat,
            "agent_version": data["agent_version"],
            "allowed_namespaces": data["allowed_namespaces"],
            "key_id": data["key_id"],
            "capabilities": data["capabilities"],
        },
    )


def _fetch_hosting_cred_and_data_sync(
    db: Session,
    workspace_id: UUID,
    cred_id: int,
) -> Optional[Tuple[Credential, str, Optional[Dict[str, Any]], Optional[str]]]:
    row = (
        db.query(Credential, CredentialType.name)
        .join(CredentialType, CredentialType.id == Credential.credential_type_id)
        .filter(
            Credential.id == cred_id,
            Credential.workspace_id == workspace_id,
            Credential.is_active.is_(True),
        )
        .first()
    )
    if row is None or not is_hosting_provider(row[1]):
        return None
    cred, type_name = row[0], row[1]
    try:
        cred_data = resolve_credential_row_sync(db, cred, service_name="pdlc_deploy_probe")
    except (ValueError, RuntimeError) as exc:
        return cred, type_name, None, str(exc)
    return cred, type_name, cred_data, None


def _fetch_cluster_agent_sync(
    db: Session,
    workspace_id: UUID,
    cluster_uuid: UUID,
) -> Optional[PdlcClusterAgent]:
    return (
        db.query(PdlcClusterAgent)
        .filter(
            PdlcClusterAgent.id == cluster_uuid,
            PdlcClusterAgent.workspace_id == workspace_id,
        )
        .first()
    )


async def _probe_hosting_credential(
    db: Session,
    workspace_id: UUID,
    cred_id: int,
) -> Optional[ProbeResult]:
    fetched = await asyncio.to_thread(_fetch_hosting_cred_and_data_sync, db, workspace_id, cred_id)
    if fetched is None:
        return None
    cred, type_name, cred_data, resolve_error = fetched
    provider = get_hosting_provider(type_name)
    if provider is None:
        return None
    if resolve_error is not None or cred_data is None:
        return ProbeResult(
            target_id=str(cred.id),
            provider=provider.provider_id,
            kind=provider.kind,
            ok=False,
            status="error",
            message=f"Could not resolve credential material: {resolve_error or 'unavailable'}",
            details={"code": "CREDENTIAL_RESOLVE_ERROR"},
        )
    result = await provider.validate_credential(
        cred_data, db=db, credential=cred, workspace_id=workspace_id
    )
    if result.target_id == str(cred.id):
        return result
    return ProbeResult(
        target_id=str(cred.id),
        provider=result.provider,
        kind=result.kind,
        ok=result.ok,
        status=result.status,
        message=result.message,
        details=result.details,
    )


async def probe_workspace_deploy_target(
    db: Session,
    workspace_id: UUID,
    target_id: str,
) -> Optional[ProbeResult]:
    """Probe a single workspace-scoped deploy target by credential integer ID or cluster UUID."""
    cred_id, cluster_uuid = _parse_target_identifier(target_id)
    if cred_id is not None:
        return await _probe_hosting_credential(db, workspace_id, cred_id)
    if cluster_uuid is not None:
        agent = await asyncio.to_thread(_fetch_cluster_agent_sync, db, workspace_id, cluster_uuid)
        return _probe_cluster_agent(agent) if agent is not None else None
    return None


# Auto-register built-in cloud hosting providers at import time.
register_hosting_provider(FirebaseHostingProvider())
register_hosting_provider(AwsAmplifyHostingProvider())

__all__ = [
    "CLUSTER_AGENT_CONNECT_HREF",
    "get_hosting_provider",
    "is_hosting_provider",
    "list_hosting_provider_ids",
    "list_provider_descriptors",
    "list_workspace_deploy_targets",
    "probe_workspace_deploy_target",
    "register_hosting_provider",
    "unregister_hosting_provider",
]
