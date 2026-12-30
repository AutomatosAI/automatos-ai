"""PRD-327 Wave 1 (US-101) — Unified Deploy Target protocol and DTOs.

Defines provider-agnostic contracts unifying cloud hosting targets (e.g. Google Firebase
Hosting, AWS Amplify) and outbound Kubernetes Cluster Agents behind one façade without
altering existing storage tables or credential/agent cryptographic separation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Mapping, Optional, Protocol, Tuple, runtime_checkable

from services.deploy_targets.firebase_hosting import PromotionApproval

DeployTargetKind = Literal["cloud_hosting", "cluster_agent"]

KIND_CLOUD_HOSTING: DeployTargetKind = "cloud_hosting"
KIND_CLUSTER_AGENT: DeployTargetKind = "cluster_agent"
VALID_DEPLOY_TARGET_KINDS = frozenset({KIND_CLOUD_HOSTING, KIND_CLUSTER_AGENT})
CLUSTER_AGENT_PROVIDER_ID = "kubernetes_cluster_agent"


class DeployTargetError(RuntimeError):
    """Provider-agnostic safe error raised by deploy target operations."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: Optional[int] = None,
        transient: bool = False,
    ) -> None:
        self.code = code
        self.user_message = str(message)
        self.status_code = status_code
        self.transient = transient
        super().__init__(self.user_message)


@dataclass(frozen=True)
class DeployTargetSummary:
    """Unified read-only representation of a connected deploy target (zero secrets)."""

    id: str
    provider: str
    kind: DeployTargetKind
    name: str
    status: str
    region_or_location: Optional[str] = None
    url_or_endpoint: Optional[str] = None
    capabilities: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: Optional[str] = None
    updated_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to the canonical ``GET /api/v1/pdlc/deploy-targets`` item shape."""
        return {
            "id": self.id,
            "provider": self.provider,
            "kind": self.kind,
            "name": self.name,
            "status": self.status,
            "region_or_location": self.region_or_location,
            "url_or_endpoint": self.url_or_endpoint,
            "capabilities": list(self.capabilities),
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class ProviderDescriptor:
    """Catalog metadata describing an available deploy target provider."""

    provider_id: str
    display_name: str
    kind: DeployTargetKind
    supports_static_bundle: bool
    connect_href: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to the canonical provider descriptor shape."""
        return {
            "provider_id": self.provider_id,
            "display_name": self.display_name,
            "kind": self.kind,
            "supports_static_bundle": self.supports_static_bundle,
            "connect_href": self.connect_href,
        }


@dataclass(frozen=True)
class PreviewDeployOutput:
    """Provider-agnostic immutable result of a static-bundle preview deployment."""

    provider: str
    target_ref: str
    channel_or_branch: str
    version_ref: str
    preview_url: str
    release_ref: str
    file_count: int
    uploaded_count: int
    content_manifest_sha256: str


@dataclass(frozen=True)
class LivePromoteOutput:
    """Provider-agnostic immutable result of promoting an approved preview to live."""

    provider: str
    target_ref: str
    version_ref: str
    live_url: str
    release_ref: str


@dataclass(frozen=True)
class ProbeResult:
    """Result of probing connectivity or heartbeat status of a workspace deploy target."""

    target_id: str
    provider: str
    kind: DeployTargetKind
    ok: bool
    status: str
    message: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to the canonical ``POST /api/v1/pdlc/deploy-targets/{id}/probe`` shape."""
        return {
            "target_id": self.target_id,
            "provider": self.provider,
            "kind": self.kind,
            "ok": self.ok,
            "status": self.status,
            "message": self.message,
            "details": dict(self.details),
        }


@runtime_checkable
class DeployTargetProvider(Protocol):
    """Pluggable provider interface for cloud hosting deploy targets."""

    provider_id: str
    display_name: str
    kind: DeployTargetKind
    supports_static_bundle: bool
    connect_href: str

    async def validate_credential(
        self,
        cred_data: Mapping[str, Any],
        *,
        db: Any = None,
        credential: Any = None,
        workspace_id: Any = None,
    ) -> ProbeResult:
        """Probe live connectivity using resolved workspace credential data."""
        ...

    async def deploy_preview(
        self,
        cred_data: Mapping[str, Any],
        files: Mapping[str, bytes],
        *,
        channel_or_branch: str,
        expire_ttl: str = "7d",
        release_message: Optional[str] = None,
        db: Any = None,
        credential: Any = None,
        workspace_id: Any = None,
    ) -> PreviewDeployOutput:
        """Deploy a static file bundle to an isolated preview channel or branch."""
        ...

    async def promote_live(
        self,
        cred_data: Mapping[str, Any],
        preview: PreviewDeployOutput,
        *,
        requested_version_ref: str,
        approval_grant: Optional[PromotionApproval],
        db: Any = None,
        credential: Any = None,
        workspace_id: Any = None,
    ) -> LivePromoteOutput:
        """Promote an exact approved preview version to live (must fail closed without grant)."""
        ...

    def summarize_credential(
        self,
        credential: Any,
        cred_data: Optional[Mapping[str, Any]] = None,
    ) -> DeployTargetSummary:
        """Produce a secret-free ``DeployTargetSummary`` for a persisted ``Credential`` row."""
        ...


__all__ = [
    "CLUSTER_AGENT_PROVIDER_ID",
    "DeployTargetError",
    "DeployTargetKind",
    "DeployTargetProvider",
    "DeployTargetSummary",
    "KIND_CLOUD_HOSTING",
    "KIND_CLUSTER_AGENT",
    "LivePromoteOutput",
    "PreviewDeployOutput",
    "ProbeResult",
    "PromotionApproval",
    "ProviderDescriptor",
    "VALID_DEPLOY_TARGET_KINDS",
]
