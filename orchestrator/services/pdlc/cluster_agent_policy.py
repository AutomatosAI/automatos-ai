"""PRD-326 Wave 2B (US-204): Cluster Agent policy validators, Helm command builder & serializers.

Enforces least-privilege allowlists (strict DNS-1123 labels, forbidden system namespaces,
explicit non-wildcard ``managed_secret_names`` blocking ``automatos-agent-identity`` and
``sh.helm.release.*``, immutable ``@sha256:`` image digests) and guarantees that neither
credential hashes nor ``signed_envelope`` ciphertext ever leak in serialized API responses.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence

from core.models.pdlc_clusters import PdlcClusterAgent, PdlcClusterJob

DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
SECRET_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?$")
ATTESTED_DIGEST_RE = re.compile(r"@sha256:[a-f0-9]{64}$")
RAW_DIGEST_RE = re.compile(r"^sha256:[a-f0-9]{64}$")

FORBIDDEN_NAMESPACES = frozenset({"kube-system", "kube-public", "kube-node-lease"})
FORBIDDEN_SECRET_EXACT = frozenset({"automatos-agent-identity"})
FORBIDDEN_SECRET_PREFIXES = ("sh.helm.release.", "automatos-agent-identity")
DEFAULT_CAPABILITIES = ("deploy", "sync_secret", "rollback")
ALLOWED_CAPABILITIES = frozenset({"deploy", "sync_secret", "rollback", "ephemeral_sandbox"})
CAPABILITY_KEY_ROTATION_REQUESTED = "key_rotation_requested"
OVERLAP_META_KEY = "__overlap__"
OVERLAP_WINDOW_SECONDS = 600
HELM_CHART_OCI = "oci://ghcr.io/automatosai/charts/automatos-cluster-agent"


class ClusterPolicyError(ValueError):
    """Raised when cluster configuration, namespace, secret, or digest validation fails."""


def validate_dns_label(value: str, *, field_name: str) -> str:
    """Validate a strict DNS-1123 label (lowercase alphanumeric + hyphens, max 63 chars)."""
    clean = str(value or "").strip().lower()
    if not clean or not DNS_LABEL_RE.match(clean):
        raise ClusterPolicyError(
            f"Invalid {field_name} '{value}': must be a valid DNS-1123 label (lowercase letters, digits, hyphens)."
        )
    return clean


def validate_allowed_namespaces(namespaces: Sequence[str]) -> List[str]:
    """Validate a non-empty, deduplicated allowlist of target namespaces (never ``kube-system``)."""
    if not namespaces:
        raise ClusterPolicyError("allowed_namespaces must be a non-empty list of DNS-safe namespace names.")
    seen: list[str] = []
    for raw in namespaces:
        ns = validate_dns_label(raw, field_name="allowed_namespaces entry")
        if ns in FORBIDDEN_NAMESPACES:
            raise ClusterPolicyError(f"Namespace '{ns}' is forbidden in allowed_namespaces.")
        if ns not in seen:
            seen.append(ns)
    return seen


def validate_sandbox_namespace(sandbox_namespace: Optional[str], allowed_namespaces: Sequence[str]) -> Optional[str]:
    """Validate optional isolated ``sandbox_namespace`` (must not collide with app namespaces or ``kube-system``)."""
    if sandbox_namespace is None or not str(sandbox_namespace).strip():
        return None
    ns = validate_dns_label(sandbox_namespace, field_name="sandbox_namespace")
    if ns in FORBIDDEN_NAMESPACES:
        raise ClusterPolicyError(f"Namespace '{ns}' is forbidden as sandbox_namespace.")
    if ns in set(allowed_namespaces):
        raise ClusterPolicyError(
            f"sandbox_namespace '{ns}' must be isolated from allowed_namespaces ({', '.join(allowed_namespaces)})."
        )
    return ns


def validate_managed_secret_name(name: str) -> str:
    """Validate one explicit managed secret name (no wildcards, never identity or Helm release secrets)."""
    clean = str(name or "").strip().lower()
    if not clean or "*" in clean or "?" in clean or not SECRET_NAME_RE.match(clean):
        raise ClusterPolicyError(
            f"Invalid managed secret name '{name}': wildcards are forbidden; use an explicit Kubernetes Secret name."
        )
    if clean in FORBIDDEN_SECRET_EXACT or any(clean.startswith(p) for p in FORBIDDEN_SECRET_PREFIXES):
        raise ClusterPolicyError(f"Secret name '{clean}' is forbidden (agent identity and Helm secrets are off-limits).")
    return clean


def validate_managed_secret_names(secret_names: Sequence[str]) -> List[str]:
    """Validate explicit, deduplicated allowlist of automatos-managed Kubernetes secret names."""
    seen: list[str] = []
    for raw in secret_names or ():
        clean = validate_managed_secret_name(raw)
        if clean not in seen:
            seen.append(clean)
    return seen


def validate_capabilities(capabilities: Optional[Sequence[str]]) -> List[str]:
    """Validate declared agent capabilities."""
    if not capabilities:
        return list(DEFAULT_CAPABILITIES)
    seen: list[str] = []
    for raw in capabilities:
        cap = str(raw or "").strip().lower()
        if cap not in ALLOWED_CAPABILITIES:
            raise ClusterPolicyError(
                f"Unsupported capability '{raw}'. Expected subset of {', '.join(sorted(ALLOWED_CAPABILITIES))}."
            )
        if cap not in seen:
            seen.append(cap)
    return seen


def validate_deploy_payload(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Enforce immutable ``@sha256:`` image digest and provenance verification for ``deploy`` jobs."""
    image_ref = str(payload.get("image_ref") or payload.get("image") or "").strip()
    image_digest = str(payload.get("image_digest") or payload.get("expected_digest") or "").strip().lower()
    if not image_ref or not ATTESTED_DIGEST_RE.search(image_ref.lower()):
        raise ClusterPolicyError("Deploy job requires an immutable image_ref pinned with '@sha256:<64-hex>'.")
    embedded_digest = image_ref.lower().rsplit("@", 1)[1]
    if image_digest and (not RAW_DIGEST_RE.match(image_digest) or image_digest != embedded_digest):
        raise ClusterPolicyError("Deploy job image_digest must match the '@sha256:...' digest pinned in image_ref.")
    if payload.get("provenance_verified") is not True:
        raise ClusterPolicyError("Deploy job rejected: image provenance attestation is not verified.")
    return {
        **dict(payload),
        "image_ref": image_ref,
        "image": image_ref,
        "image_digest": embedded_digest,
        "expected_digest": embedded_digest,
        "provenance_verified": True,
    }


def build_helm_install_command(
    *,
    cluster_slug: str,
    bootstrap_token: str,
    allowed_namespaces: Sequence[str],
    managed_secret_names: Sequence[str],
    sandbox_namespace: Optional[str] = None,
    control_plane_url: Optional[str] = None,
) -> str:
    """Render a one-command ``helm install`` snippet aligned to ``charts/automatos-cluster-agent/values.yaml``."""
    ns_csv = "\\,".join(allowed_namespaces)
    parts = [
        f"helm install automatos-agent-{cluster_slug} {HELM_CHART_OCI}",
        "--namespace automatos-agent --create-namespace",
        f"--set clusterSlug={cluster_slug}",
        f"--set-string bootstrapToken={bootstrap_token}",
        f"--set allowedNamespaces={{{ns_csv}}}",
    ]
    if managed_secret_names:
        sec_csv = "\\,".join(managed_secret_names)
        parts.append(f"--set managedSecretNames={{{sec_csv}}}")
    if sandbox_namespace:
        parts.append(f"--set sandboxNamespace={sandbox_namespace}")
    if control_plane_url:
        parts.append(f"--set controlPlaneUrl={control_plane_url}")
    return " \\\n  ".join(parts)


def _iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt is not None else None


def extract_overlap_meta(capabilities: Any) -> Optional[Dict[str, Any]]:
    """Return bounded previous-credential overlap metadata stored in ``capabilities`` JSONB, if any."""
    if not isinstance(capabilities, list):
        return None
    for item in capabilities:
        if isinstance(item, Mapping) and isinstance(item.get(OVERLAP_META_KEY), Mapping):
            return dict(item[OVERLAP_META_KEY])
    return None


def set_overlap_meta(capabilities: Any, overlap: Optional[Mapping[str, Any]]) -> List[Any]:
    """Return a new ``capabilities`` list with ``__overlap__`` metadata replaced or removed."""
    cleaned = [
        item for item in (capabilities or [])
        if not (isinstance(item, Mapping) and OVERLAP_META_KEY in item)
    ]
    if overlap:
        cleaned.append({OVERLAP_META_KEY: dict(overlap)})
    return cleaned


def public_capabilities(capabilities: Any) -> List[str]:
    """Return only public string capabilities (stripping internal flags and overlap hashes)."""
    return [
        item for item in (capabilities or [])
        if isinstance(item, str) and item != CAPABILITY_KEY_ROTATION_REQUESTED
    ]


def serialize_cluster_agent(agent: PdlcClusterAgent) -> Dict[str, Any]:
    """Serialize a ``PdlcClusterAgent`` without any credential or bootstrap token hashes."""
    raw_caps = list(agent.capabilities or [])
    rotation_requested = CAPABILITY_KEY_ROTATION_REQUESTED in raw_caps
    public_caps = public_capabilities(raw_caps)
    return {
        "id": str(agent.id),
        "workspace_id": str(agent.workspace_id),
        "name": agent.name,
        "cluster_slug": agent.cluster_slug,
        "allowed_namespaces": list(agent.allowed_namespaces or []),
        "sandbox_namespace": agent.sandbox_namespace,
        "managed_secret_names": list(agent.managed_secret_names or []),
        "key_id": agent.key_id,
        "status": agent.status,
        "agent_version": agent.agent_version,
        "capabilities": public_caps,
        "rotation_requested": rotation_requested,
        "last_heartbeat_at": _iso(agent.last_heartbeat_at),
        "bootstrap_token_expires_at": _iso(agent.bootstrap_token_expires_at),
        "bootstrap_token_consumed_at": _iso(agent.bootstrap_token_consumed_at),
        "poll_credential_expires_at": _iso(agent.poll_credential_expires_at),
        "revoked_at": _iso(agent.revoked_at),
        "created_at": _iso(agent.created_at),
        "updated_at": _iso(agent.updated_at),
    }


def serialize_cluster_job(job: PdlcClusterJob) -> Dict[str, Any]:
    """Serialize sanitized job metadata for human inspection (NEVER raw ``signed_envelope`` ciphertext)."""
    env = job.signed_envelope if isinstance(job.signed_envelope, Mapping) else {}
    return {
        "id": str(job.id),
        "workspace_id": str(job.workspace_id),
        "cluster_agent_id": str(job.cluster_agent_id),
        "promotion_id": str(job.promotion_id) if job.promotion_id else None,
        "job_type": job.job_type,
        "target_namespace": job.target_namespace,
        "key_id": job.key_id,
        "nonce": job.nonce,
        "status": job.status,
        "envelope_purged": bool(env.get("purged") is True),
        "envelope_digest": env.get("digest"),
        "expires_at": env.get("expires_at"),
        "leased_at": _iso(job.leased_at),
        "completed_at": _iso(job.completed_at),
        "result_summary": dict(job.result_summary or {}),
        "created_at": _iso(job.created_at),
        "updated_at": _iso(job.updated_at),
    }


def serialize_leased_job(job: PdlcClusterJob) -> Dict[str, Any]:
    """Serialize a leased job with its signed envelope strictly for authenticated agent ``/poll``."""
    return {
        "id": str(job.id),
        "job_type": job.job_type,
        "target_namespace": job.target_namespace,
        "key_id": job.key_id,
        "nonce": job.nonce,
        "status": job.status,
        "promotion_id": str(job.promotion_id) if job.promotion_id else None,
        "signed_envelope": dict(job.signed_envelope or {}),
        "leased_at": _iso(job.leased_at),
    }
