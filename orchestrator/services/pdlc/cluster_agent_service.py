"""PRD-326 Wave 2B (US-204): Hardened Outbound Cluster Agent identity & lifecycle service.

Implements Cluster Agent bootstrap, single-use registration, Ed25519 PoP request
authentication, zero-downtime key rotation, and revocation; re-exports job polling,
reporting, and promotion dispatch helpers from ``cluster_job_service``.
"""

from __future__ import annotations

import hmac
import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from config import config
from core.models.pdlc_clusters import (
    CLUSTER_JOB_STATUS_EXPIRED,
    CLUSTER_JOB_STATUS_LEASED,
    CLUSTER_JOB_STATUS_QUEUED,
    CLUSTER_JOB_STATUS_RUNNING,
    CLUSTER_STATUS_DEGRADED,
    CLUSTER_STATUS_OFFLINE,
    CLUSTER_STATUS_ONLINE,
    CLUSTER_STATUS_PENDING_REGISTRATION,
    CLUSTER_STATUS_REVOKED,
    PdlcClusterAgent,
    PdlcClusterJob,
)
from core.workspaces.audit import AuditService
from services.pdlc.cluster_agent_policy import (
    CAPABILITY_KEY_ROTATION_REQUESTED,
    ClusterPolicyError,
    OVERLAP_WINDOW_SECONDS,
    build_helm_install_command,
    extract_overlap_meta,
    serialize_cluster_agent,
    set_overlap_meta,
    validate_allowed_namespaces,
    validate_capabilities,
    validate_dns_label,
    validate_managed_secret_names,
    validate_sandbox_namespace,
)
from services.pdlc.cluster_job_service import (
    ClusterAgentError,
    enqueue_cluster_job,
    enqueue_promotion_deploy_job,
    expire_and_purge_stale_jobs,
    find_online_cluster_agent,
    list_cluster_jobs,
    poll_cluster_jobs_with_minter,
    report_cluster_job,
    sweep_expired_cluster_jobs,
)
from services.pdlc.cluster_job_signer import (
    ClusterCryptoError,
    control_plane_public_key_and_kid,
    normalize_ed25519_public_key_b64,
    normalize_x25519_public_key_b64,
    purged_envelope_stub,
    sha256_hex,
    verify_agent_pop_signature,
)

BOOTSTRAP_TOKEN_PREFIX = "amca_boot_"
POLL_CREDENTIAL_PREFIX = "amca_poll_"
_KEY_GEN_RE = re.compile(r"^k(\d+)-")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _next_key_id(current_key_id: Optional[str]) -> str:
    match = _KEY_GEN_RE.match(str(current_key_id or "").strip())
    next_gen = (int(match.group(1)) + 1) if match else 1
    return f"k{next_gen}-{secrets.token_hex(4)}"


def _mint_poll_credential(now: datetime) -> Tuple[str, str, datetime]:
    ttl = int(getattr(config, "PDLC_CLUSTER_POLL_TTL_SECONDS", 86400) or 86400)
    raw = f"{POLL_CREDENTIAL_PREFIX}{secrets.token_urlsafe(32)}"
    return raw, sha256_hex(raw), now + timedelta(seconds=max(300, ttl))


def _validate_bootstrap_inputs(
    name: str,
    cluster_slug: str,
    allowed_namespaces: Sequence[str],
    managed_secret_names: Sequence[str],
    sandbox_namespace: Optional[str],
    capabilities: Optional[Sequence[str]],
) -> Tuple[str, str, List[str], Optional[str], List[str], List[str]]:
    try:
        clean_slug = validate_dns_label(cluster_slug, field_name="cluster_slug")
        clean_ns = validate_allowed_namespaces(allowed_namespaces)
        clean_sandbox = validate_sandbox_namespace(sandbox_namespace, clean_ns)
        clean_secrets = validate_managed_secret_names(managed_secret_names)
        clean_caps = validate_capabilities(capabilities)
    except ClusterPolicyError as exc:
        raise ClusterAgentError(str(exc), status_code=400) from None
    clean_name = str(name or "").strip()[:120]
    if not clean_name:
        raise ClusterAgentError("Cluster name must be non-empty.", status_code=400)
    return clean_name, clean_slug, clean_ns, clean_sandbox, clean_secrets, clean_caps


_REBOOTSTRAPABLE_STATUSES = frozenset({
    CLUSTER_STATUS_PENDING_REGISTRATION,
    CLUSTER_STATUS_OFFLINE,
    CLUSTER_STATUS_DEGRADED,
})


def _load_or_prepare_bootstrap_agent(
    db: Session, workspace_id: UUID, *, clean_name: str, clean_slug: str, clean_ns: List[str],
    clean_sandbox: Optional[str], clean_secrets: List[str], clean_caps: List[str],
    token_hash: str, expires_at: datetime, actor_id: Optional[int],
) -> Tuple[PdlcClusterAgent, bool]:
    existing = (
        db.query(PdlcClusterAgent)
        .filter(PdlcClusterAgent.workspace_id == workspace_id, PdlcClusterAgent.cluster_slug == clean_slug)
        .with_for_update()
        .first()
    )
    if existing is None:
        agent = PdlcClusterAgent(
            workspace_id=workspace_id, name=clean_name, cluster_slug=clean_slug,
            allowed_namespaces=clean_ns, sandbox_namespace=clean_sandbox,
            managed_secret_names=clean_secrets, capabilities=clean_caps,
            bootstrap_token_hash=token_hash, bootstrap_token_expires_at=expires_at,
            status=CLUSTER_STATUS_PENDING_REGISTRATION, created_by=actor_id,
        )
        db.add(agent)
        return agent, False
    if existing.status == CLUSTER_STATUS_REVOKED or existing.revoked_at is not None:
        raise ClusterAgentError(f"Cluster slug '{clean_slug}' is revoked and cannot be re-bootstrapped.", status_code=409)
    if existing.status not in _REBOOTSTRAPABLE_STATUSES:
        raise ClusterAgentError(f"Cluster slug '{clean_slug}' already exists and is {existing.status}.", status_code=409)
    existing.name = clean_name
    existing.allowed_namespaces = clean_ns
    existing.sandbox_namespace = clean_sandbox
    existing.managed_secret_names = clean_secrets
    existing.capabilities = set_overlap_meta(clean_caps, None)
    existing.bootstrap_token_hash = token_hash
    existing.bootstrap_token_expires_at = expires_at
    existing.bootstrap_token_consumed_at = None
    existing.status = CLUSTER_STATUS_PENDING_REGISTRATION
    return existing, True


def create_bootstrap_token(
    db: Session,
    workspace_id: UUID,
    *,
    name: str,
    cluster_slug: str,
    allowed_namespaces: Sequence[str],
    managed_secret_names: Sequence[str] = (),
    sandbox_namespace: Optional[str] = None,
    capabilities: Optional[Sequence[str]] = None,
    actor_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Create or re-bootstrap a non-revoked Cluster Agent with a single-use 15-minute token."""
    clean_name, clean_slug, clean_ns, clean_sandbox, clean_secrets, clean_caps = _validate_bootstrap_inputs(
        name, cluster_slug, allowed_namespaces, managed_secret_names, sandbox_namespace, capabilities,
    )
    now = _utc_now()
    ttl = max(60, int(getattr(config, "PDLC_CLUSTER_BOOTSTRAP_TTL_SECONDS", 900) or 900))
    expires_at = now + timedelta(seconds=ttl)
    bootstrap_token = f"{BOOTSTRAP_TOKEN_PREFIX}{secrets.token_urlsafe(32)}"
    agent, rebootstrap = _load_or_prepare_bootstrap_agent(
        db, workspace_id, clean_name=clean_name, clean_slug=clean_slug, clean_ns=clean_ns,
        clean_sandbox=clean_sandbox, clean_secrets=clean_secrets, clean_caps=clean_caps,
        token_hash=sha256_hex(bootstrap_token), expires_at=expires_at, actor_id=actor_id,
    )
    db.flush()
    AuditService(db).add(
        workspace_id, actor_id, "pdlc.cluster.bootstrap_created",
        resource_type="pdlc_cluster_agent", resource_id=str(agent.id), resource_name=clean_slug,
        details={
            "cluster_slug": clean_slug, "allowed_namespaces": clean_ns,
            "expires_at": expires_at.isoformat(), "rebootstrap": rebootstrap,
        },
    )
    helm_cmd = build_helm_install_command(
        cluster_slug=clean_slug, bootstrap_token=bootstrap_token, allowed_namespaces=clean_ns,
        managed_secret_names=clean_secrets, sandbox_namespace=clean_sandbox,
        control_plane_url=getattr(config, "AUTOMATOS_PUBLIC_WEBHOOK_HOST", None) or None,
    )
    return {
        "cluster": serialize_cluster_agent(agent), "bootstrap_token": bootstrap_token,
        "expires_at": expires_at.isoformat(), "helm_install_command": helm_cmd,
    }


def _lock_valid_bootstrap_agent(db: Session, bootstrap_token: str, now: datetime) -> PdlcClusterAgent:
    raw_token = str(bootstrap_token or "").strip()
    if not raw_token:
        raise ClusterAgentError("Missing bootstrap_token.", status_code=401)
    agent = (
        db.query(PdlcClusterAgent)
        .filter(PdlcClusterAgent.bootstrap_token_hash == sha256_hex(raw_token))
        .with_for_update()
        .first()
    )
    if agent is None or agent.status == CLUSTER_STATUS_REVOKED or agent.revoked_at is not None:
        raise ClusterAgentError("Invalid, consumed, or revoked bootstrap token.", status_code=401)
    if agent.bootstrap_token_consumed_at is not None:
        raise ClusterAgentError("Bootstrap token has already been consumed.", status_code=409)
    if agent.bootstrap_token_expires_at is None or agent.bootstrap_token_expires_at <= now:
        raise ClusterAgentError("Bootstrap token has expired.", status_code=401)
    return agent


def register_cluster_agent(
    db: Session,
    *,
    bootstrap_token: str,
    agent_public_key_ed25519: str,
    secret_encryption_public_key_x25519: str,
    agent_version: Optional[str] = None,
    capabilities: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Consume a single-use bootstrap token (row-locked) and issue rotating poll credential + PoP identity."""
    now = _utc_now()
    agent = _lock_valid_bootstrap_agent(db, bootstrap_token, now)
    try:
        ed_pub = normalize_ed25519_public_key_b64(agent_public_key_ed25519)
        x_pub = normalize_x25519_public_key_b64(secret_encryption_public_key_x25519)
        cp_pub, cp_kid = control_plane_public_key_and_kid()
        clean_caps = validate_capabilities(capabilities) if capabilities is not None else list(agent.capabilities or [])
    except (ClusterCryptoError, ClusterPolicyError) as exc:
        raise ClusterAgentError(str(exc), status_code=400) from None
    poll_cred, poll_hash, poll_exp = _mint_poll_credential(now)
    agent.bootstrap_token_consumed_at = now
    agent.bootstrap_token_hash = None
    agent.agent_public_key_ed25519 = ed_pub
    agent.secret_encryption_public_key_x25519 = x_pub
    agent.key_id = _next_key_id(agent.key_id)
    agent.poll_credential_hash = poll_hash
    agent.poll_credential_expires_at = poll_exp
    agent.status = CLUSTER_STATUS_ONLINE
    agent.last_heartbeat_at = now
    agent.agent_version = str(agent_version).strip()[:32] if agent_version else agent.agent_version
    agent.capabilities = clean_caps
    db.flush()
    AuditService(db).add(
        agent.workspace_id, None, "pdlc.cluster.registered",
        resource_type="pdlc_cluster_agent", resource_id=str(agent.id), resource_name=agent.cluster_slug,
        details={"cluster_slug": agent.cluster_slug, "key_id": agent.key_id, "agent_version": agent.agent_version},
    )
    return {
        "cluster": serialize_cluster_agent(agent), "cluster_id": str(agent.id),
        "workspace_id": str(agent.workspace_id), "key_id": agent.key_id,
        "poll_credential": poll_cred, "poll_credential_expires_at": poll_exp.isoformat(),
        "allowed_namespaces": list(agent.allowed_namespaces or []),
        "managed_secret_names": list(agent.managed_secret_names or []),
        "control_plane_public_key_ed25519": cp_pub, "control_plane_kid": cp_kid,
    }


def _extract_bearer(authorization_header: Optional[str]) -> str:
    raw = str(authorization_header or "").strip()
    if not raw.lower().startswith("bearer "):
        raise ClusterAgentError("Missing Bearer poll credential.", status_code=401)
    token = raw[7:].strip()
    if not token:
        raise ClusterAgentError("Empty Bearer poll credential.", status_code=401)
    return token


def _matches_overlap_credential(
    agent: PdlcClusterAgent, poll_hash: str, now: datetime,
) -> Optional[str]:
    overlap = extract_overlap_meta(agent.capabilities)
    if not overlap:
        return None
    prev_hash = str(overlap.get("prev_poll_credential_hash") or "")
    raw_exp = str(overlap.get("prev_poll_credential_expires_at") or "")
    if not prev_hash or not raw_exp:
        return None
    try:
        prev_exp = datetime.fromisoformat(raw_exp.replace("Z", "+00:00"))
    except ValueError:
        return None
    if prev_exp <= now or not hmac.compare_digest(prev_hash, poll_hash):
        return None
    return str(overlap.get("prev_agent_public_key_ed25519") or agent.agent_public_key_ed25519)


def verify_agent_pop_request(
    db: Session,
    *,
    cluster_id: UUID,
    authorization_header: Optional[str],
    timestamp_header: Optional[str],
    signature_header: Optional[str],
    method: str,
    path: str,
    raw_body: bytes,
    lock: bool = False,
) -> PdlcClusterAgent:
    """Authenticate via rotating poll credential + Ed25519 PoP (honoring bounded rotation overlap)."""
    poll_hash = sha256_hex(_extract_bearer(authorization_header))
    query = db.query(PdlcClusterAgent).filter(PdlcClusterAgent.id == cluster_id)
    agent = (query.with_for_update() if lock else query).first()
    now = _utc_now()
    if agent is None or agent.status == CLUSTER_STATUS_REVOKED or agent.revoked_at is not None:
        raise ClusterAgentError("Cluster agent credential invalid, expired, or revoked.", status_code=401)
    used_current = (
        bool(agent.poll_credential_hash)
        and agent.poll_credential_expires_at is not None
        and agent.poll_credential_expires_at > now
        and hmac.compare_digest(agent.poll_credential_hash, poll_hash)
    )
    verify_pub = agent.agent_public_key_ed25519 if used_current else _matches_overlap_credential(agent, poll_hash, now)
    if not verify_pub:
        raise ClusterAgentError("Invalid or expired cluster poll credential.", status_code=401)
    if not verify_agent_pop_signature(
        verify_pub, method=method, path=path,
        timestamp_header=timestamp_header, raw_body=raw_body, signature_header=signature_header, now=now,
    ):
        raise ClusterAgentError("Invalid or stale Ed25519 PoP request signature.", status_code=401)
    if used_current and extract_overlap_meta(agent.capabilities) is not None:
        agent.capabilities = set_overlap_meta(agent.capabilities, None)
        db.flush()
    return agent


def poll_cluster_jobs(
    db: Session, agent: PdlcClusterAgent, *, max_jobs: int = 5, agent_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Expire & purge stale jobs, refresh heartbeat, lease queued jobs, and rotate poll credential if near expiry."""
    return poll_cluster_jobs_with_minter(
        db, agent, mint_fn=_mint_poll_credential, max_jobs=max_jobs, agent_version=agent_version,
    )


def _request_agent_key_rotation(
    db: Session, workspace_id: UUID, agent: PdlcClusterAgent, actor_id: int,
) -> Dict[str, Any]:
    caps = list(agent.capabilities or [])
    if CAPABILITY_KEY_ROTATION_REQUESTED not in caps:
        agent.capabilities = [*caps, CAPABILITY_KEY_ROTATION_REQUESTED]
    db.flush()
    AuditService(db).add(
        workspace_id, actor_id, "pdlc.cluster.keys_rotated",
        resource_type="pdlc_cluster_agent", resource_id=str(agent.id), resource_name=agent.cluster_slug,
        details={"key_id": agent.key_id, "initiated_by": "human", "rotation_requested": True},
    )
    return {"cluster": serialize_cluster_agent(agent), "key_id": agent.key_id, "rotation_requested": True}


def _apply_key_and_poll_rotation(
    agent: PdlcClusterAgent,
    *,
    now: datetime,
    agent_public_key_ed25519: Optional[str],
    secret_encryption_public_key_x25519: Optional[str],
) -> Tuple[str, str, str, datetime]:
    old_ed_pub, old_poll_hash = agent.agent_public_key_ed25519, agent.poll_credential_hash
    try:
        if agent_public_key_ed25519:
            agent.agent_public_key_ed25519 = normalize_ed25519_public_key_b64(agent_public_key_ed25519)
        if secret_encryption_public_key_x25519:
            agent.secret_encryption_public_key_x25519 = normalize_x25519_public_key_b64(secret_encryption_public_key_x25519)
    except ClusterCryptoError as exc:
        raise ClusterAgentError(str(exc), status_code=400) from None
    old_kid, new_kid = agent.key_id, _next_key_id(agent.key_id)
    poll_cred, poll_hash, poll_exp = _mint_poll_credential(now)
    agent.key_id = new_kid
    agent.poll_credential_hash = poll_hash
    agent.poll_credential_expires_at = poll_exp
    caps_no_req = [c for c in (agent.capabilities or []) if c != CAPABILITY_KEY_ROTATION_REQUESTED]
    overlap = (
        {
            "prev_poll_credential_hash": old_poll_hash,
            "prev_poll_credential_expires_at": (now + timedelta(seconds=OVERLAP_WINDOW_SECONDS)).isoformat(),
            "prev_agent_public_key_ed25519": old_ed_pub,
        }
        if old_poll_hash
        else None
    )
    agent.capabilities = set_overlap_meta(caps_no_req, overlap)
    return old_kid, new_kid, poll_cred, poll_exp


def rotate_cluster_keys(
    db: Session,
    workspace_id: UUID,
    *,
    cluster_id: UUID,
    agent_public_key_ed25519: Optional[str] = None,
    secret_encryption_public_key_x25519: Optional[str] = None,
    actor_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Rotate cluster agent keys cleanly without dropping queued jobs or locking out live agents."""
    agent = (
        db.query(PdlcClusterAgent)
        .filter(PdlcClusterAgent.id == cluster_id, PdlcClusterAgent.workspace_id == workspace_id)
        .with_for_update()
        .first()
    )
    if agent is None:
        raise ClusterAgentError("Cluster agent not found.", status_code=404)
    if agent.status == CLUSTER_STATUS_REVOKED or agent.revoked_at is not None:
        raise ClusterAgentError("Revoked cluster agent cannot rotate keys.", status_code=409)
    if actor_id is not None and not agent_public_key_ed25519 and not secret_encryption_public_key_x25519:
        return _request_agent_key_rotation(db, workspace_id, agent, actor_id)
    old_kid, new_kid, poll_cred, poll_exp = _apply_key_and_poll_rotation(
        agent, now=_utc_now(),
        agent_public_key_ed25519=agent_public_key_ed25519,
        secret_encryption_public_key_x25519=secret_encryption_public_key_x25519,
    )
    db.flush()
    AuditService(db).add(
        workspace_id, actor_id, "pdlc.cluster.keys_rotated",
        resource_type="pdlc_cluster_agent", resource_id=str(agent.id), resource_name=agent.cluster_slug,
        details={"previous_key_id": old_kid, "new_key_id": new_kid, "initiated_by": "human" if actor_id else "agent"},
    )
    return {
        "cluster": serialize_cluster_agent(agent), "key_id": new_kid,
        "poll_credential": poll_cred, "poll_credential_expires_at": poll_exp.isoformat(),
    }


def revoke_cluster_agent(
    db: Session, workspace_id: UUID, *, cluster_id: UUID, actor_id: Optional[int],
) -> Dict[str, Any]:
    """Revoke a cluster agent, wipe credentials, and expire + purge all non-terminal jobs."""
    agent = (
        db.query(PdlcClusterAgent)
        .filter(PdlcClusterAgent.id == cluster_id, PdlcClusterAgent.workspace_id == workspace_id)
        .with_for_update()
        .first()
    )
    if agent is None:
        raise ClusterAgentError("Cluster agent not found.", status_code=404)
    now = _utc_now()
    agent.status = CLUSTER_STATUS_REVOKED
    agent.revoked_at = now
    agent.poll_credential_hash = None
    agent.poll_credential_expires_at = None
    agent.bootstrap_token_hash = None
    agent.bootstrap_token_expires_at = None
    agent.capabilities = set_overlap_meta(agent.capabilities, None)
    pending_jobs = (
        db.query(PdlcClusterJob)
        .filter(
            PdlcClusterJob.workspace_id == workspace_id,
            PdlcClusterJob.cluster_agent_id == agent.id,
            PdlcClusterJob.status.in_((CLUSTER_JOB_STATUS_QUEUED, CLUSTER_JOB_STATUS_LEASED, CLUSTER_JOB_STATUS_RUNNING)),
        )
        .with_for_update()
        .all()
    )
    for job in pending_jobs:
        job.status = CLUSTER_JOB_STATUS_EXPIRED
        job.completed_at = now
        job.signed_envelope = purged_envelope_stub(job)
    db.flush()
    AuditService(db).add(
        workspace_id, actor_id, "pdlc.cluster.revoked",
        resource_type="pdlc_cluster_agent", resource_id=str(agent.id), resource_name=agent.cluster_slug,
        details={"cluster_slug": agent.cluster_slug, "expired_jobs": len(pending_jobs)},
    )
    return serialize_cluster_agent(agent)


def list_cluster_agents(db: Session, workspace_id: UUID) -> List[Dict[str, Any]]:
    """Read-only list of workspace Cluster Agents."""
    rows = (
        db.query(PdlcClusterAgent)
        .filter(PdlcClusterAgent.workspace_id == workspace_id)
        .order_by(PdlcClusterAgent.created_at.desc())
        .all()
    )
    return [serialize_cluster_agent(r) for r in rows]


__all__ = [
    "BOOTSTRAP_TOKEN_PREFIX",
    "ClusterAgentError",
    "POLL_CREDENTIAL_PREFIX",
    "create_bootstrap_token",
    "enqueue_cluster_job",
    "enqueue_promotion_deploy_job",
    "expire_and_purge_stale_jobs",
    "find_online_cluster_agent",
    "list_cluster_agents",
    "list_cluster_jobs",
    "poll_cluster_jobs",
    "register_cluster_agent",
    "report_cluster_job",
    "revoke_cluster_agent",
    "rotate_cluster_keys",
    "sweep_expired_cluster_jobs",
    "verify_agent_pop_request",
]
