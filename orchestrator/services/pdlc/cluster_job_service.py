"""PRD-326 Wave 2B (US-204): Cluster Agent job queuing, polling, reporting & promotion dispatch.

Split from ``cluster_agent_service.py`` to keep every module compact and every function
strictly within repository code-shape bounds.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from config import config
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_clusters import (
    CLUSTER_JOB_STATUS_EXPIRED,
    CLUSTER_JOB_STATUS_FAILED,
    CLUSTER_JOB_STATUS_LEASED,
    CLUSTER_JOB_STATUS_QUEUED,
    CLUSTER_JOB_STATUS_ROLLED_BACK,
    CLUSTER_JOB_STATUS_RUNNING,
    CLUSTER_JOB_STATUS_SUCCEEDED,
    CLUSTER_JOB_TERMINAL_STATUSES,
    CLUSTER_JOB_TYPE_DEPLOY,
    CLUSTER_JOB_TYPE_EPHEMERAL_SANDBOX_CHECK,
    CLUSTER_JOB_TYPE_SYNC_SECRET,
    CLUSTER_JOB_TYPES,
    CLUSTER_STATUS_ONLINE,
    CLUSTER_STATUS_REVOKED,
    PdlcClusterAgent,
    PdlcClusterJob,
)
from core.models.pdlc_environments import (
    BRIDGE_MODE_CLUSTER_AGENT,
    ENV_STATUS_DEGRADED,
    ENV_STATUS_FAILED,
    ENV_STATUS_LIVE,
    PROMOTION_STATUS_DEPLOYING,
    PROMOTION_STATUS_FAILED,
    PROMOTION_STATUS_LIVE,
    PROMOTION_STATUS_PENDING,
    PROMOTION_STATUS_ROLLED_BACK,
    PROMOTION_STATUS_VERIFYING,
    PdlcAppEnvironment,
    PdlcEnvironmentPromotion,
)
from core.workspaces.audit import AuditService
from services.pdlc.cluster_agent_policy import (
    ATTESTED_DIGEST_RE,
    CAPABILITY_KEY_ROTATION_REQUESTED,
    ClusterPolicyError,
    OVERLAP_WINDOW_SECONDS,
    serialize_cluster_job,
    serialize_leased_job,
    set_overlap_meta,
    validate_deploy_payload,
    validate_managed_secret_name,
)
from services.pdlc.k8s_manifest_renderer import (
    _configmap_doc,
    _deployment_doc,
    derive_server_egress_hosts,
    sanitize_dns_slug,
)
from services.pdlc.cluster_job_signer import (
    ClusterCryptoError,
    purged_envelope_stub,
    seal_secret_for_agent,
    sign_job_envelope,
)

_REPORTABLE_STATUSES = frozenset({
    CLUSTER_JOB_STATUS_RUNNING,
    CLUSTER_JOB_STATUS_SUCCEEDED,
    CLUSTER_JOB_STATUS_FAILED,
    CLUSTER_JOB_STATUS_ROLLED_BACK,
})
_STATUS_TO_PROMO_ENV = {
    CLUSTER_JOB_STATUS_RUNNING: (PROMOTION_STATUS_DEPLOYING, None),
    CLUSTER_JOB_STATUS_SUCCEEDED: (PROMOTION_STATUS_LIVE, ENV_STATUS_LIVE),
    CLUSTER_JOB_STATUS_FAILED: (PROMOTION_STATUS_FAILED, ENV_STATUS_FAILED),
    CLUSTER_JOB_STATUS_ROLLED_BACK: (PROMOTION_STATUS_ROLLED_BACK, ENV_STATUS_DEGRADED),
}


class ClusterAgentError(ValueError):
    """Domain error carrying an HTTP status code for Cluster Agent control-plane failures."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _assert_sandbox_container_safe(container: Any) -> None:
    if not isinstance(container, Mapping):
        raise ClusterPolicyError("Sandbox job container entries must be mappings.")
    image = str(container.get("image") or "").strip()
    if not ATTESTED_DIGEST_RE.search(image.lower()):
        raise ClusterPolicyError("Sandbox job container image must be pinned with '@sha256:<64-hex>'.")
    sc = container.get("securityContext")
    if not isinstance(sc, Mapping):
        raise ClusterPolicyError("Sandbox job container must declare securityContext.")
    caps = sc.get("capabilities")
    raw_drop = caps.get("drop") if isinstance(caps, Mapping) else None
    if not isinstance(raw_drop, (list, tuple)):
        raise ClusterPolicyError("Sandbox job container securityContext.capabilities.drop must be a list.")
    drops = [str(item).upper() for item in raw_drop]
    if (
        sc.get("runAsNonRoot") is not True
        or sc.get("readOnlyRootFilesystem") is not True
        or sc.get("allowPrivilegeEscalation") is not False
        or "ALL" not in drops
    ):
        raise ClusterPolicyError("Sandbox job container violates hardened non-root read-only SecurityContext.")
    _assert_sandbox_container_no_secrets(container)


def _assert_sandbox_container_no_secrets(container: Mapping[str, Any]) -> None:
    env_from = container.get("envFrom")
    if env_from is not None and not isinstance(env_from, list):
        raise ClusterPolicyError("Sandbox job container envFrom must be a list.")
    for entry in env_from or ():
        if not isinstance(entry, Mapping):
            raise ClusterPolicyError("Sandbox job container envFrom entries must be mappings.")
        if entry.get("secretRef"):
            raise ClusterPolicyError("Sandbox job must not mount Secret envFrom/secretRef.")
    env_list = container.get("env")
    if env_list is not None and not isinstance(env_list, list):
        raise ClusterPolicyError("Sandbox job container env must be a list.")
    for env_item in env_list or ():
        if not isinstance(env_item, Mapping):
            raise ClusterPolicyError("Sandbox job container env entries must be mappings.")
        val_from = env_item.get("valueFrom")
        if isinstance(val_from, Mapping) and val_from.get("secretKeyRef"):
            raise ClusterPolicyError("Sandbox job must not reference Secret env.valueFrom.secretKeyRef.")


def _assert_sandbox_projected_safe(proj: Any) -> None:
    if proj is None:
        return
    if not isinstance(proj, Mapping):
        raise ClusterPolicyError("Sandbox job projected volume must be a mapping.")
    sources = proj.get("sources")
    if sources is not None and not isinstance(sources, list):
        raise ClusterPolicyError("Sandbox job projected.sources must be a list.")
    for src in sources or ():
        if not isinstance(src, Mapping):
            raise ClusterPolicyError("Sandbox job projected.sources entries must be mappings.")
        if src.get("secret"):
            raise ClusterPolicyError("Sandbox job must not mount projected Secret volumes.")


def _assert_sandbox_volumes_safe(volumes: Any) -> None:
    if volumes is None:
        return
    if not isinstance(volumes, list):
        raise ClusterPolicyError("Sandbox job volumes must be a list.")
    for vol in volumes:
        if not isinstance(vol, Mapping):
            raise ClusterPolicyError("Sandbox job volume entries must be mappings.")
        if vol.get("secret"):
            raise ClusterPolicyError("Sandbox job must not mount Kubernetes Secret volumes.")
        _assert_sandbox_projected_safe(vol.get("projected"))


def _assert_sandbox_job_spec_safe(job_spec: Mapping[str, Any]) -> None:
    if job_spec.get("kind") != "Job":
        raise ClusterPolicyError("Sandbox job_spec must declare kind='Job'.")
    spec = job_spec.get("spec") if isinstance(job_spec.get("spec"), Mapping) else {}
    template = spec.get("template") if isinstance(spec.get("template"), Mapping) else {}
    pod_spec = template.get("spec") if isinstance(template.get("spec"), Mapping) else {}
    if pod_spec.get("automountServiceAccountToken") is not False:
        raise ClusterPolicyError("Sandbox job must set automountServiceAccountToken: false.")
    if pod_spec.get("ephemeralContainers"):
        raise ClusterPolicyError("Sandbox job must not declare ephemeralContainers.")
    if pod_spec.get("imagePullSecrets"):
        raise ClusterPolicyError("Sandbox job must not declare imagePullSecrets.")
    _assert_sandbox_volumes_safe(pod_spec.get("volumes"))
    raw_c, raw_i = pod_spec.get("containers"), pod_spec.get("initContainers")
    if raw_c is not None and not isinstance(raw_c, list):
        raise ClusterPolicyError("Sandbox job containers must be a list.")
    if raw_i is not None and not isinstance(raw_i, list):
        raise ClusterPolicyError("Sandbox job initContainers must be a list.")
    containers = list(raw_c or ()) + list(raw_i or ())
    if not containers:
        raise ClusterPolicyError("Sandbox job_spec must define at least one container.")
    for container in containers:
        _assert_sandbox_container_safe(container)


def _prepare_sync_secret_payload(
    agent: PdlcClusterAgent,
    target_namespace: str,
    payload: Mapping[str, Any],
    secret_data: Optional[Mapping[str, str]],
) -> Dict[str, Any]:
    secret_name = validate_managed_secret_name(str(payload.get("secret_name") or ""))
    if secret_name not in set(agent.managed_secret_names or []):
        raise ClusterAgentError(
            f"Secret '{secret_name}' is not in cluster '{agent.cluster_slug}' managed_secret_names allowlist.",
            status_code=403,
        )
    if not secret_data:
        raise ClusterAgentError("sync_secret job requires non-empty secret_data to seal.", status_code=400)
    sealed = seal_secret_for_agent(
        agent.secret_encryption_public_key_x25519, secret_data,
        kid=agent.key_id, aad_context=f"{agent.id}:{target_namespace}:{secret_name}",
    )
    fp = str(payload.get("secret_fingerprint_sha256") or payload.get("fingerprint_sha256") or "")
    result: Dict[str, Any] = {
        "secret_name": secret_name, "target_namespace": target_namespace,
        "sealed_secret": sealed, "fingerprint_sha256": fp, "secret_fingerprint_sha256": fp,
    }
    if payload.get("rollout_restart_annotation"):
        result["rollout_restart_annotation"] = str(payload["rollout_restart_annotation"])
    return result


def _prepare_job_payload(
    agent: PdlcClusterAgent,
    *,
    job_type: str,
    target_namespace: str,
    payload: Mapping[str, Any],
    secret_data: Optional[Mapping[str, str]],
) -> Dict[str, Any]:
    allowed = {str(n).strip().lower() for n in (agent.allowed_namespaces or [])}
    if job_type == CLUSTER_JOB_TYPE_EPHEMERAL_SANDBOX_CHECK:
        if not agent.sandbox_namespace or target_namespace != agent.sandbox_namespace or target_namespace in allowed:
            raise ClusterAgentError(
                "ephemeral_sandbox_check jobs may execute only in the agent's isolated sandbox_namespace.",
                status_code=403,
            )
        job_spec = payload.get("job_spec")
        if not isinstance(job_spec, Mapping):
            raise ClusterPolicyError("ephemeral_sandbox_check payload requires a mapping job_spec.")
        _assert_sandbox_job_spec_safe(job_spec)
        return dict(payload)
    if target_namespace not in allowed:
        raise ClusterAgentError(
            f"Target namespace '{target_namespace}' is not in cluster '{agent.cluster_slug}' allowed_namespaces.",
            status_code=403,
        )
    if job_type == CLUSTER_JOB_TYPE_DEPLOY:
        return validate_deploy_payload(payload)
    if job_type == CLUSTER_JOB_TYPE_SYNC_SECRET:
        return _prepare_sync_secret_payload(agent, target_namespace, payload, secret_data)
    return dict(payload)


def enqueue_cluster_job(
    db: Session,
    workspace_id: UUID,
    *,
    agent: PdlcClusterAgent,
    job_type: str,
    target_namespace: str,
    payload: Mapping[str, Any],
    promotion_id: Optional[UUID] = None,
    secret_data: Optional[Mapping[str, str]] = None,
    ttl_seconds: Optional[int] = None,
    actor_id: Optional[int] = None,
) -> PdlcClusterJob:
    """Validate namespace/secret/digest policy, sign & seal job envelope, and queue ``PdlcClusterJob``."""
    if agent.workspace_id != workspace_id:
        raise ClusterAgentError("Cluster agent does not belong to this workspace.", status_code=404)
    if agent.status != CLUSTER_STATUS_ONLINE or agent.revoked_at is not None:
        raise ClusterAgentError(f"Cluster agent '{agent.cluster_slug}' is not online (status: {agent.status}).", status_code=409)
    if job_type not in CLUSTER_JOB_TYPES:
        raise ClusterAgentError(f"Unsupported cluster job_type '{job_type}'.", status_code=400)
    clean_ns = str(target_namespace or "").strip().lower()
    expire_and_purge_stale_jobs(db, agent.id, _utc_now())
    try:
        prepared = _prepare_job_payload(
            agent, job_type=job_type, target_namespace=clean_ns, payload=payload, secret_data=secret_data,
        )
        job_id = uuid4()
        envelope, nonce, _ = sign_job_envelope(
            job_id=job_id, job_type=job_type, target_namespace=clean_ns,
            kid=agent.key_id, payload=prepared, ttl_seconds=ttl_seconds,
        )
    except (ClusterPolicyError, ClusterCryptoError) as exc:
        raise ClusterAgentError(str(exc), status_code=422) from None
    job = PdlcClusterJob(
        id=job_id, workspace_id=workspace_id, cluster_agent_id=agent.id, promotion_id=promotion_id,
        job_type=job_type, target_namespace=clean_ns, key_id=agent.key_id, nonce=nonce,
        signed_envelope=envelope, status=CLUSTER_JOB_STATUS_QUEUED, result_summary={},
    )
    db.add(job)
    db.flush()
    AuditService(db).add(
        workspace_id, actor_id, "pdlc.cluster.job_enqueued",
        resource_type="pdlc_cluster_job", resource_id=str(job.id), resource_name=f"{agent.cluster_slug}:{job_type}",
        details={"cluster_agent_id": str(agent.id), "job_type": job_type, "target_namespace": clean_ns, "key_id": agent.key_id},
    )
    return job


_NON_TERMINAL_PROMO_STATUSES = (
    PROMOTION_STATUS_PENDING,
    PROMOTION_STATUS_DEPLOYING,
    PROMOTION_STATUS_VERIFYING,
)
_ACTIVE_JOB_STATUSES = (
    CLUSTER_JOB_STATUS_QUEUED,
    CLUSTER_JOB_STATUS_LEASED,
    CLUSTER_JOB_STATUS_RUNNING,
)


def _envelope_is_expired(job: PdlcClusterJob, now: datetime) -> bool:
    ttl = int(getattr(config, "PDLC_CLUSTER_JOB_TTL_SECONDS", 300) or 300)
    if job.status == CLUSTER_JOB_STATUS_RUNNING:
        anchor = job.leased_at or job.created_at
        return anchor is not None and (anchor + timedelta(seconds=max(ttl, 300) + 300)) <= now
    env = job.signed_envelope if isinstance(job.signed_envelope, Mapping) else {}
    raw_exp = env.get("expires_at")
    if isinstance(raw_exp, str) and raw_exp.strip():
        try:
            return datetime.fromisoformat(raw_exp.replace("Z", "+00:00")) <= now
        except ValueError:
            return True
    return job.created_at is not None and (job.created_at + timedelta(seconds=ttl)) <= now


def _expire_single_job(db: Session, job: PdlcClusterJob, now: datetime) -> None:
    job.status = CLUSTER_JOB_STATUS_EXPIRED
    job.completed_at = now
    job.signed_envelope = purged_envelope_stub(job)
    if job.promotion_id is None:
        return
    promo = (
        db.query(PdlcEnvironmentPromotion)
        .filter(
            PdlcEnvironmentPromotion.id == job.promotion_id,
            PdlcEnvironmentPromotion.workspace_id == job.workspace_id,
        )
        .with_for_update()
        .first()
    )
    if promo is not None and promo.status in _NON_TERMINAL_PROMO_STATUSES:
        promo.status = PROMOTION_STATUS_FAILED
        promo.health_summary = {
            **dict(promo.health_summary or {}),
            "error": "cluster_job_expired",
            "job_id": str(job.id),
        }


def expire_and_purge_stale_jobs(db: Session, agent_id: UUID, now: datetime) -> int:
    """Expire stale queued/leased/running jobs, purge ciphertext, and fail abandoned promotions."""
    active_jobs = (
        db.query(PdlcClusterJob)
        .filter(PdlcClusterJob.cluster_agent_id == agent_id, PdlcClusterJob.status.in_(_ACTIVE_JOB_STATUSES))
        .with_for_update(skip_locked=True)
        .all()
    )
    expired_count = 0
    for job in active_jobs:
        if _envelope_is_expired(job, now):
            _expire_single_job(db, job, now)
            expired_count += 1
    if expired_count:
        db.flush()
    return expired_count


def sweep_expired_cluster_jobs(
    db: Session, *, workspace_id: Optional[UUID] = None, now: Optional[datetime] = None,
) -> int:
    """Expire stale queued/leased/running jobs across agents and reconcile promotions (write paths/workers only)."""
    ts = now or _utc_now()
    query = db.query(PdlcClusterJob).filter(PdlcClusterJob.status.in_(_ACTIVE_JOB_STATUSES))
    if workspace_id is not None:
        query = query.filter(PdlcClusterJob.workspace_id == workspace_id)
    expired_count = 0
    for job in query.with_for_update(skip_locked=True).all():
        if _envelope_is_expired(job, ts):
            _expire_single_job(db, job, ts)
            expired_count += 1
    if expired_count:
        db.flush()
    return expired_count


def _maybe_refresh_poll_credential(agent: PdlcClusterAgent, now: datetime, mint_fn: Any) -> Optional[str]:
    poll_ttl = int(getattr(config, "PDLC_CLUSTER_POLL_TTL_SECONDS", 86400) or 86400)
    refresh_window = timedelta(seconds=max(300, poll_ttl // 4))
    if agent.poll_credential_expires_at is None or (agent.poll_credential_expires_at - now) > refresh_window:
        return None
    old_hash = agent.poll_credential_hash
    rotated, new_hash, new_exp = mint_fn(now)
    agent.poll_credential_hash = new_hash
    agent.poll_credential_expires_at = new_exp
    if old_hash:
        overlap = {
            "prev_poll_credential_hash": old_hash,
            "prev_poll_credential_expires_at": (now + timedelta(seconds=OVERLAP_WINDOW_SECONDS)).isoformat(),
            "prev_agent_public_key_ed25519": agent.agent_public_key_ed25519,
        }
        agent.capabilities = set_overlap_meta(agent.capabilities, overlap)
    return rotated


def poll_cluster_jobs_with_minter(
    db: Session,
    agent: PdlcClusterAgent,
    *,
    mint_fn: Any,
    max_jobs: int = 5,
    agent_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Expire & purge stale jobs, refresh heartbeat, lease queued jobs, and optionally rotate poll credential."""
    now = _utc_now()
    expire_and_purge_stale_jobs(db, agent.id, now)
    agent.last_heartbeat_at = now
    if agent.status != CLUSTER_STATUS_REVOKED:
        agent.status = CLUSTER_STATUS_ONLINE
    if agent_version:
        agent.agent_version = str(agent_version).strip()[:32]
    queued = (
        db.query(PdlcClusterJob)
        .filter(
            PdlcClusterJob.workspace_id == agent.workspace_id,
            PdlcClusterJob.cluster_agent_id == agent.id,
            PdlcClusterJob.status == CLUSTER_JOB_STATUS_QUEUED,
        )
        .order_by(PdlcClusterJob.created_at.asc())
        .with_for_update(skip_locked=True)
        .limit(max(1, min(20, int(max_jobs or 5))))
        .all()
    )
    for job in queued:
        job.status = CLUSTER_JOB_STATUS_LEASED
        job.leased_at = now
    rotated = _maybe_refresh_poll_credential(agent, now, mint_fn)
    exp_iso = agent.poll_credential_expires_at.isoformat() if agent.poll_credential_expires_at else None
    rotate_requested = CAPABILITY_KEY_ROTATION_REQUESTED in (agent.capabilities or [])
    db.flush()
    return {
        "cluster_id": str(agent.id),
        "key_id": agent.key_id,
        "jobs": [serialize_leased_job(j) for j in queued],
        "rotated_poll_credential": rotated,
        "rotated_poll_credential_expires_at": exp_iso if rotated else None,
        "poll_credential_expires_at": exp_iso,
        "rotate_keys_requested": rotate_requested,
        "server_time": now.isoformat(),
    }


def _update_env_after_report(
    db: Session, agent: PdlcClusterAgent, promo: PdlcEnvironmentPromotion, promo_status: str, env_status: Optional[str],
) -> None:
    if env_status is None:
        return
    env = (
        db.query(PdlcAppEnvironment)
        .filter(PdlcAppEnvironment.id == promo.environment_id, PdlcAppEnvironment.workspace_id == agent.workspace_id)
        .with_for_update()
        .first()
    )
    if env is None or env.deploy_bridge_mode != BRIDGE_MODE_CLUSTER_AGENT:
        return
    cfg_slug = str((env.bridge_config or {}).get("cluster_slug") or "").strip().lower()
    if cfg_slug != str(agent.cluster_slug or "").strip().lower():
        return
    newer_live = (
        db.query(PdlcEnvironmentPromotion.id)
        .filter(
            PdlcEnvironmentPromotion.workspace_id == agent.workspace_id,
            PdlcEnvironmentPromotion.environment_id == env.id,
            PdlcEnvironmentPromotion.status == PROMOTION_STATUS_LIVE,
            PdlcEnvironmentPromotion.id != promo.id,
            PdlcEnvironmentPromotion.created_at > promo.created_at,
        )
        .first()
    )
    if newer_live is not None:
        return
    env.status = env_status
    if promo_status == PROMOTION_STATUS_LIVE:
        env.last_deployed_digest = promo.image_digest


def _sync_promotion_from_job_report(
    db: Session, agent: PdlcClusterAgent, job: PdlcClusterJob, *, new_status: str, summary: Mapping[str, Any],
) -> None:
    if job.promotion_id is None:
        return
    promo = (
        db.query(PdlcEnvironmentPromotion)
        .filter(PdlcEnvironmentPromotion.id == job.promotion_id, PdlcEnvironmentPromotion.workspace_id == agent.workspace_id)
        .with_for_update()
        .first()
    )
    if promo is None:
        return
    promo_status, env_status = _STATUS_TO_PROMO_ENV[new_status]
    promo.status = promo_status
    promo.cluster_job_id = job.id
    promo.health_summary = {
        **dict(promo.health_summary or {}),
        **dict(summary),
        "cluster_agent_id": str(agent.id),
        "cluster_slug": agent.cluster_slug,
        "cluster_job_id": str(job.id),
        "cluster_job_status": new_status,
    }
    _update_env_after_report(db, agent, promo, promo_status, env_status)


def report_cluster_job(
    db: Session,
    agent: PdlcClusterAgent,
    *,
    job_id: UUID,
    new_status: str,
    result_summary: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Update job outcome, purge ``signed_envelope`` ciphertext on terminal status, and update Promotion."""
    clean_status = str(new_status or "").strip().lower()
    if clean_status not in _REPORTABLE_STATUSES:
        raise ClusterAgentError(
            f"Invalid job report status '{new_status}'. Expected one of {', '.join(sorted(_REPORTABLE_STATUSES))}.",
            status_code=400,
        )
    now = _utc_now()
    expire_and_purge_stale_jobs(db, agent.id, now)
    job = (
        db.query(PdlcClusterJob)
        .filter(
            PdlcClusterJob.id == job_id,
            PdlcClusterJob.workspace_id == agent.workspace_id,
            PdlcClusterJob.cluster_agent_id == agent.id,
        )
        .with_for_update()
        .first()
    )
    if job is None:
        raise ClusterAgentError("Cluster job not found for this agent.", status_code=404)
    if job.status in CLUSTER_JOB_TERMINAL_STATUSES:
        raise ClusterAgentError(f"Cluster job is already in terminal status '{job.status}'.", status_code=409)
    summary = dict(result_summary or {})
    job.status = clean_status
    job.result_summary = {**dict(job.result_summary or {}), **summary}
    agent.last_heartbeat_at = now
    if clean_status in CLUSTER_JOB_TERMINAL_STATUSES:
        job.completed_at = now
        job.signed_envelope = purged_envelope_stub(job)
    _sync_promotion_from_job_report(db, agent, job, new_status=clean_status, summary=summary)
    db.flush()
    AuditService(db).add(
        agent.workspace_id, None, "pdlc.cluster.job_reported",
        resource_type="pdlc_cluster_job", resource_id=str(job.id), resource_name=f"{agent.cluster_slug}:{job.job_type}",
        details={"cluster_agent_id": str(agent.id), "status": clean_status, "promotion_id": str(job.promotion_id) if job.promotion_id else None},
    )
    return serialize_cluster_job(job)


def find_online_cluster_agent(
    db: Session, workspace_id: UUID, *, cluster_slug: Optional[str], target_namespace: str,
) -> PdlcClusterAgent:
    """Resolve an online workspace ``PdlcClusterAgent`` authorized for ``target_namespace`` (fail closed)."""
    slug = str(cluster_slug or "").strip().lower()
    if not slug:
        raise ClusterAgentError("Environment bridge_config.cluster_slug is required for cluster_agent mode.", status_code=422)
    agent = (
        db.query(PdlcClusterAgent)
        .filter(
            PdlcClusterAgent.workspace_id == workspace_id,
            PdlcClusterAgent.cluster_slug == slug,
            PdlcClusterAgent.status == CLUSTER_STATUS_ONLINE,
            PdlcClusterAgent.revoked_at.is_(None),
        )
        .first()
    )
    if agent is None:
        raise ClusterAgentError(f"No online Cluster Agent found for cluster_slug '{slug}'.", status_code=422)
    ns = str(target_namespace or "").strip().lower()
    if ns not in set(agent.allowed_namespaces or []):
        raise ClusterAgentError(
            f"Namespace '{ns}' is not in online Cluster Agent '{slug}' allowed_namespaces.",
            status_code=403,
        )
    return agent


def enqueue_promotion_deploy_job(
    db: Session,
    workspace_id: UUID,
    *,
    app: PdlcApp,
    env: PdlcAppEnvironment,
    promo: PdlcEnvironmentPromotion,
    image_digest: str,
    image_ref: str,
    commit_sha: str,
    actor_id: Optional[int],
) -> Tuple[PdlcClusterAgent, PdlcClusterJob]:
    """Find the app environment's online Cluster Agent and enqueue a hardened signed ``deploy`` job."""
    bridge_cfg = env.bridge_config if isinstance(env.bridge_config, Mapping) else {}
    agent = find_online_cluster_agent(
        db, workspace_id, cluster_slug=bridge_cfg.get("cluster_slug"), target_namespace=env.namespace,
    )
    deployment_name = sanitize_dns_slug(app.name)
    pinned_image = image_ref if "@sha256:" in image_ref.lower() else f"{image_ref}@{image_digest}"
    manifest = _deployment_doc(deployment_name, env.namespace, env.env_name, pinned_image, env.replicas)
    egress_hosts = derive_server_egress_hosts(env.guardrail_mode)
    configmap_manifest = _configmap_doc(deployment_name, env.namespace, env.env_name, env.guardrail_mode, egress_hosts)
    job = enqueue_cluster_job(
        db, workspace_id, agent=agent, job_type=CLUSTER_JOB_TYPE_DEPLOY,
        target_namespace=env.namespace, promotion_id=promo.id, actor_id=actor_id,
        payload={
            "deployment_name": deployment_name, "image": pinned_image, "expected_digest": image_digest,
            "manifest": manifest, "configmap_manifest": configmap_manifest,
            "app_id": str(app.id), "app_name": app.name, "env_name": env.env_name,
            "image_digest": image_digest, "image_ref": pinned_image, "commit_sha": commit_sha,
            "replicas": env.replicas, "guardrail_mode": env.guardrail_mode, "provenance_verified": True,
        },
    )
    promo.cluster_job_id = job.id
    promo.status = PROMOTION_STATUS_DEPLOYING
    promo.health_summary = {
        **dict(promo.health_summary or {}),
        "cluster_agent_id": str(agent.id),
        "cluster_slug": agent.cluster_slug,
        "cluster_job_id": str(job.id),
    }
    db.flush()
    return agent, job


def _sandbox_container_spec(clean_image: str, argv: List[str]) -> Dict[str, Any]:
    return {
        "name": "sandbox-check",
        "image": clean_image,
        "command": argv,
        "securityContext": {
            "runAsNonRoot": True,
            "readOnlyRootFilesystem": True,
            "allowPrivilegeEscalation": False,
            "capabilities": {"drop": ["ALL"]},
        },
        "resources": {
            "requests": {"cpu": "100m", "memory": "128Mi"},
            "limits": {"cpu": "500m", "memory": "512Mi"},
        },
    }


def build_ephemeral_sandbox_job_spec(
    *, job_name: str, namespace: str, image_ref: str, command: Sequence[str],
) -> Dict[str, Any]:
    """Build a hardened, zero-Secret K8s Job spec for ``ephemeral_sandbox_check``."""
    clean_name = sanitize_dns_slug(job_name, fallback="sandbox-check", max_len=48)
    clean_image = str(image_ref or "").strip()
    if not ATTESTED_DIGEST_RE.search(clean_image.lower()):
        raise ClusterPolicyError("Ephemeral sandbox check requires an immutable '@sha256:<64-hex>' image_ref.")
    argv = [str(arg) for arg in command if str(arg).strip()]
    if not argv:
        raise ClusterPolicyError("Ephemeral sandbox check requires a non-empty command.")
    labels = {"automatos.ai/job-type": CLUSTER_JOB_TYPE_EPHEMERAL_SANDBOX_CHECK}
    return {
        "apiVersion": "batch/v1", "kind": "Job",
        "metadata": {"name": clean_name, "namespace": namespace, "labels": labels},
        "spec": {
            "backoffLimit": 0,
            "template": {
                "metadata": {"labels": labels},
                "spec": {
                    "restartPolicy": "Never",
                    "automountServiceAccountToken": False,
                    "securityContext": {
                        "runAsNonRoot": True, "runAsUser": 10001,
                        "seccompProfile": {"type": "RuntimeDefault"},
                    },
                    "containers": [_sandbox_container_spec(clean_image, argv)],
                },
            },
        },
    }


def enqueue_ephemeral_sandbox_check_job(
    db: Session,
    workspace_id: UUID,
    *,
    agent: PdlcClusterAgent,
    target_namespace: Optional[str] = None,
    image_ref: str,
    command: Sequence[str],
    timeout_seconds: int = 300,
    actor_id: Optional[int] = None,
) -> PdlcClusterJob:
    """Enqueue an isolated ``ephemeral_sandbox_check`` job strictly in ``agent.sandbox_namespace``."""
    ns = str(target_namespace or agent.sandbox_namespace or "").strip().lower()
    allowed = {str(n).strip().lower() for n in (agent.allowed_namespaces or [])}
    if not agent.sandbox_namespace or ns != agent.sandbox_namespace or ns in allowed:
        raise ClusterAgentError(
            "ephemeral_sandbox_check must target the agent's isolated sandbox_namespace (never dev/stg/prod).",
            status_code=403,
        )
    try:
        job_spec = build_ephemeral_sandbox_job_spec(
            job_name=f"sbx-{uuid4().hex[:10]}", namespace=ns, image_ref=image_ref, command=command,
        )
    except ClusterPolicyError as exc:
        raise ClusterAgentError(str(exc), status_code=422) from None
    return enqueue_cluster_job(
        db,
        workspace_id,
        agent=agent,
        job_type=CLUSTER_JOB_TYPE_EPHEMERAL_SANDBOX_CHECK,
        target_namespace=ns,
        payload={
            "job_spec": job_spec,
            "timeout_seconds": max(30, min(900, int(timeout_seconds or 300))),
            "egress_policy": "default_deny",
        },
        actor_id=actor_id,
    )


def list_cluster_jobs(db: Session, workspace_id: UUID, cluster_id: UUID, *, limit: int = 50) -> List[Dict[str, Any]]:
    """Read-only list of sanitized jobs for one workspace Cluster Agent (zero ciphertext)."""
    agent = (
        db.query(PdlcClusterAgent.id)
        .filter(PdlcClusterAgent.workspace_id == workspace_id, PdlcClusterAgent.id == cluster_id)
        .first()
    )
    if agent is None:
        raise ClusterAgentError("Cluster agent not found.", status_code=404)
    rows = (
        db.query(PdlcClusterJob)
        .filter(PdlcClusterJob.workspace_id == workspace_id, PdlcClusterJob.cluster_agent_id == cluster_id)
        .order_by(PdlcClusterJob.created_at.desc())
        .limit(max(1, min(100, int(limit or 50))))
        .all()
    )
    return [serialize_cluster_job(r) for r in rows]
