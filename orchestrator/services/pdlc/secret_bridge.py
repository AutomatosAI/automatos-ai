"""PRD-326 Wave 2A (US-202): Per-environment HMAC secret bridge.

Mints isolated 32-byte CSPRNG signing secrets per environment (``dev`` / ``stg`` /
``prod``), computes SHA-256 fingerprints, and exposes zero-plaintext dispatch hooks
for ``external_secrets``, ``sealed_secrets``, and ``cluster_agent`` (Wave 2B hook).

Hard security invariant: NEVER persists or returns plaintext secret values in
``secret_metadata``, YAML, chat cards, or audit payloads.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from core.models.pdlc_blueprints import (
    SECRET_DELIVERY_CLUSTER_AGENT,
    SECRET_DELIVERY_EXTERNAL_SECRETS,
    SECRET_DELIVERY_MODES,
    SECRET_DELIVERY_SEALED_SECRETS,
)
from services.workflow_engine import webhook_profiles

SECRET_BYTES = 32
_SLUG_RE = re.compile(r"[^a-z0-9-]+")
_SAFE_K8S_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{0,62}$")
_SECRET_SHAPE_RE = re.compile(r"(?:ddef_whsec_|whsec_|shpss_|sk-[A-Za-z0-9_-]{12,})[A-Za-z0-9_=-]{8,}")


class SecretBridgeError(ValueError):
    """Raised when a secret delivery mode or invariant check fails."""


def _slug(value: str, fallback: str = "app") -> str:
    cleaned = _SLUG_RE.sub("-", str(value or "").strip().lower()).strip("-")
    return cleaned[:48] or fallback


def validate_delivery_mode(mode: str) -> str:
    clean = str(mode or SECRET_DELIVERY_EXTERNAL_SECRETS).strip().lower()
    if clean not in SECRET_DELIVERY_MODES:
        raise SecretBridgeError(
            f"Unsupported secret_delivery_mode '{mode}'. Expected one of {', '.join(SECRET_DELIVERY_MODES)}."
        )
    return clean


def fingerprint_secret(secret_value: str) -> str:
    """Return the SHA-256 hex fingerprint of a secret value (never the value itself)."""
    return hashlib.sha256(secret_value.encode("utf-8")).hexdigest()


def mint_env_webhook_secret(profile: str = webhook_profiles.DDEF_HMAC) -> Tuple[str, str]:
    """Mint a fresh 32-byte CSPRNG signing secret and its SHA-256 fingerprint."""
    generated = webhook_profiles.generate_secret(profile)
    if generated is None:
        generated = webhook_profiles.DDEF_SECRET_PREFIX + secrets.token_urlsafe(SECRET_BYTES)
    return generated, fingerprint_secret(generated)


def build_secret_metadata_entry(
    env_name: str,
    *,
    secret_env_key: str,
    fingerprint_sha256: str,
    delivery_mode: str,
    dispatch: Mapping[str, Any],
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Build a non-secret metadata record safe for ``pdlc_automation_blueprints.secret_metadata``."""
    ts = (now or datetime.now(timezone.utc)).isoformat()
    return {
        "env_name": str(env_name).strip().lower(),
        "secret_env_key": str(secret_env_key).strip(),
        "fingerprint_sha256": str(fingerprint_sha256),
        "delivery_mode": validate_delivery_mode(delivery_mode),
        "status": str(dispatch.get("status") or "minted"),
        "remote_key": dispatch.get("remote_key"),
        "cluster_slug": dispatch.get("cluster_slug"),
        "plaintext_in_git": False,
        "rotated_at": ts,
    }


def _dispatch_external_secrets(
    workspace_slug: str,
    app_slug: str,
    env_name: str,
    secret_env_key: str,
    fingerprint_sha256: str,
    bridge_config: Mapping[str, Any],
) -> Dict[str, Any]:
    store_ref = str(
        bridge_config.get("secret_store_name") or bridge_config.get("external_secret_store") or ""
    ).strip()
    if not store_ref or not _SAFE_K8S_NAME_RE.fullmatch(store_ref):
        raise SecretBridgeError(
            "external_secrets mode requires a valid 'secret_store_name' in environment bridge_config."
        )
    remote_key = f"automatos/{workspace_slug}/{app_slug}/{env_name}/webhook"
    return {
        "mode": SECRET_DELIVERY_EXTERNAL_SECRETS,
        "store_ref": store_ref,
        "remote_key": remote_key,
        "secret_env_key": secret_env_key,
        "fingerprint_sha256": fingerprint_sha256,
        "status": "external_secret_ref_recorded",
        "plaintext_in_git": False,
    }


def _has_valid_encrypted_data(raw: Any) -> bool:
    if not isinstance(raw, Mapping) or not raw:
        return False
    return all(isinstance(k, str) and k.strip() and isinstance(v, str) and v.strip() for k, v in raw.items())


def _dispatch_sealed_secrets(
    app_slug: str,
    env_name: str,
    secret_env_key: str,
    fingerprint_sha256: str,
    bridge_config: Mapping[str, Any],
) -> Dict[str, Any]:
    cert_pem = str(
        bridge_config.get("sealed_secret_cert_pem") or bridge_config.get("sealed_secrets_cert_pem") or ""
    ).strip()
    if cert_pem and "PRIVATE KEY" in cert_pem.upper():
        raise SecretBridgeError("SealedSecret configuration must never contain a private key.")
    has_cert = bool(cert_pem) and ("BEGIN CERTIFICATE" in cert_pem or "BEGIN PUBLIC KEY" in cert_pem)
    raw_enc = bridge_config.get("encrypted_data")
    if raw_enc is not None and not _has_valid_encrypted_data(raw_enc):
        raise SecretBridgeError("sealed_secrets 'encrypted_data' must be a non-empty map of string ciphertexts.")
    pre_sealed = _has_valid_encrypted_data(raw_enc) or (has_cert and bridge_config.get("pre_sealed_verified") is True)
    if not has_cert and not pre_sealed:
        raise SecretBridgeError(
            "sealed_secrets mode requires pre-sealed 'encrypted_data' or a valid public 'sealed_secret_cert_pem'."
        )
    return {
        "mode": SECRET_DELIVERY_SEALED_SECRETS,
        "target_secret_name": f"{app_slug}-{env_name}-webhook-secret",
        "public_cert_configured": has_cert,
        "pre_sealed": pre_sealed,
        "secret_env_key": secret_env_key,
        "fingerprint_sha256": fingerprint_sha256,
        "status": "pre_sealed_verified" if pre_sealed else "sealed_secret_manifest_required",
        "plaintext_in_git": False,
    }


def _enqueue_cluster_secret_job(
    db: Any,
    workspace_id: Any,
    *,
    cluster_slug: str,
    target_namespace: str,
    target_secret_name: str,
    secret_env_key: str,
    secret_value: str,
    fingerprint_sha256: str,
    actor_id: Optional[int],
    rollout_restart_annotation: Optional[str] = None,
) -> Dict[str, Any]:
    from core.models.pdlc_clusters import CLUSTER_JOB_TYPE_SYNC_SECRET
    from services.pdlc.cluster_agent_service import ClusterAgentError, enqueue_cluster_job, find_online_cluster_agent

    payload: Dict[str, Any] = {
        "secret_name": target_secret_name,
        "fingerprint_sha256": fingerprint_sha256,
        "secret_fingerprint_sha256": fingerprint_sha256,
    }
    if rollout_restart_annotation:
        payload["rollout_restart_annotation"] = rollout_restart_annotation
    try:
        agent = find_online_cluster_agent(db, workspace_id, cluster_slug=cluster_slug, target_namespace=target_namespace)
        job = enqueue_cluster_job(
            db, workspace_id, agent=agent, job_type=CLUSTER_JOB_TYPE_SYNC_SECRET,
            target_namespace=target_namespace, payload=payload,
            secret_data={secret_env_key: secret_value}, actor_id=actor_id,
        )
    except ClusterAgentError as exc:
        raise SecretBridgeError(str(exc)) from None
    return {"cluster_agent_id": str(agent.id), "cluster_job_id": str(job.id), "key_id": agent.key_id, "status": "cluster_secret_job_queued"}


def _dispatch_cluster_agent(
    app_slug: str,
    env_name: str,
    secret_env_key: str,
    secret_value: str,
    fingerprint_sha256: str,
    bridge_config: Mapping[str, Any],
    *,
    db: Any = None,
    workspace_id: Any = None,
    target_namespace: Optional[str] = None,
    actor_id: Optional[int] = None,
    rollout_restart_annotation: Optional[str] = None,
) -> Dict[str, Any]:
    cluster_slug = str(bridge_config.get("cluster_slug") or "").strip()
    target_secret_name = str(bridge_config.get("secret_name") or f"{app_slug}-webhook-secret").strip().lower()
    if not cluster_slug or not _SAFE_K8S_NAME_RE.fullmatch(cluster_slug):
        raise SecretBridgeError("cluster_agent mode requires a valid 'cluster_slug' in environment bridge_config.")
    if not target_namespace:
        raise SecretBridgeError(
            "cluster_agent secret delivery requires both bridge_config.cluster_slug and target_namespace."
        )
    if db is None or workspace_id is None:
        raise SecretBridgeError(
            "cluster_agent secret delivery requires an active DB session and workspace_id to enqueue a sealed job."
        )
    base = {
        "mode": SECRET_DELIVERY_CLUSTER_AGENT,
        "cluster_slug": cluster_slug,
        "target_secret_name": target_secret_name,
        "secret_env_key": secret_env_key,
        "fingerprint_sha256": fingerprint_sha256,
        "plaintext_in_git": False,
    }
    enqueued = _enqueue_cluster_secret_job(
        db, workspace_id, cluster_slug=cluster_slug, target_namespace=target_namespace,
        target_secret_name=target_secret_name, secret_env_key=secret_env_key,
        secret_value=secret_value, fingerprint_sha256=fingerprint_sha256, actor_id=actor_id,
        rollout_restart_annotation=rollout_restart_annotation,
    )
    return {**base, **enqueued}


def dispatch_secret_sync(
    delivery_mode: str,
    *,
    workspace_slug: str,
    app_slug: str,
    env_name: str,
    secret_env_key: str,
    secret_value: str,
    bridge_config: Optional[Mapping[str, Any]] = None,
    db: Any = None,
    workspace_id: Any = None,
    target_namespace: Optional[str] = None,
    actor_id: Optional[int] = None,
    rollout_restart_annotation: Optional[str] = None,
) -> Dict[str, Any]:
    """Dispatch a minted env secret through the configured non-Git bridge. Never returns plaintext."""
    mode = validate_delivery_mode(delivery_mode)
    fp = fingerprint_secret(secret_value)
    cfg = bridge_config if isinstance(bridge_config, Mapping) else {}
    ws_s = _slug(workspace_slug, "workspace")
    app_s = _slug(app_slug, "app")
    env_s = _slug(env_name, "env")
    if mode == SECRET_DELIVERY_EXTERNAL_SECRETS:
        return _dispatch_external_secrets(ws_s, app_s, env_s, secret_env_key, fp, cfg)
    if mode == SECRET_DELIVERY_SEALED_SECRETS:
        return _dispatch_sealed_secrets(app_s, env_s, secret_env_key, fp, cfg)
    return _dispatch_cluster_agent(
        app_s, env_s, secret_env_key, secret_value, fp, cfg,
        db=db, workspace_id=workspace_id, target_namespace=target_namespace, actor_id=actor_id,
        rollout_restart_annotation=rollout_restart_annotation,
    )


def restaging_rollout_annotation(
    db: Any, workspace_id: Any, app_id: Any, env: Any, delivery_mode: str, fingerprint_sha256: str,
) -> Optional[str]:
    """Return a pod rollout annotation when restaging a ``cluster_agent`` secret with an existing promotion."""
    if delivery_mode != SECRET_DELIVERY_CLUSTER_AGENT or env is None:
        return None
    from core.models.pdlc_environments import PdlcEnvironmentPromotion

    exists = (
        db.query(PdlcEnvironmentPromotion.id)
        .filter(
            PdlcEnvironmentPromotion.workspace_id == workspace_id,
            PdlcEnvironmentPromotion.app_id == app_id,
            PdlcEnvironmentPromotion.environment_id == env.id,
        )
        .first()
        is not None
    )
    return f"automatos.ai/secret-fp={fingerprint_sha256[:12]}" if exists else None


def assert_no_plaintext_secrets(payload: Any, known_secrets: Sequence[str] = ()) -> None:
    """Fail closed if any known secret or secret-shaped token leaks into ``payload``."""
    serialized = payload if isinstance(payload, str) else json.dumps(payload, default=str)
    for secret_val in known_secrets:
        if secret_val and secret_val in serialized:
            raise SecretBridgeError("Plaintext secret leaked into persisted or rendered output.")
    if _SECRET_SHAPE_RE.search(serialized):
        raise SecretBridgeError("Secret-shaped token detected in persisted or rendered output.")
