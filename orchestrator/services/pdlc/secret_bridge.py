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
    store_ref = str(bridge_config.get("external_secret_store") or "automatos-secret-store").strip()
    remote_key = f"automatos/{workspace_slug}/{app_slug}/{env_name}/webhook"
    return {
        "mode": SECRET_DELIVERY_EXTERNAL_SECRETS,
        "store_ref": store_ref,
        "remote_key": remote_key,
        "secret_env_key": secret_env_key,
        "fingerprint_sha256": fingerprint_sha256,
        "status": "external_secret_ref_ready",
        "plaintext_in_git": False,
    }


def _dispatch_sealed_secrets(
    app_slug: str,
    env_name: str,
    secret_env_key: str,
    fingerprint_sha256: str,
    bridge_config: Mapping[str, Any],
) -> Dict[str, Any]:
    has_cert = bool(str(bridge_config.get("sealed_secrets_cert_pem") or "").strip())
    return {
        "mode": SECRET_DELIVERY_SEALED_SECRETS,
        "target_secret_name": f"{app_slug}-{env_name}-webhook-secret",
        "public_cert_configured": has_cert,
        "secret_env_key": secret_env_key,
        "fingerprint_sha256": fingerprint_sha256,
        "status": "sealed_secret_ready" if has_cert else "awaiting_sealed_secrets_cert",
        "plaintext_in_git": False,
    }


def _dispatch_cluster_agent(
    app_slug: str,
    env_name: str,
    secret_env_key: str,
    fingerprint_sha256: str,
    bridge_config: Mapping[str, Any],
) -> Dict[str, Any]:
    cluster_slug = str(bridge_config.get("cluster_slug") or "").strip() or None
    return {
        "mode": SECRET_DELIVERY_CLUSTER_AGENT,
        "cluster_slug": cluster_slug,
        "target_secret_name": f"{app_slug}-{env_name}-webhook-secret",
        "secret_env_key": secret_env_key,
        "fingerprint_sha256": fingerprint_sha256,
        "status": "queued_for_cluster_agent_hook",
        "plaintext_in_git": False,
    }


def dispatch_secret_sync(
    delivery_mode: str,
    *,
    workspace_slug: str,
    app_slug: str,
    env_name: str,
    secret_env_key: str,
    secret_value: str,
    bridge_config: Optional[Mapping[str, Any]] = None,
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
    return _dispatch_cluster_agent(app_s, env_s, secret_env_key, fp, cfg)


def assert_no_plaintext_secrets(payload: Any, known_secrets: Sequence[str] = ()) -> None:
    """Fail closed if any known secret or secret-shaped token leaks into ``payload``."""
    serialized = payload if isinstance(payload, str) else json.dumps(payload, default=str)
    for secret_val in known_secrets:
        if secret_val and secret_val in serialized:
            raise SecretBridgeError("Plaintext secret leaked into persisted or rendered output.")
    if _SECRET_SHAPE_RE.search(serialized):
        raise SecretBridgeError("Secret-shaped token detected in persisted or rendered output.")
