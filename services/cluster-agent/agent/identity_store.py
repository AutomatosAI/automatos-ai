"""Persistence of agent cryptographic identity in ``automatos-agent-identity`` Secret."""
from __future__ import annotations

import base64
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

import httpx

from agent.k8s_client import K8sApiError, K8sClientProtocol

logger = logging.getLogger(__name__)

IDENTITY_SECRET_LABELS = {
    "app.kubernetes.io/managed-by": "automatos-cluster-agent",
    "automatos.ai/identity-secret": "true",
}
REQUIRED_IDENTITY_KEYS = (
    "cluster_id",
    "key_id",
    "poll_credential",
    "ed25519_private_key_b64",
    "x25519_private_key_b64",
)
RETAINED_X25519_MAX_AGE_SECONDS = 600.0
DEFAULT_PERSIST_RETRIES = 3


@dataclass(frozen=True)
class PersistedIdentity:
    """Serialized cluster agent identity stored in its namespace-scoped identity Secret."""

    cluster_id: str
    key_id: str
    poll_credential: str
    ed25519_private_key_b64: str
    x25519_private_key_b64: str
    poll_credential_expires_at: Optional[str] = None
    control_plane_public_key_ed25519: Optional[str] = None
    control_plane_kid: Optional[str] = None
    retained_x25519_keys: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


def _b64_encode(value: str) -> str:
    return base64.b64encode(value.encode("utf-8")).decode("ascii")


def _b64_decode(data: Mapping[str, str], key: str) -> Optional[str]:
    raw = data.get(key)
    if not raw:
        return None
    return base64.b64decode(raw).decode("utf-8")


def prune_retained_x25519_keys(
    entries: Mapping[str, Mapping[str, Any]],
    *,
    now: Optional[float] = None,
    max_age_seconds: float = RETAINED_X25519_MAX_AGE_SECONDS,
) -> dict[str, dict[str, Any]]:
    """Keep only retained X25519 private keys within ``max_age_seconds``."""
    cutoff = (time.time() if now is None else float(now)) - float(max_age_seconds)
    kept: dict[str, dict[str, Any]] = {}
    for kid, meta in entries.items():
        if not isinstance(meta, Mapping):
            continue
        priv_b64 = str(meta.get("private_key_b64") or "").strip()
        try:
            retained_at = float(meta.get("retained_at", 0.0))
        except (TypeError, ValueError):
            continue
        if priv_b64 and retained_at >= cutoff:
            kept[str(kid)] = {"private_key_b64": priv_b64, "retained_at": retained_at}
    return kept


def _decode_retained_keys(data: Mapping[str, str], now: Optional[float]) -> dict[str, dict[str, Any]]:
    raw_json = _b64_decode(data, "retained_x25519_keys")
    if not raw_json:
        return {}
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, Mapping):
        return {}
    return prune_retained_x25519_keys(parsed, now=now)


def load_persisted_identity(
    k8s_client: K8sClientProtocol,
    *,
    namespace: str,
    secret_name: str,
    now: Optional[float] = None,
) -> Optional[PersistedIdentity]:
    """Load persisted identity from ``automatos-agent-identity``, or None if uninitialized."""
    secret = k8s_client.get_secret(namespace, secret_name)
    if not isinstance(secret, Mapping):
        return None
    data = secret.get("data")
    if not isinstance(data, Mapping) or not all(data.get(k) for k in REQUIRED_IDENTITY_KEYS):
        return None
    return PersistedIdentity(
        cluster_id=_b64_decode(data, "cluster_id") or "",
        key_id=_b64_decode(data, "key_id") or "",
        poll_credential=_b64_decode(data, "poll_credential") or "",
        ed25519_private_key_b64=_b64_decode(data, "ed25519_private_key_b64") or "",
        x25519_private_key_b64=_b64_decode(data, "x25519_private_key_b64") or "",
        poll_credential_expires_at=_b64_decode(data, "poll_credential_expires_at"),
        control_plane_public_key_ed25519=_b64_decode(data, "control_plane_public_key_ed25519"),
        control_plane_kid=_b64_decode(data, "control_plane_kid"),
        retained_x25519_keys=_decode_retained_keys(data, now),
    )


def save_persisted_identity(
    k8s_client: K8sClientProtocol,
    *,
    namespace: str,
    secret_name: str,
    identity: PersistedIdentity,
    max_attempts: int = DEFAULT_PERSIST_RETRIES,
    sleep_fn: Callable[[float], None] = time.sleep,
    now: Optional[float] = None,
) -> None:
    """Persist cluster agent identity into ``automatos-agent-identity`` with retry."""
    encoded: dict[str, str] = {
        "cluster_id": _b64_encode(identity.cluster_id),
        "key_id": _b64_encode(identity.key_id),
        "poll_credential": _b64_encode(identity.poll_credential),
        "ed25519_private_key_b64": _b64_encode(identity.ed25519_private_key_b64),
        "x25519_private_key_b64": _b64_encode(identity.x25519_private_key_b64),
    }
    if identity.poll_credential_expires_at:
        encoded["poll_credential_expires_at"] = _b64_encode(identity.poll_credential_expires_at)
    if identity.control_plane_public_key_ed25519:
        encoded["control_plane_public_key_ed25519"] = _b64_encode(
            identity.control_plane_public_key_ed25519
        )
    if identity.control_plane_kid:
        encoded["control_plane_kid"] = _b64_encode(identity.control_plane_kid)
    pruned = prune_retained_x25519_keys(identity.retained_x25519_keys, now=now)
    if pruned:
        encoded["retained_x25519_keys"] = _b64_encode(json.dumps(pruned, sort_keys=True))

    attempts = max(1, int(max_attempts))
    for attempt in range(1, attempts + 1):
        try:
            k8s_client.upsert_secret(namespace, secret_name, encoded, dict(IDENTITY_SECRET_LABELS))
            return
        except (K8sApiError, httpx.HTTPError, OSError) as exc:
            if attempt >= attempts:
                raise
            logger.warning(
                "Persist identity attempt %d/%d failed: %s; retrying", attempt, attempts, exc
            )
            sleep_fn(0.25 * attempt)
