"""PRD-326 Wave 2B (US-204): Cryptographic envelope signer, PoP verifier & X25519 secret sealer.

Provides:
- Ed25519 Proof-of-Possession (PoP) request verification for ``/poll``, ``/report``,
  and agent-initiated ``/rotate-keys`` (``±60s`` timestamp skew guard).
- Control-plane Ed25519 signed job envelopes embedding ``kid``, unique 32-byte ``nonce``,
  ``issued_at``, and ``expires_at`` (strictly capped at ``<= 300s`` / 5 minutes).
- ``X25519`` ephemeral ECDH + HKDF-SHA256 + AES-256-GCM sealed-box secret encryption
  encrypting per-environment secret payloads directly to the agent's active ``kid``.
- ``purged_envelope_stub(job)`` replacing ``signed_envelope`` ciphertext with a
  non-sensitive audit stub on ``completed_at`` / ``expired``.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Mapping, Optional, Tuple
from uuid import UUID

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from config import config

ENVELOPE_SCHEMA_VERSION = "cluster_job_envelope@1"
MAX_JOB_TTL_SECONDS = 300
DEFAULT_POP_SKEW_SECONDS = 60
SEALED_SECRET_ALG = "X25519-HKDF-SHA256-AES256GCM"
_LOCAL_DERIVE_CONTEXT = b"automatos-pdlc-cluster-signing-v1"
_EPHEMERAL_DEV_KEY_BYTES: Optional[bytes] = None


class ClusterCryptoError(ValueError):
    """Raised when cluster cryptographic material, signing, or sealing fails."""


def sha256_hex(value: str | bytes) -> str:
    """Return lowercase SHA-256 hex digest of ``value``."""
    raw = value.encode("utf-8") if isinstance(value, str) else value
    return hashlib.sha256(raw).hexdigest()


def _b64_decode_flexible(encoded: str) -> bytes:
    cleaned = str(encoded or "").strip()
    if not cleaned:
        raise ClusterCryptoError("Empty base64 cryptographic value.")
    pad = "=" * (-len(cleaned) % 4)
    try:
        return base64.b64decode(cleaned + pad, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise ClusterCryptoError(f"Invalid base64 encoding: {exc}") from None


def _b64_decode_strict_key(encoded: str, expected_len: int) -> bytes:
    cleaned = str(encoded or "").strip()
    if not cleaned:
        raise ClusterCryptoError("Empty key value.")
    pad = "=" * (-len(cleaned) % 4)
    for decoder in (base64.b64decode, base64.urlsafe_b64decode):
        try:
            raw = decoder(cleaned + pad)
        except (binascii.Error, ValueError):
            continue
        if len(raw) == expected_len:
            return raw
    raise ClusterCryptoError(f"Key must decode to {expected_len} raw bytes or valid PEM.")


def load_ed25519_public_key(raw_key: str) -> ed25519.Ed25519PublicKey:
    """Parse an Ed25519 public key from PEM or raw 32-byte base64."""
    text = str(raw_key or "").strip()
    if "BEGIN PUBLIC KEY" in text:
        try:
            loaded = serialization.load_pem_public_key(text.encode("utf-8"))
        except ValueError as exc:
            raise ClusterCryptoError(f"Invalid Ed25519 PEM public key: {exc}") from None
        if not isinstance(loaded, ed25519.Ed25519PublicKey):
            raise ClusterCryptoError("Provided PEM public key is not an Ed25519 key.")
        return loaded
    raw = _b64_decode_strict_key(text, 32)
    try:
        return ed25519.Ed25519PublicKey.from_public_bytes(raw)
    except ValueError as exc:
        raise ClusterCryptoError(f"Invalid Ed25519 public key bytes: {exc}") from None


def load_x25519_public_key(raw_key: str) -> x25519.X25519PublicKey:
    """Parse an X25519 public key from PEM or raw 32-byte base64."""
    text = str(raw_key or "").strip()
    if "BEGIN PUBLIC KEY" in text:
        try:
            loaded = serialization.load_pem_public_key(text.encode("utf-8"))
        except ValueError as exc:
            raise ClusterCryptoError(f"Invalid X25519 PEM public key: {exc}") from None
        if not isinstance(loaded, x25519.X25519PublicKey):
            raise ClusterCryptoError("Provided PEM public key is not an X25519 key.")
        return loaded
    raw = _b64_decode_strict_key(text, 32)
    try:
        return x25519.X25519PublicKey.from_public_bytes(raw)
    except ValueError as exc:
        raise ClusterCryptoError(f"Invalid X25519 public key bytes: {exc}") from None


def normalize_ed25519_public_key_b64(raw_key: str) -> str:
    """Validate and canonicalize an Ed25519 public key to standard base64 raw 32 bytes."""
    pub = load_ed25519_public_key(raw_key)
    return base64.b64encode(pub.public_bytes_raw()).decode("ascii")


def normalize_x25519_public_key_b64(raw_key: str) -> str:
    """Validate and canonicalize an X25519 public key to standard base64 raw 32 bytes."""
    pub = load_x25519_public_key(raw_key)
    return base64.b64encode(pub.public_bytes_raw()).decode("ascii")


def _load_configured_signing_key(configured: str) -> ed25519.Ed25519PrivateKey:
    if "BEGIN PRIVATE KEY" in configured:
        try:
            loaded = serialization.load_pem_private_key(configured.encode("utf-8"), password=None)
        except ValueError as exc:
            raise ClusterCryptoError(f"Invalid PDLC_CLUSTER_SIGNING_PRIVATE_KEY_B64 PEM: {exc}") from None
        if not isinstance(loaded, ed25519.Ed25519PrivateKey):
            raise ClusterCryptoError("PDLC_CLUSTER_SIGNING_PRIVATE_KEY_B64 must be an Ed25519 private key.")
        return loaded
    raw = _b64_decode_strict_key(configured, 32)
    return ed25519.Ed25519PrivateKey.from_private_bytes(raw)


def _resolve_local_dev_ikm() -> bytes:
    global _EPHEMERAL_DEV_KEY_BYTES
    cred_key = str(getattr(config, "CREDENTIAL_ENCRYPTION_KEY", "") or "").strip()
    if cred_key:
        return cred_key.encode("utf-8")
    try:
        from core.credentials.encryption import get_encryption_service

        svc_key = getattr(get_encryption_service(), "key", None)
        if isinstance(svc_key, bytes) and svc_key:
            return svc_key
        if isinstance(svc_key, str) and svc_key.strip():
            return svc_key.strip().encode("utf-8")
    except Exception:  # noqa: BLE001 — non-SaaS fallback when credential store is unavailable
        pass
    if _EPHEMERAL_DEV_KEY_BYTES is None:
        _EPHEMERAL_DEV_KEY_BYTES = secrets.token_bytes(32)
    return _EPHEMERAL_DEV_KEY_BYTES


def resolve_control_plane_signing_key() -> Tuple[ed25519.Ed25519PrivateKey, str]:
    """Return ``(ed25519_private_key, control_plane_kid)``. Fails closed in SaaS if unset."""
    configured = str(getattr(config, "PDLC_CLUSTER_SIGNING_PRIVATE_KEY_B64", "") or "").strip()
    if configured:
        priv = _load_configured_signing_key(configured)
    else:
        from core import editions

        if not editions.current().generates_first_run_credential_key:
            raise ClusterCryptoError(
                "PDLC_CLUSTER_SIGNING_PRIVATE_KEY_B64 must be configured in SaaS and enterprise editions."
            )
        ikm = _resolve_local_dev_ikm()
        derived_seed = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=_LOCAL_DERIVE_CONTEXT).derive(ikm)
        priv = ed25519.Ed25519PrivateKey.from_private_bytes(derived_seed)
    pub_raw = priv.public_key().public_bytes_raw()
    return priv, f"cp-{hashlib.sha256(pub_raw).hexdigest()[:12]}"


def control_plane_public_key_and_kid() -> Tuple[str, str]:
    """Return ``(public_key_ed25519_b64, control_plane_kid)`` for control-plane envelope verification."""
    priv, cp_kid = resolve_control_plane_signing_key()
    return base64.b64encode(priv.public_key().public_bytes_raw()).decode("ascii"), cp_kid


def control_plane_public_key_b64() -> str:
    """Return base64-encoded raw 32-byte Ed25519 public key for control-plane job verification."""
    pub_b64, _ = control_plane_public_key_and_kid()
    return pub_b64


def canonical_pop_message(method: str, path: str, timestamp_str: str, raw_body: bytes) -> bytes:
    """Build the canonical Proof-of-Possession signing payload."""
    body_sha = sha256_hex(raw_body)
    return f"{method.upper()}\n{path}\n{timestamp_str.strip()}\n{body_sha}".encode("utf-8")


def verify_agent_pop_signature(
    public_key_str: str,
    *,
    method: str,
    path: str,
    timestamp_header: Optional[str],
    raw_body: bytes,
    signature_header: Optional[str],
    now: Optional[datetime] = None,
    skew_seconds: int = DEFAULT_POP_SKEW_SECONDS,
) -> bool:
    """Verify an agent's Ed25519 PoP request signature and ``±60s`` timestamp freshness."""
    if not timestamp_header or not signature_header or not public_key_str:
        return False
    try:
        ts_val = float(str(timestamp_header).strip())
    except ValueError:
        return False
    if not math.isfinite(ts_val):
        return False
    now_ts = (now or datetime.now(timezone.utc)).timestamp()
    if abs(now_ts - ts_val) > skew_seconds:
        return False
    sig_text = str(signature_header).strip()
    if sig_text.lower().startswith("ed25519:"):
        sig_text = sig_text.split(":", 1)[1].strip()
    try:
        pub = load_ed25519_public_key(public_key_str)
        sig_bytes = _b64_decode_strict_key(sig_text, 64)
        pub.verify(sig_bytes, canonical_pop_message(method, path, str(timestamp_header), raw_body))
    except (ClusterCryptoError, InvalidSignature):
        return False
    return True


def _canonical_json_bytes(data: Mapping[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sign_job_envelope(
    *,
    job_id: UUID | str,
    job_type: str,
    target_namespace: str,
    kid: str,
    payload: Mapping[str, Any],
    ttl_seconds: Optional[int] = None,
    now: Optional[datetime] = None,
) -> Tuple[Dict[str, Any], str, datetime]:
    """Sign a short-lived (``<= 300s``) cluster job envelope with unique 32-byte nonce."""
    configured_ttl = int(getattr(config, "PDLC_CLUSTER_JOB_TTL_SECONDS", MAX_JOB_TTL_SECONDS) or MAX_JOB_TTL_SECONDS)
    requested_ttl = configured_ttl if ttl_seconds is None else int(ttl_seconds)
    effective_ttl = max(30, min(MAX_JOB_TTL_SECONDS, requested_ttl))
    issued_dt = now or datetime.now(timezone.utc)
    expires_dt = issued_dt + timedelta(seconds=effective_ttl)
    nonce = secrets.token_hex(32)
    body: Dict[str, Any] = {
        "schema_version": ENVELOPE_SCHEMA_VERSION,
        "job_id": str(job_id),
        "job_type": str(job_type),
        "target_namespace": str(target_namespace),
        "kid": str(kid),
        "nonce": nonce,
        "issued_at": issued_dt.isoformat(),
        "expires_at": expires_dt.isoformat(),
        "payload": dict(payload),
    }
    canonical = _canonical_json_bytes(body)
    priv, cp_kid = resolve_control_plane_signing_key()
    sig_b64 = base64.b64encode(priv.sign(canonical)).decode("ascii")
    envelope: Dict[str, Any] = {
        **body,
        "signature_alg": "ed25519",
        "control_plane_kid": cp_kid,
        "signature": sig_b64,
        "digest": sha256_hex(canonical),
    }
    return envelope, nonce, expires_dt


def verify_job_envelope_signature(envelope: Mapping[str, Any], public_key_b64: Optional[str] = None) -> bool:
    """Verify the Ed25519 signature over a signed cluster job envelope."""
    sig_b64 = str(envelope.get("signature") or "").strip()
    if not sig_b64:
        return False
    body_keys = ("schema_version", "job_id", "job_type", "target_namespace", "kid", "nonce", "issued_at", "expires_at", "payload")
    body = {k: envelope.get(k) for k in body_keys}
    try:
        pub = load_ed25519_public_key(public_key_b64 or control_plane_public_key_b64())
        sig_bytes = _b64_decode_strict_key(sig_b64, 64)
        pub.verify(sig_bytes, _canonical_json_bytes(body))
    except (ClusterCryptoError, InvalidSignature):
        return False
    return True


def seal_secret_for_agent(
    agent_x25519_public_key: str,
    secret_data: Mapping[str, str],
    *,
    kid: str,
    aad_context: str = "",
) -> Dict[str, Any]:
    """Encrypt ``secret_data`` directly to an agent's active X25519 public key using ECDH+HKDF+AES-256-GCM."""
    if not isinstance(secret_data, Mapping) or not secret_data:
        raise ClusterCryptoError("secret_data must be a non-empty key/value mapping.")
    peer_pub = load_x25519_public_key(agent_x25519_public_key)
    eph_priv = x25519.X25519PrivateKey.generate()
    shared = eph_priv.exchange(peer_pub)
    salt = secrets.token_bytes(16)
    iv = secrets.token_bytes(12)
    info = f"automatos-cluster-secret-v1:{kid}".encode("utf-8")
    aes_key = HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=info).derive(shared)
    aad = f"{kid}:{aad_context}".encode("utf-8")
    plaintext = _canonical_json_bytes({str(k): str(v) for k, v in secret_data.items()})
    ciphertext = AESGCM(aes_key).encrypt(iv, plaintext, aad)
    return {
        "alg": SEALED_SECRET_ALG,
        "kid": str(kid),
        "ephemeral_public_key": base64.b64encode(eph_priv.public_key().public_bytes_raw()).decode("ascii"),
        "salt": base64.b64encode(salt).decode("ascii"),
        "iv": base64.b64encode(iv).decode("ascii"),
        "aad": aad.decode("utf-8"),
        "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
    }


def open_sealed_secret(agent_x25519_private_key: x25519.X25519PrivateKey, sealed: Mapping[str, Any]) -> Dict[str, str]:
    """Decrypt a sealed secret box using the agent's X25519 private key (verification helper)."""
    kid = str(sealed.get("kid") or "")
    eph_pub = load_x25519_public_key(str(sealed.get("ephemeral_public_key") or ""))
    salt = _b64_decode_flexible(str(sealed.get("salt") or ""))
    iv = _b64_decode_flexible(str(sealed.get("iv") or ""))
    ct = _b64_decode_flexible(str(sealed.get("ciphertext") or ""))
    aad = str(sealed.get("aad") or "").encode("utf-8")
    shared = agent_x25519_private_key.exchange(eph_pub)
    aes_key = HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=f"automatos-cluster-secret-v1:{kid}".encode("utf-8")).derive(shared)
    try:
        raw = AESGCM(aes_key).decrypt(iv, ct, aad)
    except InvalidTag as exc:
        raise ClusterCryptoError(f"Failed to authenticate sealed secret ciphertext: {exc}") from None
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ClusterCryptoError("Decrypted secret payload must be a JSON object.")
    return {str(k): str(v) for k, v in parsed.items()}


def purged_envelope_stub(job: Any) -> Dict[str, Any]:
    """Replace ``signed_envelope`` ciphertext with a non-sensitive audit stub on completion/expiry."""
    env = getattr(job, "signed_envelope", None)
    digest = ""
    if isinstance(env, Mapping):
        digest = str(env.get("digest") or "").strip()
    if not digest:
        digest = sha256_hex(str(getattr(job, "nonce", "") or getattr(job, "id", "")))
    return {
        "purged": True,
        "job_type": str(getattr(job, "job_type", "")),
        "kid": str(getattr(job, "key_id", "")),
        "digest": digest,
    }
