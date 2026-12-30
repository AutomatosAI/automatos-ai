"""Cryptographic primitives for the Automatos Cluster Agent.

Aligned byte-for-byte with Control Plane ``cluster_job_signer.py``:
- Ed25519 PoP request signing over ``METHOD\\nPATH\\nTIMESTAMP\\nSHA256(BODY)``.
- ``kid`` / ``control_plane_kid``-aware signed job envelope verification over the
  exact 9 canonical body fields with TTL enforcement.
- Re-exports ``X25519`` + HKDF-SHA256 + AES-256-GCM sealed-box helpers & zeroing.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)

from agent.sealed_box import (
    SEALED_SECRET_ALG,
    decode_b64,
    load_x25519_public_key as _load_x25519_public_key,
    seal_secret_box,
    unseal_secret_box_raw,
    zero_bytearray,
)

ENVELOPE_SCHEMA_VERSION = "cluster_job_envelope@1"
DEFAULT_MAX_ENVELOPE_TTL_SECONDS = 300
MAX_CLOCK_SKEW_SECONDS = 60

ENVELOPE_BODY_KEYS = (
    "schema_version",
    "job_id",
    "job_type",
    "target_namespace",
    "kid",
    "nonce",
    "issued_at",
    "expires_at",
    "payload",
)
REQUIRED_ENVELOPE_FIELDS = ENVELOPE_BODY_KEYS + ("signature",)


class CryptoError(ValueError):
    """Base error for Cluster Agent cryptographic failures."""


class EnvelopeVerificationError(CryptoError):
    """Raised when a signed job envelope fails structural or signature checks."""


class UnknownKeyIdError(EnvelopeVerificationError):
    """Raised when an envelope or sealed box references an unknown kid."""


class ExpiredEnvelopeError(EnvelopeVerificationError):
    """Raised when a job envelope is expired or exceeds max allowed TTL."""


@dataclass(frozen=True)
class AgentKeyBundle:
    """In-cluster Ed25519 signing and X25519 secret-decryption keypairs."""

    ed25519_private: Ed25519PrivateKey
    x25519_private: X25519PrivateKey
    key_id: Optional[str] = None

    def ed25519_public_b64(self) -> str:
        raw = self.ed25519_private.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return base64.b64encode(raw).decode("ascii")

    def x25519_public_b64(self) -> str:
        raw = self.x25519_private.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return base64.b64encode(raw).decode("ascii")

    def ed25519_private_b64(self) -> str:
        raw = self.ed25519_private.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )
        return base64.b64encode(raw).decode("ascii")

    def x25519_private_b64(self) -> str:
        raw = self.x25519_private.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )
        return base64.b64encode(raw).decode("ascii")

    def ed25519_public_pem(self) -> str:
        pem = self.ed25519_private.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        return pem.decode("ascii")

    @classmethod
    def from_private_b64(
        cls,
        ed25519_priv_b64: str,
        x25519_priv_b64: str,
        *,
        key_id: Optional[str] = None,
    ) -> AgentKeyBundle:
        """Restore a key bundle from raw 32-byte base64 private keys."""
        ed_priv = Ed25519PrivateKey.from_private_bytes(decode_b64(ed25519_priv_b64))
        x_priv = X25519PrivateKey.from_private_bytes(decode_b64(x25519_priv_b64))
        return cls(ed25519_private=ed_priv, x25519_private=x_priv, key_id=key_id)


def generate_key_bundle(key_id: Optional[str] = None) -> AgentKeyBundle:
    """Generate a fresh Ed25519 + X25519 keypair bundle."""
    return AgentKeyBundle(
        ed25519_private=Ed25519PrivateKey.generate(),
        x25519_private=X25519PrivateKey.generate(),
        key_id=key_id,
    )


def sha256_hex(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def load_ed25519_public_key(encoded: str | Ed25519PublicKey) -> Ed25519PublicKey:
    """Load an Ed25519 public key from PEM or base64 raw 32-byte encoding."""
    if isinstance(encoded, Ed25519PublicKey):
        return encoded
    text = encoded.strip()
    if text.startswith("-----BEGIN"):
        loaded = serialization.load_pem_public_key(text.encode("ascii"))
        if not isinstance(loaded, Ed25519PublicKey):
            raise CryptoError("PEM key is not an Ed25519 public key")
        return loaded
    return Ed25519PublicKey.from_public_bytes(decode_b64(text))


def load_x25519_public_key(encoded: str | X25519PublicKey) -> X25519PublicKey:
    """Load an X25519 public key from PEM or base64 raw 32-byte encoding."""
    return _load_x25519_public_key(encoded, CryptoError)


def derive_control_plane_kid(public_key: str | Ed25519PublicKey) -> str:
    """Derive control-plane kid ``cp-<sha256(pub_raw)[:12]>`` matching Control Plane."""
    pub = load_ed25519_public_key(public_key)
    raw = pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return f"cp-{hashlib.sha256(raw).hexdigest()[:12]}"


def build_pop_signing_input(method: str, path: str, timestamp: int, body: bytes) -> bytes:
    """Build canonical Ed25519 PoP message bytes per PRD-326 §4.5."""
    return f"{method.upper()}\n{path}\n{timestamp}\n{sha256_hex(body)}".encode("utf-8")


def sign_pop_request(
    private_key: Ed25519PrivateKey,
    method: str,
    path: str,
    body: bytes,
    *,
    timestamp: Optional[int] = None,
) -> dict[str, str]:
    """Sign an outbound HTTP request with Ed25519 Proof-of-Possession headers."""
    ts = int(time.time()) if timestamp is None else int(timestamp)
    signature = private_key.sign(build_pop_signing_input(method, path, ts, body))
    return {
        "X-Automatos-Timestamp": str(ts),
        "X-Automatos-Pop-Signature": base64.b64encode(signature).decode("ascii"),
    }


def verify_pop_signature(
    public_key: str | Ed25519PublicKey,
    method: str,
    path: str,
    body: bytes,
    *,
    timestamp: int,
    signature_b64: str,
) -> bool:
    """Verify an Ed25519 PoP signature against canonical request inputs."""
    try:
        pub = load_ed25519_public_key(public_key)
        pub.verify(decode_b64(signature_b64), build_pop_signing_input(method, path, timestamp, body))
        return True
    except (InvalidSignature, ValueError, CryptoError):
        return False


def parse_envelope_timestamp(value: Any, field_name: str) -> float:
    """Parse an ISO-8601 string or numeric Unix timestamp from an envelope field."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str) and value.strip():
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise EnvelopeVerificationError(f"Invalid timestamp in {field_name}") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    raise EnvelopeVerificationError(f"Missing or invalid timestamp in {field_name}")


def canonical_envelope_bytes(envelope: Mapping[str, Any]) -> bytes:
    """Serialize the exact 9 signed envelope body fields (matching Control Plane)."""
    body = {key: envelope.get(key) for key in ENVELOPE_BODY_KEYS}
    rendered = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return rendered.encode("utf-8")


def sign_envelope_ed25519(
    envelope: Mapping[str, Any],
    private_key: Ed25519PrivateKey,
    *,
    control_plane_kid: Optional[str] = None,
) -> dict[str, Any]:
    """Return a copy of envelope signed with an Ed25519 control-plane key."""
    body = {key: envelope.get(key) for key in ENVELOPE_BODY_KEYS}
    if not body.get("schema_version"):
        body["schema_version"] = ENVELOPE_SCHEMA_VERSION
    canonical = canonical_envelope_bytes(body)
    cp_kid = control_plane_kid or derive_control_plane_kid(private_key.public_key())
    return {
        **body,
        "signature_alg": "ed25519",
        "control_plane_kid": cp_kid,
        "signature": base64.b64encode(private_key.sign(canonical)).decode("ascii"),
        "digest": sha256_hex(canonical),
    }


def sign_envelope_hmac(
    envelope: Mapping[str, Any],
    secret_key: bytes | str,
) -> dict[str, Any]:
    """Return a copy of envelope signed with HMAC-SHA256."""
    key_bytes = secret_key.encode("utf-8") if isinstance(secret_key, str) else secret_key
    body = {key: envelope.get(key) for key in ENVELOPE_BODY_KEYS}
    if not body.get("schema_version"):
        body["schema_version"] = ENVELOPE_SCHEMA_VERSION
    digest = hmac.new(key_bytes, canonical_envelope_bytes(body), hashlib.sha256).hexdigest()
    return {**body, "signature": digest}


def _verify_envelope_timing(
    envelope: Mapping[str, Any],
    now: float,
    max_ttl_seconds: int,
) -> None:
    issued_at = parse_envelope_timestamp(envelope["issued_at"], "issued_at")
    expires_at = parse_envelope_timestamp(envelope["expires_at"], "expires_at")
    if expires_at <= now:
        raise ExpiredEnvelopeError("Job envelope has expired")
    if issued_at > now + MAX_CLOCK_SKEW_SECONDS:
        raise ExpiredEnvelopeError("Job envelope issued_at is too far in the future")
    if expires_at <= issued_at:
        raise ExpiredEnvelopeError("Job envelope expires_at must be after issued_at")
    if (expires_at - issued_at) > max_ttl_seconds:
        raise ExpiredEnvelopeError(
            f"Job envelope TTL exceeds maximum allowed {max_ttl_seconds}s"
        )


def _verify_hmac_signature(message: bytes, signature: str, secret_key: bytes | str) -> bool:
    key_bytes = secret_key.encode("utf-8") if isinstance(secret_key, str) else secret_key
    expected_bytes = hmac.new(key_bytes, message, hashlib.sha256).digest()
    cleaned = signature.strip()
    if cleaned.startswith("sha256="):
        cleaned = cleaned[7:]
    return hmac.compare_digest(cleaned, expected_bytes.hex()) or hmac.compare_digest(
        cleaned, base64.b64encode(expected_bytes).decode("ascii")
    )


def verify_signed_envelope(
    envelope: Mapping[str, Any],
    *,
    trusted_ed25519_keys: Optional[Mapping[str, str | Ed25519PublicKey]] = None,
    trusted_hmac_keys: Optional[Mapping[str, bytes | str]] = None,
    now: Optional[float] = None,
    max_ttl_seconds: int = DEFAULT_MAX_ENVELOPE_TTL_SECONDS,
) -> dict[str, Any]:
    """Verify envelope fields, TTL, control_plane_kid/kid, and Ed25519/HMAC signature."""
    missing = [field for field in REQUIRED_ENVELOPE_FIELDS if field not in envelope]
    if missing:
        raise EnvelopeVerificationError(f"Envelope missing required fields: {missing}")
    signing_kid = str(envelope.get("control_plane_kid") or envelope["kid"]).strip()
    signature = str(envelope["signature"]).strip()
    if not signing_kid or not signature:
        raise EnvelopeVerificationError("Envelope kid and signature must be non-empty")
    _verify_envelope_timing(envelope, time.time() if now is None else float(now), max_ttl_seconds)

    message = canonical_envelope_bytes(envelope)
    ed_keys = trusted_ed25519_keys or {}
    hm_keys = trusted_hmac_keys or {}
    if signing_kid in ed_keys:
        try:
            pub = load_ed25519_public_key(ed_keys[signing_kid])
            pub.verify(decode_b64(signature), message)
        except (InvalidSignature, ValueError, CryptoError) as exc:
            raise EnvelopeVerificationError("Invalid Ed25519 envelope signature") from exc
        return dict(envelope)
    if signing_kid in hm_keys:
        if not _verify_hmac_signature(message, signature, hm_keys[signing_kid]):
            raise EnvelopeVerificationError("Invalid HMAC-SHA256 envelope signature")
        return dict(envelope)
    raise UnknownKeyIdError(f"Unknown signing key id: {signing_kid!r}")


def unseal_secret_box(
    private_keys_by_kid: Mapping[str, X25519PrivateKey],
    sealed_box: Mapping[str, Any],
    *,
    expected_namespace: Optional[str] = None,
    expected_secret_name: Optional[str] = None,
) -> bytearray:
    """Decrypt a Control Plane sealed secret box into a mutable bytearray for zeroing."""
    return unseal_secret_box_raw(
        private_keys_by_kid,
        sealed_box,
        expected_namespace=expected_namespace,
        expected_secret_name=expected_secret_name,
        crypto_error_cls=CryptoError,
        unknown_kid_cls=UnknownKeyIdError,
    )


__all__ = [
    "AgentKeyBundle",
    "CryptoError",
    "DEFAULT_MAX_ENVELOPE_TTL_SECONDS",
    "ENVELOPE_BODY_KEYS",
    "ENVELOPE_SCHEMA_VERSION",
    "EnvelopeVerificationError",
    "ExpiredEnvelopeError",
    "MAX_CLOCK_SKEW_SECONDS",
    "SEALED_SECRET_ALG",
    "UnknownKeyIdError",
    "build_pop_signing_input",
    "canonical_envelope_bytes",
    "derive_control_plane_kid",
    "generate_key_bundle",
    "load_ed25519_public_key",
    "load_x25519_public_key",
    "parse_envelope_timestamp",
    "seal_secret_box",
    "sha256_hex",
    "sign_envelope_ed25519",
    "sign_envelope_hmac",
    "sign_pop_request",
    "unseal_secret_box",
    "verify_pop_signature",
    "verify_signed_envelope",
    "zero_bytearray",
]
