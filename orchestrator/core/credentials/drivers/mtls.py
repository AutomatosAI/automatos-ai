"""Plane 1 mTLS client-certificate authentication driver (PRD-296 Wave 3 · S3.1).

Validates PEM client certificates, private keys, and optional CA bundles stored in
``CredentialStore``, verifies key-to-certificate correspondence and validity window,
enforces mandatory target-host matching when ``allowed_host`` is pinned, writes only
ephemerally encrypted private keys to temp files, pins trust exclusively to custom CA
bundles when provided, and audits both successes and refusals fail-closed.
"""

from __future__ import annotations

import os
import secrets
import ssl
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from cryptography import x509
from cryptography.hazmat.primitives import serialization

from core.credentials.drivers.audit import (
    DriverAuditError,
    mark_credential_expired,
    record_driver_audit,
)

MTLS_REDACTED_FIELDS = frozenset({"client_key_pem"})


class MtlsDriverError(ValueError):
    """Raised when mTLS PEM material is invalid, mismatched, expired, or disallowed."""


class MtlsAuditError(DriverAuditError):
    """Raised when fail-closed audit logging fails while building an mTLS context."""


@dataclass(frozen=True)
class ValidatedMtlsMaterial:
    client_cert_pem: str
    client_key_pem: str
    ca_bundle_pem: Optional[str]
    subject: str
    not_valid_before: datetime
    not_valid_after: datetime
    allowed_host: Optional[str]


def _extract_pem_str(fields: Mapping[str, Any], key: str, *, required: bool) -> Optional[str]:
    raw = str(fields.get(key) or "").strip()
    if not raw:
        if required:
            raise MtlsDriverError(f"Missing required mTLS field '{key}'.")
        return None
    if "-----BEGIN " not in raw or "-----END " not in raw:
        raise MtlsDriverError(f"Field '{key}' must be valid PEM-encoded material.")
    return raw


def _public_key_bytes(pub: Any) -> bytes:
    return pub.public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )


def _validate_ca_bundle(ca_pem: str) -> None:
    try:
        certs = x509.load_pem_x509_certificates(ca_pem.encode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise MtlsDriverError("Invalid ca_bundle_pem certificate bundle.") from exc
    if not certs:
        raise MtlsDriverError("ca_bundle_pem must contain at least one X.509 certificate.")


def validate_mtls_fields(
    fields: Mapping[str, Any],
    *,
    now: Optional[datetime] = None,
) -> ValidatedMtlsMaterial:
    """Parse and validate PEM client cert, private key, key match, validity window, and CA."""
    cert_pem = _extract_pem_str(fields, "client_cert_pem", required=True)
    key_pem = _extract_pem_str(fields, "client_key_pem", required=True)
    ca_pem = _extract_pem_str(fields, "ca_bundle_pem", required=False)
    if cert_pem is None or key_pem is None:
        raise MtlsDriverError("Both client_cert_pem and client_key_pem are required.")
    try:
        cert = x509.load_pem_x509_certificate(cert_pem.encode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise MtlsDriverError("Invalid client_cert_pem X.509 certificate.") from exc
    try:
        priv = serialization.load_pem_private_key(key_pem.encode("utf-8"), password=None)
    except Exception as exc:  # noqa: BLE001
        raise MtlsDriverError("Invalid or encrypted client_key_pem private key.") from exc
    if _public_key_bytes(cert.public_key()) != _public_key_bytes(priv.public_key()):
        raise MtlsDriverError("client_key_pem does not match client_cert_pem public key.")
    if ca_pem is not None:
        _validate_ca_bundle(ca_pem)

    check_now = now or datetime.now(timezone.utc)
    not_before = getattr(cert, "not_valid_before_utc", None) or cert.not_valid_before.replace(tzinfo=timezone.utc)
    not_after = getattr(cert, "not_valid_after_utc", None) or cert.not_valid_after.replace(tzinfo=timezone.utc)
    if not_before > check_now:
        raise MtlsDriverError("mTLS client certificate is not yet valid.")
    if not_after <= check_now:
        raise MtlsDriverError("mTLS client certificate has expired.")

    allowed_host = str(fields.get("allowed_host") or "").strip().lower() or None
    return ValidatedMtlsMaterial(
        client_cert_pem=cert_pem, client_key_pem=key_pem, ca_bundle_pem=ca_pem,
        subject=cert.subject.rfc4514_string(), not_valid_before=not_before,
        not_valid_after=not_after, allowed_host=allowed_host,
    )


def _load_cert_chain_encrypted_ephemeral(ctx: ssl.SSLContext, cert_pem: str, key_pem: str) -> None:
    """Encrypt private key with a random one-time passphrase before touching temp storage."""
    priv = serialization.load_pem_private_key(key_pem.encode("utf-8"), password=None)
    passphrase = secrets.token_bytes(32)
    encrypted_key = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.BestAvailableEncryption(passphrase),
    ).decode("utf-8")
    fd, tmp_path = tempfile.mkstemp(prefix="automatos-mtls-", suffix=".pem")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(cert_pem)
            fh.write("\n")
            fh.write(encrypted_key)
            fh.write("\n")
        try:
            ctx.load_cert_chain(certfile=tmp_path, password=passphrase)
        except ssl.SSLError as exc:
            raise MtlsDriverError(f"Failed loading mTLS certificate chain: {exc}") from exc
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _audit_mtls(
    db: Any, credential_id: Optional[int], *, action: str, success: bool,
    user_id: Optional[str], error_message: Optional[str] = None, metadata: Optional[dict[str, Any]] = None,
) -> None:
    if db is None or credential_id is None:
        return
    try:
        record_driver_audit(
            db, credential_id=credential_id, action=action, success=success,
            user_id=user_id, error_message=error_message, metadata=metadata,
        )
    except DriverAuditError as exc:
        raise MtlsAuditError(str(exc)) from exc


def build_mtls_ssl_context(
    fields: Mapping[str, Any],
    *,
    target_host: Optional[str] = None,
    db: Any = None,
    credential: Any = None,
    credential_id: Optional[int] = None,
    workspace_id: Any = None,
    user_id: Optional[str] = None,
    now: Optional[datetime] = None,
) -> ssl.SSLContext:
    """Construct a verified TLS 1.2+ mTLS ``ssl.SSLContext`` with fail-closed auditing."""
    eff_cred_id = credential_id if credential_id is not None else getattr(credential, "id", None)
    try:
        material = validate_mtls_fields(fields, now=now)
    except MtlsDriverError as exc:
        if "expired" in str(exc).lower() and db is not None and credential is not None:
            mark_credential_expired(db, credential=credential, workspace_id=workspace_id, app_name="mtls", reason=str(exc))
        _audit_mtls(db, eff_cred_id, action="mtls_context_refused", success=False, user_id=user_id, error_message=str(exc))
        raise

    if material.allowed_host:
        clean_target = (target_host or "").strip().lower()
        if not clean_target or clean_target != material.allowed_host:
            msg = f"Target host '{target_host}' does not match pinned mTLS allowed_host '{material.allowed_host}'."
            _audit_mtls(db, eff_cred_id, action="mtls_context_refused", success=False, user_id=user_id, error_message=msg)
            raise MtlsDriverError(msg)

    if material.ca_bundle_pem:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        try:
            ctx.load_verify_locations(cadata=material.ca_bundle_pem)
        except ssl.SSLError as exc:
            raise MtlsDriverError(f"Failed loading ca_bundle_pem: {exc}") from exc
    else:
        ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    _load_cert_chain_encrypted_ephemeral(ctx, material.client_cert_pem, material.client_key_pem)

    _audit_mtls(
        db, eff_cred_id, action="mtls_context_built", success=True, user_id=user_id,
        metadata={"subject": material.subject, "target_host": target_host or material.allowed_host or ""},
    )
    return ctx
