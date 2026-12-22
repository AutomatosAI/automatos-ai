"""Short-lived HMAC tokens for Cloud item disclosure reviews (#1657).

``GET /api/marketplace/cloud-sync/items/{kind}/{key}/disclosure`` attaches ``review_token`` signed
over caller, workspace, item identity, and canonical disclosure digest. All four HTTP install routes
verify the token in ``local`` and ``enterprise`` editions before mutating state and record an
``audit_logs`` row (never storing the token itself).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Union
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy.orm import Session

from core.auth.principal import resolve_user_pk
from core.auth.session_audit import ACTOR_PERSON, ACTOR_SYSTEM, browser_fields
from core.security.client_ip import client_ip
from core.workspaces.audit import AuditService
from services.marketplace_bundles.disclosure import NotACloudItem, disclosure, int_key, slug_key, uuid_key
from services.marketplace_bundles.updates import cloud_items_held

logger = logging.getLogger(__name__)

REVIEW_TOKEN_HEADER = "X-Automatos-Cloud-Review-Token"
REVIEW_TOKEN_TTL_SECONDS = 900
CLOCK_SKEW_SECONDS = 60
CLOUD_ITEM_INSTALL_ACTION = "marketplace:cloud_item_install"
CLOUD_ITEM_INSTALL_RESOURCE = "marketplace_cloud_item"
CLOUD_DISCLOSURE_REQUIRED_CODE = "cloud_disclosure_required"
REVIEW_UNAVAILABLE_DETAIL = "Cloud disclosure review is unavailable: server signing key is not configured."

_KEY_DOMAIN = b"automatos:cloud-disclosure-review:v1"
_SECRET_ATTRS = ("CREDENTIAL_ENCRYPTION_KEY", "ORCHESTRATOR_API_KEY", "OIDC_CLIENT_SECRET", "CLERK_SECRET_KEY")
_MIN_SECRET_LENGTH = 16
_WEAK_EXACT = frozenset({
    "change_me", "changeme", "change-me", "replace_me", "secret", "password", "example",
    "placeholder", "dev", "test", "default",
})
_WEAK_SUBSTRINGS = ("change_me", "changeme", "change-me", "replace_me", "placeholder")
_B64URL = re.compile(r"^[A-Za-z0-9_-]+$")
_REVIEW_AGAIN = "Review this Automatos Cloud item before adding it."
_REVIEW_STALE = "This Automatos Cloud item changed since you reviewed it. Review it again before adding it."


class CloudReviewRequired(ValueError):
    """The presented review token is missing, malformed, expired, mismatched, or stale."""


class ReviewSigningKeyUnavailable(RuntimeError):
    """No valid server secret is configured to sign Cloud disclosure review tokens."""


def _is_weak_secret(secret: str) -> bool:
    folded = secret.strip().lower()
    if len(secret) < _MIN_SECRET_LENGTH or len(set(secret)) < 4:
        return True
    return folded in _WEAK_EXACT or any(marker in folded for marker in _WEAK_SUBSTRINGS)


def _key_file_path() -> Path:
    from core.credentials.encryption import configured_key_file

    return configured_key_file()


def _configured_secret() -> bytes:
    """Return strong server secret material from ``config`` or persisted key file; fail closed."""
    from config import config

    for attr in _SECRET_ATTRS:
        raw = getattr(config, attr, None)
        if isinstance(raw, str) and (cleaned := raw.strip()) and not _is_weak_secret(cleaned):
            return cleaned.encode("utf-8")
    try:
        key_file = _key_file_path()
    except ImportError:
        key_file = None
    if key_file is not None and key_file.is_file():
        data = key_file.read_bytes().strip()
        if data and not _is_weak_secret(data.decode("utf-8", errors="replace")):
            return data
    raise ReviewSigningKeyUnavailable("Server signing secret is not configured for Cloud disclosure review tokens.")


def _signing_key() -> bytes:
    return hmac.new(_configured_secret(), _KEY_DOMAIN, hashlib.sha256).digest()


def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64decode(text: str) -> bytes:
    if not text or _B64URL.fullmatch(text) is None:
        raise ValueError("non-canonical base64url")
    padded = (text + "=" * (-len(text) % 4)).encode("ascii")
    raw = base64.b64decode(padded, altchars=b"-_", validate=True)
    if not hmac.compare_digest(_b64encode(raw), text):
        raise ValueError("non-canonical base64url")
    return raw


def _workspace_uuid(workspace_id: Any) -> Optional[UUID]:
    if isinstance(workspace_id, UUID):
        return workspace_id
    if isinstance(workspace_id, str) and workspace_id.strip():
        try:
            return UUID(workspace_id.strip())
        except ValueError:
            return None
    return None


def normalize_key(kind: str, key: Any) -> Union[int, str]:
    """Normalize key: int for agent/playbook, canonical lower UUID str for plugin, exact str for package."""
    if isinstance(key, bool):
        raise CloudReviewRequired(_REVIEW_AGAIN)
    try:
        if kind in ("agent", "playbook"):
            return int_key(str(key))
        if kind == "plugin":
            return str(uuid_key(str(key)))
        if kind == "package":
            return slug_key(str(key))
    except NotACloudItem:
        raise CloudReviewRequired(_REVIEW_AGAIN) from None
    raise CloudReviewRequired(_REVIEW_AGAIN)


def actor_id_of(db: Session, ctx: Any) -> str:
    """Stable principal identifier shared between ``GET /disclosure`` and HTTP install routes."""
    if (pk := resolve_user_pk(db, ctx)) is not None:
        return f"user:{pk}"
    auth_type = getattr(ctx, "auth_type", None) or "unknown"
    raw_id = getattr(getattr(ctx, "user", None), "id", None)
    label = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else "anonymous"
    return f"{auth_type}:{label}"


def disclosure_digest(payload: Mapping[str, Any]) -> str:
    """SHA-256 hex digest of canonical disclosure JSON, excluding ``review_token``."""
    cleaned = {k: v for k, v in payload.items() if k != "review_token"}
    return hashlib.sha256(json.dumps(cleaned, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def issue_review_token(
    *, workspace_id: Any, actor_id: str, kind: str, key: Any,
    disclosure_payload: Mapping[str, Any], now: Optional[float] = None,
) -> str:
    """Sign a compact HMAC-SHA256 review token ``<payload_b64>.<sig_b64>``."""
    issued = int(time.time() if now is None else now)
    body = {
        "ws": str(workspace_id), "actor": str(actor_id), "kind": kind, "key": normalize_key(kind, key),
        "digest": disclosure_digest(disclosure_payload), "iat": issued, "exp": issued + REVIEW_TOKEN_TTL_SECONDS,
    }
    payload_b64 = _b64encode(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(_signing_key(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64encode(sig)}"


def _split_and_verify(token: Optional[str]) -> Mapping[str, Any]:
    if not isinstance(token, str) or token.count(".") != 1:
        raise CloudReviewRequired(_REVIEW_AGAIN)
    payload_b64, sig_b64 = token.split(".", 1)
    try:
        sig = _b64decode(sig_b64)
        expected = hmac.new(_signing_key(), payload_b64.encode("ascii"), hashlib.sha256).digest()
        if not hmac.compare_digest(sig, expected) or not hmac.compare_digest(_b64encode(expected), sig_b64):
            raise CloudReviewRequired(_REVIEW_AGAIN)
        parsed = json.loads(_b64decode(payload_b64).decode("utf-8"))
    except (ValueError, binascii.Error, UnicodeError):
        raise CloudReviewRequired(_REVIEW_AGAIN) from None
    if not isinstance(parsed, Mapping):
        raise CloudReviewRequired(_REVIEW_AGAIN)
    return parsed


def _check_times(claims: Mapping[str, Any], moment: float) -> None:
    iat, exp = claims.get("iat"), claims.get("exp")
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (iat, exp)):
        raise CloudReviewRequired(_REVIEW_AGAIN)
    if iat > moment + CLOCK_SKEW_SECONDS or exp < moment or exp < iat or exp - iat > REVIEW_TOKEN_TTL_SECONDS:
        raise CloudReviewRequired(_REVIEW_AGAIN)


def verify_review_token(
    token: Optional[str], *, workspace_id: Any, actor_id: str, kind: str, key: Any,
    disclosure_payload: Mapping[str, Any], now: Optional[float] = None,
) -> str:
    """Verify signature, lifetime, binding, and disclosure digest; return verified digest."""
    claims = _split_and_verify(token)
    _check_times(claims, time.time() if now is None else now)
    norm_key = normalize_key(kind, key)
    claimed_key = claims.get("key")
    if (
        claims.get("ws") != str(workspace_id) or claims.get("actor") != str(actor_id)
        or claims.get("kind") != kind or type(claimed_key) is not type(norm_key) or claimed_key != norm_key
    ):
        raise CloudReviewRequired(_REVIEW_AGAIN)
    expected = disclosure_digest(disclosure_payload)
    claimed = claims.get("digest")
    if not isinstance(claimed, str) or not hmac.compare_digest(claimed, expected):
        raise CloudReviewRequired(_REVIEW_STALE)
    return expected


def verify_cloud_disclosure_review(
    db: Session, *, request: Any, ctx: Any, kind: str, key: Any,
) -> Optional[str]:
    """Verify Cloud disclosure review without writing audit rows; return digest or ``None`` if exempt."""
    if not cloud_items_held():
        return None
    try:
        current = disclosure(db, kind, str(key))
    except NotACloudItem:
        return None
    if _workspace_uuid(getattr(ctx, "workspace_id", None)) is None:
        raise HTTPException(
            status_code=403, detail={"code": CLOUD_DISCLOSURE_REQUIRED_CODE, "message": _REVIEW_AGAIN},
        )
    headers = getattr(request, "headers", None)
    token = headers.get(REVIEW_TOKEN_HEADER) if headers is not None else None
    try:
        return verify_review_token(
            token, workspace_id=ctx.workspace_id, actor_id=actor_id_of(db, ctx),
            kind=kind, key=key, disclosure_payload=current,
        )
    except ReviewSigningKeyUnavailable:
        logger.error("Cloud disclosure review unavailable: signing key is missing or weak")
        raise HTTPException(status_code=503, detail=REVIEW_UNAVAILABLE_DETAIL) from None
    except CloudReviewRequired as refused:
        raise HTTPException(
            status_code=403, detail={"code": CLOUD_DISCLOSURE_REQUIRED_CODE, "message": str(refused)},
        ) from None


def record_cloud_install_audit(
    db: Session, *, request: Any, ctx: Any, kind: str, key: Any, digest: str,
) -> None:
    """Stage a ``marketplace:cloud_item_install`` audit row using the caller's validated workspace ID."""
    ws_uuid = _workspace_uuid(getattr(ctx, "workspace_id", None))
    if ws_uuid is None:
        logger.error("Cloud item install audit skipped: missing or invalid workspace_id for %s:%s", kind, key)
        return
    norm_key = normalize_key(kind, key)
    headers = getattr(request, "headers", None)
    ip_address, user_agent = browser_fields(client_ip(request), headers.get("user-agent") if headers else None)
    user_id = resolve_user_pk(db, ctx)
    AuditService(db).add(
        workspace_id=ws_uuid, user_id=user_id, action=CLOUD_ITEM_INSTALL_ACTION,
        resource_type=CLOUD_ITEM_INSTALL_RESOURCE, resource_id=f"{kind}:{norm_key}",
        details={"kind": kind, "key": str(norm_key), "disclosure_digest": digest},
        ip_address=ip_address, user_agent=user_agent,
        actor_type=ACTOR_PERSON if user_id is not None else ACTOR_SYSTEM,
    )


def require_cloud_disclosure_review(
    db: Session, *, request: Any, ctx: Any, kind: str, key: Any,
) -> Optional[str]:
    """Verify Cloud disclosure review and stage an ``audit_logs`` row in the caller's transaction."""
    digest = verify_cloud_disclosure_review(db, request=request, ctx=ctx, kind=kind, key=key)
    if digest is not None:
        record_cloud_install_audit(db, request=request, ctx=ctx, kind=kind, key=key, digest=digest)
    return digest


__all__ = [
    "CLOCK_SKEW_SECONDS", "CLOUD_DISCLOSURE_REQUIRED_CODE", "CLOUD_ITEM_INSTALL_ACTION",
    "CLOUD_ITEM_INSTALL_RESOURCE", "REVIEW_TOKEN_HEADER", "REVIEW_TOKEN_TTL_SECONDS", "REVIEW_UNAVAILABLE_DETAIL",
    "CloudReviewRequired", "ReviewSigningKeyUnavailable", "actor_id_of", "disclosure_digest",
    "issue_review_token", "normalize_key", "record_cloud_install_audit", "require_cloud_disclosure_review",
    "verify_cloud_disclosure_review", "verify_review_token",
]
