"""PRD-324 Wave 2: pluggable SaaS webhook signature profiles and payload scrubbing.

Pure, lock-free verification for:
- ``standard_webhooks`` (default): ``webhook-id``, ``webhook-timestamp``, ``webhook-signature`` (``v1,<b64>``)
- ``shopify_hmac``: ``X-Shopify-Hmac-Sha256`` + ``X-Shopify-Webhook-Id`` (dedup bound to ``SHA-256(raw_body)``)
- ``github_hmac``: ``X-Hub-Signature-256`` + ``X-GitHub-Delivery`` (dedup bound to ``SHA-256(raw_body)``)
- ``stripe_v1``: ``Stripe-Signature`` (rejecting duplicate ``t=``, ``±300 s`` skew, any matching ``v1=``)
- ``bearer_secret``: ``Authorization: Bearer <token>`` (constant-time SHA-256 digest compare)

All comparisons operate on ``bytes`` via ``hmac.compare_digest``. Malformed secrets, non-ASCII headers,
or invalid base64 fail closed (``ok=False``) so callers return a uniform ``401``.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from uuid import uuid4

from core.monitoring.secret_scrubber import REDACTED, redact_context_value, redact_log_secrets
from services.workflow_engine.format import kinds

STANDARD_WEBHOOKS = "standard_webhooks"
SHOPIFY_HMAC = "shopify_hmac"
GITHUB_HMAC = "github_hmac"
STRIPE_V1 = "stripe_v1"
BEARER_SECRET = "bearer_secret"
DDEF_HMAC = "ddef_hmac"

ALL_PROFILES: Tuple[str, ...] = (STANDARD_WEBHOOKS, SHOPIFY_HMAC, GITHUB_HMAC, STRIPE_V1, BEARER_SECRET, DDEF_HMAC)
VENDOR_HMAC_PROFILES: Tuple[str, ...] = (SHOPIFY_HMAC, GITHUB_HMAC, STRIPE_V1)
BODY_DEDUP_PROFILES: Tuple[str, ...] = (SHOPIFY_HMAC, GITHUB_HMAC)
AUTO_SECRET_PROFILES: Tuple[str, ...] = (STANDARD_WEBHOOKS, BEARER_SECRET, DDEF_HMAC)

OLDEST_SECONDS = 300
MAX_ID = 200
MAX_SECRET_LEN = 1024
HMAC_MIN_SECRET = 16
BEARER_MIN_SECRET = 24
SECRET_PREFIX = "whsec_"
DDEF_SECRET_PREFIX = "ddef_whsec_"
SECRET_BYTES = 32
PREVIEW_MAX_BYTES = 16_384
_SECONDS = re.compile(r"[0-9]{1,12}")
_MAX_SCRUB_DEPTH = 24


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    delivery_key: Optional[str]
    dedup_key: Optional[str]
    payload_sha256: str


def secret_digest(secret: str) -> str:
    """Stable SHA-256 hex digest for TOCTOU rechecks after acquiring ``FOR UPDATE``."""
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def requires_supplied_secret(profile: str) -> bool:
    return profile in VENDOR_HMAC_PROFILES


def min_secret_length(profile: str) -> int:
    return BEARER_MIN_SECRET if profile == BEARER_SECRET else HMAC_MIN_SECRET


def validate_secret(profile: str, secret: str) -> None:
    """Raise ``ValueError`` when ``secret`` is invalid or too short for ``profile``."""
    if profile not in ALL_PROFILES:
        raise ValueError(f"Unknown signature profile: {profile!r}")
    if not isinstance(secret, str) or not secret or len(secret) > MAX_SECRET_LEN:
        raise ValueError("Signing secret must be a non-empty string up to 1024 characters.")
    if profile == STANDARD_WEBHOOKS:
        _decode_standard_key(secret, check_min=True)
        return
    minimum = min_secret_length(profile)
    if len(secret) < minimum:
        raise ValueError(f"Signing secret for {profile} must be at least {minimum} characters.")
    try:
        secret.encode("utf-8")
    except UnicodeEncodeError as problem:
        raise ValueError("Signing secret must be valid UTF-8.") from problem


def generate_secret(profile: str) -> Optional[str]:
    """Auto-generate a 32-byte secret for ``standard_webhooks``, ``bearer_secret``, or ``ddef_hmac``."""
    import secrets

    if profile == STANDARD_WEBHOOKS:
        return SECRET_PREFIX + base64.b64encode(secrets.token_bytes(SECRET_BYTES)).decode("ascii")
    if profile == BEARER_SECRET:
        return secrets.token_urlsafe(SECRET_BYTES)
    if profile == DDEF_HMAC:
        return DDEF_SECRET_PREFIX + secrets.token_urlsafe(SECRET_BYTES)
    return None


def normalize_headers(headers: Mapping[str, str]) -> Dict[str, str]:
    return {str(k).lower(): str(v) for k, v in headers.items()}


def _utf8_bytes(value: str) -> Optional[bytes]:
    try:
        return value.encode("utf-8")
    except UnicodeEncodeError:
        return None


def _decode_standard_key(secret: str, *, check_min: bool = False) -> bytes:
    raw = secret.removeprefix(SECRET_PREFIX)
    try:
        key = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as problem:
        raise ValueError("Standard Webhooks secret must be valid base64 (optionally prefixed with whsec_).") from problem
    if check_min and len(key) < HMAC_MIN_SECRET:
        raise ValueError(f"Standard Webhooks secret must decode to at least {HMAC_MIN_SECRET} bytes.")
    return key


def sign_standard(secret: str, call_id: str, timestamp: str, body: bytes) -> str:
    key = _decode_standard_key(secret)
    msg = f"{call_id}.{timestamp}.".encode("utf-8") + body
    return base64.b64encode(hmac.new(key, msg, hashlib.sha256).digest()).decode("ascii")


def _fresh_timestamp(ts: str, now: datetime) -> bool:
    return bool(_SECONDS.fullmatch(ts)) and abs(now.timestamp() - int(ts)) <= OLDEST_SECONDS


def _verify_standard(secret: str, h: Mapping[str, str], body: bytes, now: datetime, sha: str) -> VerificationResult:
    call_id = h.get("webhook-id", "")
    ts = h.get("webhook-timestamp", "")
    sigs = h.get("webhook-signature", "")
    if not (0 < len(call_id) <= MAX_ID) or not _fresh_timestamp(ts, now) or not sigs:
        return VerificationResult(False, None, None, sha)
    try:
        wanted = sign_standard(secret, call_id, ts, body).encode("utf-8")
    except (ValueError, UnicodeEncodeError):
        return VerificationResult(False, None, None, sha)
    for token in sigs.split():
        if not token.startswith("v1,"):
            continue
        candidate = _utf8_bytes(token.partition(",")[2])
        if candidate is not None and hmac.compare_digest(wanted, candidate):
            return VerificationResult(True, call_id, f"webhook:{call_id}", sha)
    return VerificationResult(False, None, None, sha)


def _verify_shopify(secret: str, h: Mapping[str, str], body: bytes, _now: datetime, sha: str) -> VerificationResult:
    sig = h.get("x-shopify-hmac-sha256", "")
    delivery = h.get("x-shopify-webhook-id", "")
    if not sig or not (0 < len(delivery) <= MAX_ID):
        return VerificationResult(False, None, None, sha)
    secret_bytes = _utf8_bytes(secret)
    sig_bytes = _utf8_bytes(sig)
    if secret_bytes is None or sig_bytes is None:
        return VerificationResult(False, None, None, sha)
    expected = base64.b64encode(hmac.new(secret_bytes, body, hashlib.sha256).digest())
    ok = hmac.compare_digest(expected, sig_bytes)
    return VerificationResult(ok, delivery if ok else None, f"webhook:{SHOPIFY_HMAC}:{sha}" if ok else None, sha)


def _verify_github(secret: str, h: Mapping[str, str], body: bytes, _now: datetime, sha: str) -> VerificationResult:
    sig = h.get("x-hub-signature-256", "")
    delivery = h.get("x-github-delivery", "")
    if not sig.startswith("sha256=") or not (0 < len(delivery) <= MAX_ID):
        return VerificationResult(False, None, None, sha)
    secret_bytes = _utf8_bytes(secret)
    sent_bytes = _utf8_bytes(sig[7:])
    if secret_bytes is None or sent_bytes is None:
        return VerificationResult(False, None, None, sha)
    expected = hmac.new(secret_bytes, body, hashlib.sha256).hexdigest().encode("utf-8")
    ok = hmac.compare_digest(expected, sent_bytes)
    return VerificationResult(ok, delivery if ok else None, f"webhook:{GITHUB_HMAC}:{sha}" if ok else None, sha)


def _parse_stripe_header(header: str) -> Tuple[Optional[str], List[str]]:
    timestamps: List[str] = []
    sigs: List[str] = []
    for part in header.split(","):
        key, sep, val = part.strip().partition("=")
        if not sep:
            continue
        if key == "t":
            timestamps.append(val)
        elif key == "v1":
            sigs.append(val)
    if len(timestamps) != 1 or not sigs:
        return None, []
    return timestamps[0], sigs


def _verify_stripe(secret: str, h: Mapping[str, str], body: bytes, now: datetime, sha: str) -> VerificationResult:
    ts, sigs = _parse_stripe_header(h.get("stripe-signature", ""))
    if ts is None or not _fresh_timestamp(ts, now):
        return VerificationResult(False, None, None, sha)
    secret_bytes = _utf8_bytes(secret)
    if secret_bytes is None:
        return VerificationResult(False, None, None, sha)
    expected = hmac.new(secret_bytes, f"{ts}.".encode("utf-8") + body, hashlib.sha256).hexdigest().encode("utf-8")
    for candidate in sigs:
        sent_bytes = _utf8_bytes(candidate)
        if sent_bytes is not None and hmac.compare_digest(expected, sent_bytes):
            return VerificationResult(True, None, None, sha)
    return VerificationResult(False, None, None, sha)


def _verify_bearer(secret: str, h: Mapping[str, str], _body: bytes, _now: datetime, sha: str) -> VerificationResult:
    auth = h.get("authorization", "")
    scheme, sep, token = auth.partition(" ")
    if not sep or scheme.lower() != "bearer" or not token or " " in token:
        return VerificationResult(False, None, None, sha)
    secret_bytes = _utf8_bytes(secret)
    token_bytes = _utf8_bytes(token)
    if secret_bytes is None or token_bytes is None:
        return VerificationResult(False, None, None, sha)
    ok = hmac.compare_digest(hashlib.sha256(secret_bytes).digest(), hashlib.sha256(token_bytes).digest())
    if not ok:
        return VerificationResult(False, None, None, sha)
    raw_key = h.get("idempotency-key") or h.get("x-request-id") or ""
    delivery = raw_key if 0 < len(raw_key) <= MAX_ID else None
    dedup = f"webhook:{BEARER_SECRET}:{delivery or uuid4()}"
    return VerificationResult(True, delivery, dedup, sha)


def sign_ddef(secret: str, timestamp: str, body: bytes) -> str:
    """Compute ``sha256=<hex>`` HMAC-SHA256 over ``{timestamp}.{raw_body}`` for ``ddef_hmac``."""
    msg = f"{timestamp}.".encode("utf-8") + body
    return "sha256=" + hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def _verify_ddef(secret: str, h: Mapping[str, str], body: bytes, now: datetime, sha: str) -> VerificationResult:
    ts = h.get("x-ddef-timestamp", "").strip()
    delivery = h.get("x-ddef-delivery-id", "").strip()
    sig = h.get("x-ddef-signature-256", "").strip()
    if not _fresh_timestamp(ts, now) or not (0 < len(delivery) <= MAX_ID) or not sig:
        return VerificationResult(False, None, None, sha)
    secret_bytes = _utf8_bytes(secret)
    if secret_bytes is None:
        return VerificationResult(False, None, None, sha)
    mac = hmac.new(secret_bytes, f"{ts}.".encode("utf-8") + body, hashlib.sha256).digest()
    if sig.startswith("sha256="):
        sent = _utf8_bytes(sig[7:])
        expected = mac.hex().encode("utf-8")
    else:
        sent = _utf8_bytes(sig)
        expected = base64.b64encode(mac)
    ok = sent is not None and hmac.compare_digest(expected, sent)
    return VerificationResult(ok, delivery if ok else None, f"webhook:{DDEF_HMAC}:{delivery}" if ok else None, sha)


_VERIFIERS = {
    STANDARD_WEBHOOKS: _verify_standard,
    SHOPIFY_HMAC: _verify_shopify,
    GITHUB_HMAC: _verify_github,
    STRIPE_V1: _verify_stripe,
    BEARER_SECRET: _verify_bearer,
    DDEF_HMAC: _verify_ddef,
}


def verify(profile: str, secret: str, headers: Mapping[str, str], body: bytes, now: datetime) -> VerificationResult:
    sha = hashlib.sha256(body).hexdigest()
    verifier = _VERIFIERS.get(profile)
    if verifier is None or not secret:
        return VerificationResult(False, None, None, sha)
    return verifier(secret, normalize_headers(headers), body, now, sha)


def verify_any_secret(
    profile: str,
    active_secret: str,
    previous_secret: Optional[str],
    previous_expires_at: Optional[datetime],
    headers: Mapping[str, str],
    body: bytes,
    now: datetime,
) -> Tuple[VerificationResult, Optional[str]]:
    """Verify against the active secret, or an unexpired previous secret during rotation grace."""
    result = verify(profile, active_secret, headers, body, now)
    if result.ok:
        return result, secret_digest(active_secret)
    if previous_secret and previous_expires_at is not None and previous_expires_at > now:
        prev_result = verify(profile, previous_secret, headers, body, now)
        if prev_result.ok:
            return prev_result, secret_digest(previous_secret)
    return result, None


def _parse_redact_paths(redact_fields: Sequence[str]) -> Tuple[Tuple[str, ...], ...]:
    return tuple(tuple(part for part in path.split(".") if part) for path in redact_fields if path)


def _clean_text(text: str) -> str:
    return text.replace("\x00", "")


def _scrub_node(value: Any, paths: Tuple[Tuple[str, ...], ...], current: Tuple[str, ...], depth: int) -> Any:
    if depth > _MAX_SCRUB_DEPTH:
        return REDACTED
    if isinstance(value, str):
        return redact_log_secrets(_clean_text(value))
    if isinstance(value, list):
        return [_scrub_node(item, paths, current, depth + 1) for item in value]
    if not isinstance(value, Mapping):
        return value
    out: Dict[str, Any] = {}
    for k, v in value.items():
        key_str = _clean_text(str(k))
        next_path = (*current, key_str)
        if any(path == next_path for path in paths):
            out[key_str] = REDACTED
        elif isinstance(v, str):
            out[key_str] = redact_context_value(key_str, _clean_text(v))
        elif redact_context_value(key_str, "probe") == REDACTED:
            out[key_str] = REDACTED
        else:
            out[key_str] = _scrub_node(v, paths, next_path, depth + 1)
    return out


def scrub_value(value: Any, redact_fields: Iterable[str] = ()) -> Any:
    """Scrub secret shapes/keys and any configured ``redact_fields`` dot-paths."""
    return _scrub_node(value, _parse_redact_paths(tuple(redact_fields)), (), 0)


def scrub_secrets_only(value: Any) -> Any:
    """Scrub credentials/API keys via ``secret_scrubber`` while keeping business fields for replay."""
    return _scrub_node(value, (), (), 0)


def scrub_json_facts(facts: Mapping[str, Any], schema: Mapping[str, Any], redact_fields: Sequence[str] = ()) -> Dict[str, Any]:
    """Scrub ``json``-kind facts before persisting onto ``WorkflowRun.facts``."""
    return {
        name: (scrub_value(val, redact_fields) if schema.get(name) == kinds.JSON else val)
        for name, val in facts.items()
    }


def fill_with_redaction(
    with_map: Mapping[str, Any],
    knows: Mapping[str, Any],
    facts_schema: Optional[Mapping[str, Any]] = None,
    redact_fields: Sequence[str] = (),
) -> Dict[str, Any]:
    """Fill ``starts.with`` preserving payload-relative ``redact_fields`` for extracted ``json`` subtrees."""
    from services.workflow_engine.format.values import fill

    if not facts_schema or "body" not in knows or not isinstance(knows["body"], Mapping):
        return fill(with_map, knows)
    scrubbed_knows = {**knows, "body": scrub_value(knows["body"], redact_fields)}
    return {
        name: fill(expr, scrubbed_knows if facts_schema.get(name) == kinds.JSON else knows)
        for name, expr in with_map.items()
    }


def preview_payload(value: Any, redact_fields: Iterable[str] = (), *, max_bytes: int = PREVIEW_MAX_BYTES) -> Optional[Dict[str, Any]]:
    """Return a bounded, redacted JSON preview safe for audit receipt storage."""
    if not isinstance(value, Mapping):
        return None
    scrubbed = scrub_value(value, redact_fields)
    encoded = json.dumps(scrubbed, separators=(",", ":"), default=str).encode("utf-8")
    if len(encoded) <= max_bytes:
        return scrubbed
    return {"_truncated": True, "_bytes": len(encoded), "keys": sorted(str(k) for k in value.keys())[:40]}
