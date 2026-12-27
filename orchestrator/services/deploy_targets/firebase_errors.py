"""PRD-322 Wave 2 (US-202, US-203) — Validators, secret scrubbing, and GCP error translation."""
from __future__ import annotations

import re

FIREBASE_CONSOLE_URL = "https://console.firebase.google.com/"
PROJECT_ID_RE = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
SITE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
CHANNEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,30}$")
_TTL_RE = re.compile(r"^([1-9][0-9]{0,6})([smhd])$")
_MIN_TTL_SECONDS = 3600
_MAX_TTL_SECONDS = 30 * 86400

_SCRUB_PATTERNS = (
    re.compile(r"ya29\.[A-Za-z0-9_.\-]+"),
    re.compile(r"1//0[A-Za-z0-9_.\-]{12,}"),
    re.compile(r"GOCSPX-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"(?i)Bearer\s+[A-Za-z0-9_.\-]+"),
    re.compile(r"-----BEGIN\s+[A-Z0-9 ]*PRIVATE\s+KEY-----[\s\S]*?(?:-----END\s+[A-Z0-9 ]*PRIVATE\s+KEY-----|$)"),
    re.compile(r'"private_key"\s*:\s*"[^"]*"'),
    re.compile(r'"access_token"\s*:\s*"[^"]*"'),
    re.compile(r'"refresh_token"\s*:\s*"[^"]*"'),
    re.compile(r'"client_secret"\s*:\s*"[^"]*"'),
)


class FirebaseHostingError(RuntimeError):
    """Safe, plain-English error for Firebase Hosting auth/deploy operations (never echoes secrets)."""

    def __init__(self, code: str, message: str, *, status_code: int | None = None) -> None:
        self.code = code
        self.user_message = scrub_secret_text(message)
        self.status_code = status_code
        super().__init__(self.user_message)


def scrub_secret_text(text: str) -> str:
    """Redact Google tokens, Bearer headers, and PEM private keys from any diagnostic text."""
    cleaned = str(text or "")
    for pat in _SCRUB_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    return cleaned


def validate_project_id(raw: str) -> str:
    val = str(raw or "").strip()
    if not PROJECT_ID_RE.fullmatch(val):
        raise FirebaseHostingError(
            "INVALID_PROJECT_ID",
            "Firebase project_id must be 6-30 lowercase letters, digits, or hyphens starting with a letter.",
        )
    return val


def validate_site_id(raw: str, *, fallback_project_id: str | None = None) -> str:
    val = str(raw or "").strip() or (fallback_project_id or "").strip()
    if not SITE_ID_RE.fullmatch(val):
        raise FirebaseHostingError(
            "INVALID_SITE_ID",
            "Firebase site_id must be 1-63 lowercase letters, digits, or hyphens.",
        )
    return val


def validate_channel_id(raw: str) -> str:
    val = str(raw or "").strip()
    if not CHANNEL_ID_RE.fullmatch(val) or val == "live":
        raise FirebaseHostingError(
            "INVALID_CHANNEL_ID",
            "Preview channel_id must be 1-31 lowercase letters, digits, or hyphens and cannot be 'live'.",
        )
    return val


def validate_version_name(site_id: str, raw: str) -> str:
    clean_site = validate_site_id(site_id)
    val = str(raw or "").strip()
    pattern = re.compile(rf"^sites/{re.escape(clean_site)}/versions/[A-Za-z0-9_-]{{1,128}}$")
    if not pattern.fullmatch(val):
        raise FirebaseHostingError(
            "INVALID_VERSION_NAME",
            "Firebase version_name does not match the expected site_id/versions/<id> format.",
        )
    return val


def parse_expire_ttl_seconds(raw: str = "7d") -> int:
    """Validate preview channel TTL strictly between 1h and 30d and return total seconds."""
    val = str(raw or "7d").strip().lower()
    m = _TTL_RE.fullmatch(val)
    if not m:
        raise FirebaseHostingError("INVALID_TTL", "expire_ttl must be between 1h and 30d (e.g. '7d', '24h').")
    qty, unit = int(m.group(1)), m.group(2)
    mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]
    seconds = qty * mult
    if not (_MIN_TTL_SECONDS <= seconds <= _MAX_TTL_SECONDS):
        raise FirebaseHostingError("INVALID_TTL", "expire_ttl must be between 1h and 30d.")
    return seconds


def translate_gcp_error(status_code: int, body_text: str) -> FirebaseHostingError:
    """Map GCP/Firebase HTTP errors to fixed plain-English messages (never echoing raw GCP bodies)."""
    lower = (body_text or "").lower()
    if status_code == 404 or "not_found" in lower:
        return FirebaseHostingError(
            "FIREBASE_NOT_INITIALIZED",
            (
                "Firebase Hosting is not initialized for this project yet. "
                f"Open {FIREBASE_CONSOLE_URL}, select your project, and click Continue once to "
                "accept Firebase Terms of Service on the $0 Spark plan."
            ),
            status_code=status_code,
        )
    if status_code == 403 and ("service_disabled" in lower or "has not been used" in lower or "is disabled" in lower):
        return FirebaseHostingError(
            "SERVICE_DISABLED",
            "The Firebase Hosting API (firebasehosting.googleapis.com) is disabled for this Google Cloud project. Enable it in Google Cloud Console and retry.",
            status_code=status_code,
        )
    if status_code in (401, 403) or "permission_denied" in lower:
        return FirebaseHostingError(
            "PERMISSION_DENIED",
            "Permission denied by Firebase Hosting. Grant roles/firebasehosting.admin to the service account or reconnect Google OAuth with Firebase Hosting access.",
            status_code=status_code,
        )
    if status_code == 429 or "resource_exhausted" in lower:
        return FirebaseHostingError(
            "RESOURCE_EXHAUSTED",
            "Firebase Hosting API quota or rate limit reached. Retry shortly or review quotas in Firebase Console.",
            status_code=status_code,
        )
    return FirebaseHostingError(
        "FIREBASE_API_ERROR",
        f"Firebase Hosting request failed (HTTP {status_code}). Verify project_id, site_id, and credentials.",
        status_code=status_code,
    )
