"""PRD-322 Wave 2 (IDEA-071) — Deploy-target connectors (Google Firebase Hosting)."""
from __future__ import annotations

from services.deploy_targets.firebase_errors import (
    CHANNEL_ID_RE,
    FIREBASE_CONSOLE_URL,
    PROJECT_ID_RE,
    SITE_ID_RE,
    FirebaseHostingError,
    parse_expire_ttl_seconds,
    scrub_secret_text,
    translate_gcp_error,
    validate_channel_id,
    validate_project_id,
    validate_site_id,
    validate_version_name,
)

__all__ = [
    "CHANNEL_ID_RE",
    "FIREBASE_CONSOLE_URL",
    "FirebaseHostingError",
    "PROJECT_ID_RE",
    "SITE_ID_RE",
    "parse_expire_ttl_seconds",
    "scrub_secret_text",
    "translate_gcp_error",
    "validate_channel_id",
    "validate_project_id",
    "validate_site_id",
    "validate_version_name",
]
