"""PRD-326 Wave 2A (US-202): ``blueprint_approval@1`` chat turn part validator & extractor.

Stdlib-only: chat seams (``consumers.chatbot.turn_parts``) import this directly.
Validates and sanitizes any ``blueprint_approval@1`` payload returned by
``platform_pdlc_compose_blueprint`` / ``platform_pdlc_get_blueprint`` (or
``frontend_data.blueprint_approval``) so chat transcripts never contain control
characters, bidi overrides, raw allowlists, or secret shapes.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional

from modules.tools.execution.grill_me_card import plain_text
from modules.tools.execution.key_card import looks_like_a_key

BLUEPRINT_APPROVAL_PART = "blueprint_approval@1"
APPROVAL_CARD_KEY = "blueprint_approval"
BLUEPRINT_ACTIONS = frozenset({"platform_pdlc_compose_blueprint", "platform_pdlc_get_blueprint"})

_ALLOWED_STATUSES = frozenset({"draft", "staged", "awaiting_prod_approval", "active", "superseded", "failed"})
_ALLOWED_TIERS = frozenset({"read_only", "write_approved", "standard", "full_write", "missing"})
_REDACT_PATH_RE = re.compile(r"^[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*$")
_MAX_REDACT = 30


def _clean_text(raw: Any, limit: int = 240) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    cleaned = plain_text(" ".join(raw.split())).strip()
    if not cleaned or looks_like_a_key(cleaned):
        return None
    return cleaned[:limit]


def _clean_redact_fields(raw: Any) -> List[str]:
    if not isinstance(raw, list):
        return []
    out: List[str] = []
    for item in raw[:_MAX_REDACT]:
        if isinstance(item, str) and _REDACT_PATH_RE.fullmatch(item.strip()):
            out.append(item.strip())
    return out


def _clean_positive_int(raw: Any, default: Optional[int] = None) -> Optional[int]:
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return raw
    return default


def sanitize_blueprint_approval(raw: Any) -> Optional[Dict[str, Any]]:
    """Return a validated ``blueprint_approval@1`` turn part dict, or ``None`` if invalid."""
    if not isinstance(raw, Mapping):
        return None
    bp_id, app_id = _clean_text(raw.get("blueprint_id"), 64), _clean_text(raw.get("app_id"), 64)
    trigger_event = _clean_text(raw.get("trigger_event"), 120)
    connector_action = _clean_text(raw.get("connector_action"), 120)
    if not bp_id or not app_id or not trigger_event or not connector_action:
        return None
    status = str(raw.get("status") or "draft").strip().lower()
    conn_tier = str(raw.get("connection_tier") or "missing").strip().lower()
    conn_ready = bool(raw.get("connection_ready", conn_tier in ("write_approved", "standard", "full_write")))
    connect_needed = bool(raw.get("connect_app_needed", not conn_ready))
    stg_verified = bool(raw.get("stg_verified", raw.get("staging_verified", False)))
    scorecard_ok = bool(raw.get("scorecard_verified", raw.get("scorecard_verified_good", False)))
    return {
        "type": BLUEPRINT_APPROVAL_PART, "schema_version": BLUEPRINT_APPROVAL_PART,
        "blueprint_id": bp_id, "app_id": app_id, "app_name": _clean_text(raw.get("app_name"), 120) or "app",
        "status": status if status in _ALLOWED_STATUSES else "draft",
        "trigger_event": trigger_event,
        "webhook_profile": _clean_text(raw.get("webhook_profile"), 32) or "ddef_hmac",
        "connector_action": connector_action,
        "required_scope_tier": _clean_text(raw.get("required_scope_tier"), 32) or "write_approved",
        "connection_ready": conn_ready, "connect_app_needed": connect_needed,
        "connection_tier": conn_tier if conn_tier in _ALLOWED_TIERS else "missing",
        "llm_tokens_at_runtime": 0, "redact_fields": _clean_redact_fields(raw.get("redact_fields")),
        "secret_delivery_mode": _clean_text(raw.get("secret_delivery_mode"), 32) or "external_secrets",
        "per_env_isolated": True, "plaintext_in_git": False,
        "stg_verified": stg_verified, "scorecard_verified": scorecard_ok,
        "prod_namespace": _clean_text(raw.get("prod_namespace"), 120) or "app-prod",
        "prod_replicas": _clean_positive_int(raw.get("prod_replicas"), 2),
        "image_digest": _clean_text(raw.get("image_digest"), 128),
        "source_run_id": _clean_text(raw.get("source_run_id"), 64),
        "approval_grant_id": _clean_positive_int(raw.get("approval_grant_id")),
        "digest_sha256": _clean_text(raw.get("digest_sha256"), 64),
        "plain_english_summary": _clean_text(raw.get("plain_english_summary"), 280) or "",
    }


def blueprint_approval_part(action: Any, result: Any) -> Optional[Dict[str, Any]]:
    """Extract a validated ``blueprint_approval@1`` turn part from a tool outcome."""
    if not isinstance(result, Mapping):
        return None
    fd = result.get("frontend_data")
    candidate = fd.get(APPROVAL_CARD_KEY) if isinstance(fd, Mapping) else None
    if candidate is None and str(action).strip() in BLUEPRINT_ACTIONS:
        candidate = result.get("approval_card")
    return sanitize_blueprint_approval(candidate)
