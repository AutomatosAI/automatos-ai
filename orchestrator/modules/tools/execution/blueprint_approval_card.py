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
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{7,64}$")
_UUID_RE = re.compile(r"^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$")
_TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T[0-9:.]{5,18}(?:Z|[+-]\d{2}:\d{2})?$")
_WEB_LINK_RE = re.compile(r"^https://[^\s<>\"']{1,400}$")
_ALLOWED_ROLLOUTS = frozenset({"deploys_now", "pull_request", "needs_repository", "not_by_automatos"})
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


def _clean_shape(raw: Any, shape: re.Pattern[str]) -> Optional[str]:
    """A digest, a commit, an id or a time, let through by its exact shape: ``_clean_text`` reads a long hex run as a secret key."""
    return raw if isinstance(raw, str) and shape.fullmatch(raw) else None


def _clean_build(raw: Any) -> Optional[Dict[str, Any]]:
    """The build to approve. One without its digest, commit and change is not a build: nothing is offered then."""
    if not isinstance(raw, Mapping):
        return None
    if raw.get("available") is not True:
        return {
            "available": False, "reason_code": _clean_text(raw.get("reason_code"), 40),
            "reason": _clean_text(raw.get("reason"), 280),
        }
    digest, commit = _clean_shape(raw.get("image_digest"), _DIGEST_RE), _clean_shape(raw.get("commit_sha"), _COMMIT_RE)
    run_id = _clean_shape(raw.get("source_run_id"), _UUID_RE)
    if digest is None or commit is None or run_id is None:
        return None
    return {
        "available": True, "image_digest": digest, "commit_sha": commit, "source_run_id": run_id,
        "release_id": _clean_shape(raw.get("release_id"), _UUID_RE),
        "built_at": _clean_shape(raw.get("built_at"), _TIME_RE),
        "change_title": _clean_text(raw.get("change_title"), 200),
        "newer_build_note": _clean_text(raw.get("newer_build_note"), 280),
    }


def _clean_approved(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, Mapping):
        return None
    digest, commit = _clean_shape(raw.get("image_digest"), _DIGEST_RE), _clean_shape(raw.get("commit_sha"), _COMMIT_RE)
    return {"image_digest": digest, "commit_sha": commit} if digest and commit else None


def sanitize_blueprint_approval(raw: Any) -> Optional[Dict[str, Any]]:
    """Return a validated ``blueprint_approval@1`` turn part dict, or ``None`` if invalid.

    Without its approval's id: a chat is read by people who may not answer approvals, and the card asks for its own fresh copy."""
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
    rollout = str(raw.get("app_rollout") or "")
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
        "image_digest": _clean_shape(raw.get("image_digest"), _DIGEST_RE),
        "build": _clean_build(raw.get("build")),
        "approved_build": _clean_approved(raw.get("approved_build")),
        "pull_request": _clean_shape(raw.get("pull_request"), _WEB_LINK_RE),
        "app_rollout": rollout if rollout in _ALLOWED_ROLLOUTS else None,
        "app_rollout_says": _clean_text(raw.get("app_rollout_says"), 400),
        "needs_another_person": raw.get("needs_another_person") is True,
        "source_run_id": _clean_text(raw.get("source_run_id"), 64),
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
