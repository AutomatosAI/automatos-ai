"""PRD-326 Wave 1 (US-104): ``change_timeline@1`` chat turn part validator & extractor.

Stdlib-only: chat seams (``consumers.chatbot.turn_parts``) import this directly.
Validates and sanitizes any ``change_timeline@1`` payload returned by
``platform_pdlc_start_change`` (or ``frontend_data.change_timeline``) so chat
transcripts never contain control characters, bidi overrides, or secret shapes.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional

from modules.tools.execution.grill_me_card import plain_text
from modules.tools.execution.key_card import looks_like_a_key

CHANGE_TIMELINE_PART = "change_timeline@1"
TIMELINE_KEY = "change_timeline"
START_CHANGE_ACTION = "platform_pdlc_start_change"

_MAX_STAGES = 16
_MAX_TEXT = 280
_ALLOWED_STAGE_STATUSES = frozenset({"pending", "in_progress", "completed", "failed", "rolled_back", "action_required"})
_ALLOWED_OVERALL = frozenset({"pending", "in_progress", "awaiting_prod_approval", "live", "failed", "rolled_back"})
_SAFE_URL_RE = re.compile(r"^(?:/(?!/|\\)[A-Za-z0-9._/#?&=-]*|https://github\.com/[A-Za-z0-9._/-]+)$")


def _clean_text(raw: Any, limit: int = _MAX_TEXT) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    cleaned = plain_text(" ".join(raw.split())).strip()
    if not cleaned or looks_like_a_key(cleaned):
        return None
    return cleaned[:limit]


def _clean_href(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 400 or not _SAFE_URL_RE.match(cleaned):
        return None
    return cleaned


def _sanitize_learning_items(raw_items: Any) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(raw_items, list):
        return None
    out: List[Dict[str, Any]] = []
    for raw in raw_items[:20]:
        if not isinstance(raw, Mapping):
            continue
        item_id = _clean_text(raw.get("id"), 64)
        title = _clean_text(raw.get("title"), 200)
        if not item_id or not title:
            continue
        entry: Dict[str, Any] = {
            "id": item_id,
            "title": title,
            "kind": _clean_text(raw.get("kind"), 32) or "invariant",
            "status": _clean_text(raw.get("status"), 32) or "pending",
        }
        href = _clean_href(raw.get("href"))
        if href is not None:
            entry["href"] = href
        out.append(entry)
    return out


def _apply_optional_stage_fields(stage: Dict[str, Any], raw: Mapping[str, Any]) -> None:
    for field, limit in (("ref", 160), ("environment", 32), ("blueprint_id", 64)):
        val = _clean_text(raw.get(field), limit)
        if val is not None:
            stage[field] = val
    href = _clean_href(raw.get("href"))
    if href is not None:
        stage["href"] = href
    grant_id = raw.get("approval_grant_id")
    if isinstance(grant_id, int) and not isinstance(grant_id, bool) and grant_id > 0:
        stage["approval_grant_id"] = grant_id
    count = raw.get("count")
    if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
        stage["count"] = count
    items = _sanitize_learning_items(raw.get("items"))
    if items is not None:
        stage["items"] = items


def _sanitize_stage(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, Mapping):
        return None
    key = _clean_text(raw.get("key"), 48)
    label = _clean_text(raw.get("label"), 120)
    if not key or not label:
        return None
    status = str(raw.get("status") or "pending").strip().lower()
    if status not in _ALLOWED_STAGE_STATUSES:
        status = "pending"
    stage: Dict[str, Any] = {"key": key, "label": label, "status": status}
    _apply_optional_stage_fields(stage, raw)
    return stage


def sanitize_change_timeline(raw: Any) -> Optional[Dict[str, Any]]:
    """Return a validated ``change_timeline@1`` turn part dict, or ``None`` if invalid."""
    if not isinstance(raw, Mapping):
        return None
    run_id = _clean_text(raw.get("run_id"), 64)
    title = _clean_text(raw.get("title"), 240)
    if not run_id or not title:
        return None
    raw_stages = raw.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        return None
    stages: List[Dict[str, Any]] = []
    for item in raw_stages[:_MAX_STAGES]:
        cleaned = _sanitize_stage(item)
        if cleaned is not None:
            stages.append(cleaned)
    if not stages:
        return None
    overall = str(raw.get("overall_status") or "pending").strip().lower()
    if overall not in _ALLOWED_OVERALL:
        overall = "pending"
    bridge_raw = raw.get("deploy_bridge") if isinstance(raw.get("deploy_bridge"), Mapping) else {}
    deploy_bridge = {
        "mode": _clean_text(bridge_raw.get("mode"), 32) or "gitops_pr",
        "gitops_pr_url": _clean_href(bridge_raw.get("gitops_pr_url")),
        "cluster_agent_id": _clean_text(bridge_raw.get("cluster_agent_id"), 64),
    }
    return {
        "type": CHANGE_TIMELINE_PART,
        "schema_version": CHANGE_TIMELINE_PART,
        "run_id": run_id,
        "app_id": _clean_text(raw.get("app_id"), 64),
        "app_name": _clean_text(raw.get("app_name"), 120) or "app",
        "title": title,
        "overall_status": overall,
        "plain_english_summary": _clean_text(raw.get("plain_english_summary"), 280) or "",
        "stages": stages,
        "deploy_bridge": deploy_bridge,
        "updated_at": _clean_text(raw.get("updated_at"), 64),
    }


def change_timeline_part(action: Any, result: Any) -> Optional[Dict[str, Any]]:
    """Extract a validated ``change_timeline@1`` turn part from a tool outcome."""
    if not isinstance(result, Mapping):
        return None
    fd = result.get("frontend_data")
    candidate = fd.get(TIMELINE_KEY) if isinstance(fd, Mapping) else None
    if candidate is None and str(action).strip() == START_CHANGE_ACTION:
        candidate = result.get("timeline")
    return sanitize_change_timeline(candidate)
