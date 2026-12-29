"""PRD-323 Wave 2: Handlers for ``platform_list_pr_reviews`` and ``platform_validate_pr_review_config``."""
from __future__ import annotations

from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session

from services.git_proxy.grants import GitGrantError, validate_repo_slug
from services.pdlc.pr_review_bot import ReviewConfigError, parse_review_config, serialize_review_config
from services.pdlc.pr_review_runner import list_review_runs

Params = Dict[str, Any]
Answer = Dict[str, Any]


async def list_pr_reviews(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """List workspace-scoped ``review-pull-request`` runs and aggregate metrics."""
    raw_repo = str(params.get("repo") or "").strip()
    clean_repo = None
    if raw_repo:
        try:
            clean_repo = validate_repo_slug(raw_repo)
        except GitGrantError as exc:
            return {"success": False, "error": str(exc)}
    raw_limit = params.get("limit")
    if isinstance(raw_limit, bool) or raw_limit is None:
        limit = 25
    else:
        try:
            limit = max(1, min(int(raw_limit), 100))
        except (TypeError, ValueError):
            limit = 25
    data = list_review_runs(db, workspace_id, limit=limit, repo=clean_repo)
    return {"success": True, **data}


async def validate_pr_review_config(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """Validate candidate ``.automatos-review.yaml`` text under strict YAML 1.2 rules."""
    _ = db, workspace_id
    raw_yaml = params.get("yaml")
    if not isinstance(raw_yaml, str):
        return {"success": False, "valid": False, "error": "Provide 'yaml' as a string."}
    try:
        cfg = parse_review_config(raw_yaml)
        cfg_dict, cfg_yaml = serialize_review_config(cfg)
    except ReviewConfigError as exc:
        return {"success": False, "valid": False, "error": str(exc)}
    return {"success": True, "valid": True, "config": cfg_dict, "yaml": cfg_yaml}


PR_REVIEW_HANDLERS = {
    "platform_list_pr_reviews": list_pr_reviews,
    "platform_validate_pr_review_config": validate_pr_review_config,
}

__all__ = ["PR_REVIEW_HANDLERS", "list_pr_reviews", "validate_pr_review_config"]
