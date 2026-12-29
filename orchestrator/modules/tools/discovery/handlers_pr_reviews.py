"""PRD-323 Wave 2: Handlers for ``platform_list_pr_reviews`` and ``platform_validate_pr_review_config``."""
from __future__ import annotations

from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session

from services.native_gitlab import GitLabConfigError, validate_gitlab_project_path
from services.pdlc.pr_review_bot import ReviewConfigError, parse_review_config, serialize_review_config
from services.pdlc.pr_review_runner import get_review_run, list_review_runs
from services.pdlc.review_attestation import attestation_resource_id, get_review_attestation

Params = Dict[str, Any]
Answer = Dict[str, Any]


async def list_pr_reviews(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """List workspace-scoped ``review-pull-request`` runs and aggregate metrics."""
    raw_repo = str(params.get("repo") or "").strip()
    clean_repo = None
    if raw_repo:
        try:
            clean_repo = validate_gitlab_project_path(raw_repo)
        except GitLabConfigError as exc:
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


async def get_pr_review_attestation(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """Fetch and cryptographically verify the PRD-313 Evidence Plane attestation for a review run."""
    raw_id = str(params.get("run_id") or "").strip()
    try:
        run_uuid = UUID(raw_id)
    except (ValueError, TypeError):
        return {"success": False, "error": "Provide a valid UUID for 'run_id'."}
    found = get_review_run(db, workspace_id, run_uuid)
    if found is None:
        return {"success": False, "error": "PR/MR review run not found in this workspace."}
    res_id = (
        attestation_resource_id(
            str(found.get("forge") or "github"),
            str(found.get("repo") or ""),
            int(found["pull"]),
            str(found.get("commit") or ""),
        )
        if found.get("repo") and found.get("pull") and found.get("commit")
        else None
    )
    att = get_review_attestation(
        db, workspace_id, run_uuid, event_id=found.get("attestation_event_id"), resource_id=res_id,
    )
    if att is None:
        return {"success": False, "error": "No Evidence Plane attestation recorded for this review run."}
    return {"success": True, **att}


PR_REVIEW_HANDLERS = {
    "platform_list_pr_reviews": list_pr_reviews,
    "platform_validate_pr_review_config": validate_pr_review_config,
    "platform_get_pr_review_attestation": get_pr_review_attestation,
}

__all__ = [
    "PR_REVIEW_HANDLERS",
    "get_pr_review_attestation",
    "list_pr_reviews",
    "validate_pr_review_config",
]
