"""PRD-323 Wave 2: Sovereign PR Review Bot API routes (runs, metrics, start, config, validate)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Mapping, Optional, Tuple
from uuid import UUID

import yaml
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from api.pdlc_changes import _created_by_label, _open_route_db
from core.auth.a_person import require_a_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from services.git_proxy.grants import GitGrantError, validate_repo_slug
from services.pdlc.pr_review_bot import (
    ReviewBotConfig,
    ReviewConfigError,
    parse_review_config,
    serialize_review_config,
)
from services.pdlc.pr_review_runner import get_review_run, list_review_runs, start_pr_review
from services.pdlc.prove_pr import (
    ProvePrError,
    PullRequestMetadata,
    WorkflowConfirmationRequiredError,
    fetch_pr_metadata,
    is_pdlc_enabled,
    parse_github_pr_address,
)
from services.workflow_engine.checks import github as gh_checks
from services.workflow_engine.checks.base import CheckFailed, NoAnswer
from services.workflow_engine.checks.github_review import (
    GET_FILE_CONTENT_ACTION,
    REVIEW_CONFIG_PATH,
    _decode_review_config_payload,
)
from services.workflow_engine.origin import KeptElsewhere
from services.workflow_engine.start import CannotStart

router = APIRouter(prefix="/api/v1/pdlc/reviews", tags=["pdlc-reviews"])

VIEWER = Depends(require_workspace_permission("playbooks:read"))
EXECUTOR = Depends(require_workspace_permission("playbooks:execute"))


class StartReviewRequest(BaseModel):
    pr_url: Optional[str] = Field(default=None, max_length=500)
    repo: Optional[str] = Field(default=None, max_length=200)
    pull: Optional[int] = Field(default=None, ge=1)


class ValidateReviewConfigRequest(BaseModel):
    yaml: Optional[str] = Field(default=None, max_length=64 * 1024)
    config: Optional[Dict[str, Any]] = None


def _resolve_repo_and_pull(body: StartReviewRequest) -> Tuple[str, int]:
    if body.pr_url and body.pr_url.strip():
        try:
            addr = parse_github_pr_address(body.pr_url)
        except ProvePrError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        return addr.repository, addr.number
    if not body.repo or body.pull is None:
        raise HTTPException(
            status_code=422,
            detail="Provide pr_url or both repo (owner/name) and pull (number).",
        )
    try:
        return validate_repo_slug(body.repo), int(body.pull)
    except GitGrantError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


def _list_runs_sync(
    request: Request, workspace_id: UUID, limit: int, repo: Optional[str],
) -> Dict[str, Any]:
    with _open_route_db(request) as db:
        try:
            return list_review_runs(db, workspace_id, limit=limit, repo=repo)
        except Exception:
            db.rollback()
            raise


def _get_run_sync(request: Request, workspace_id: UUID, run_id: UUID) -> Dict[str, Any]:
    with _open_route_db(request) as db:
        try:
            found = get_review_run(db, workspace_id, run_id)
        except Exception:
            db.rollback()
            raise
    if found is None:
        raise HTTPException(status_code=404, detail="PR review run not found.")
    return found


def _start_review_sync(
    request: Request,
    workspace_id: UUID,
    actor_id: int,
    created_by: str,
    meta: PullRequestMetadata,
) -> Dict[str, Any]:
    with _open_route_db(request) as db:
        try:
            run = start_pr_review(
                db,
                workspace_id,
                repo=meta.repo,
                pull=meta.pull,
                commit=meta.commit,
                branch=meta.branch,
                started_by=actor_id,
                created_by=created_by,
            )
        except WorkflowConfirmationRequiredError as exc:
            db.commit()  # persist newly seeded workflow so a second person can confirm it (US-307)
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "message": str(exc),
                    "needs_confirmation": True,
                    "definition_id": str(exc.definition_id),
                    "version": exc.version,
                },
            ) from None
        except (CannotStart, KeptElsewhere, ProvePrError, ValueError) as exc:
            db.rollback()
            raise HTTPException(status_code=422, detail=str(exc)) from None
        db.commit()
        db.refresh(run)
        return {
            "run_id": str(run.id),
            "repo": meta.repo,
            "pull": meta.pull,
            "commit": meta.commit,
            "branch": meta.branch,
            "pr_url": meta.pr_url,
            "state": run.state,
        }


def _is_not_found_result(result: Mapping[str, Any]) -> bool:
    err = str(result.get("error") or "").lower()
    return result.get("status_code") == 404 or "not found" in err or "404" in err


async def _fetch_repo_review_config(workspace_id: UUID, clean_repo: str) -> Tuple[str, ReviewBotConfig]:
    owner, name = clean_repo.split("/", 1)
    try:
        async with gh_checks._executor(workspace_id) as executor:
            result = await executor.execute(
                action=GET_FILE_CONTENT_ACTION,
                # Omit `ref` so GitHub serves the repository's default branch.
                params={"owner": owner, "repo": name, "path": REVIEW_CONFIG_PATH},
                agent_id=0,
                workspace_id=workspace_id,
                app_name="GITHUB",
                skip_validation=True,
            )
    except (CheckFailed, NoAnswer) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    if not isinstance(result, Mapping):
        return "default", ReviewBotConfig()
    if not result.get("success"):
        if _is_not_found_result(result):
            return "default", ReviewBotConfig()
        raise HTTPException(
            status_code=422,
            detail=f"Could not read {REVIEW_CONFIG_PATH}: {str(result.get('error') or 'GitHub error')[:200]}",
        )
    try:
        return "repo", _decode_review_config_payload(result.get("data"))
    except CheckFailed as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


@router.get("/runs", dependencies=[VIEWER])
async def get_review_runs(
    request: Request,
    limit: int = Query(default=25, ge=1, le=100),
    repo: Optional[str] = Query(default=None, max_length=200),
    ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Dict[str, Any]:
    """List workspace-scoped ``review-pull-request`` runs newest-first with aggregate metrics."""
    clean_repo: Optional[str] = None
    if repo is not None and repo.strip():
        try:
            clean_repo = validate_repo_slug(repo.strip())
        except GitGrantError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
    return await asyncio.to_thread(_list_runs_sync, request, ctx.workspace_id, limit, clean_repo)


@router.get("/runs/{run_id}", dependencies=[VIEWER])
async def get_review_run_detail(
    request: Request,
    run_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Dict[str, Any]:
    """Fetch a single workspace-scoped PR review run including parsed findings."""
    return await asyncio.to_thread(_get_run_sync, request, ctx.workspace_id, run_id)


def _check_pdlc_enabled_sync(request: Request, workspace_id: UUID) -> None:
    with _open_route_db(request) as db:
        if not is_pdlc_enabled(db, workspace_id):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="PDLC is not enabled for this workspace. Enable the PDLC module or coding sandboxes first.",
            )


@router.post("/start", status_code=status.HTTP_201_CREATED, dependencies=[EXECUTOR])
async def start_review(
    request: Request,
    body: StartReviewRequest,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Dict[str, Any]:
    """Resolve authoritative PR metadata from GitHub and start a ``review-pull-request`` run."""
    repo, pull = _resolve_repo_and_pull(body)
    await asyncio.to_thread(_check_pdlc_enabled_sync, request, ctx.workspace_id)
    try:
        meta = await fetch_pr_metadata(ctx.workspace_id, repo, pull)
    except ProvePrError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return await asyncio.to_thread(
        _start_review_sync, request, ctx.workspace_id, person, _created_by_label(ctx, person), meta,
    )


@router.get("/config", dependencies=[VIEWER])
async def get_review_config(
    repo: str = Query(..., min_length=3, max_length=200),
    ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Dict[str, Any]:
    """Load and validate ``.automatos-review.yaml`` from the repository's default branch."""
    try:
        clean_repo = validate_repo_slug(repo.strip())
    except GitGrantError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    source, cfg = await _fetch_repo_review_config(ctx.workspace_id, clean_repo)
    try:
        cfg_dict, cfg_yaml = serialize_review_config(cfg)
    except ReviewConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return {"repo": clean_repo, "source": source, "config": cfg_dict, "yaml": cfg_yaml}


@router.post("/validate-config", dependencies=[VIEWER])
async def validate_review_config(body: ValidateReviewConfigRequest) -> Dict[str, Any]:
    """Validate a candidate ``.automatos-review.yaml`` string or config dict under strict YAML 1.2 rules."""
    has_yaml = body.yaml is not None
    has_cfg = body.config is not None
    if has_yaml == has_cfg:
        raise HTTPException(status_code=422, detail="Provide exactly one of 'yaml' or 'config'.")
    if has_cfg:
        try:
            encoded = json.dumps(body.config).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid config payload: {exc}") from None
        if len(encoded) > 64 * 1024:
            raise HTTPException(status_code=422, detail="Config payload exceeds maximum allowed size (64 KB).")
    try:
        raw_yaml = body.yaml if has_yaml else yaml.safe_dump(body.config, sort_keys=False, allow_unicode=True)
        cfg = parse_review_config(raw_yaml or "")
    except (ReviewConfigError, yaml.YAMLError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    cfg_dict, cfg_yaml = serialize_review_config(cfg)
    return {"valid": True, "config": cfg_dict, "yaml": cfg_yaml}
