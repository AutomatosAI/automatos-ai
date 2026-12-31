"""
Workspace GitHub Integration
==============================
PRD-66 Phase 2: GitHub repo browsing + cloning via Composio

  GET  /api/workspaces/{workspace_id}/github/repos  — list user's GitHub repos
  POST /api/workspaces/{workspace_id}/github/clone  — clone a repo into workspace
"""

import asyncio
import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.auth.dependencies import RequestContext
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from core.composio.entity_manager import EntityManager
from core.workspaces.audit_route import records

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/workspaces/{workspace_id}/github",
    tags=["workspace-github"],
)

# Allowed hosts for clone URLs
_ALLOWED_CLONE_HOSTS = {"github.com", "gitlab.com", "bitbucket.org"}

# Safe branch name pattern (git ref chars, no .., @{, leading/trailing whitespace)
_BRANCH_RE = re.compile(r"^[A-Za-z0-9._/\-]+$")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_GITHUB_NOT_CONNECTED_MSG = (
    "GitHub is not connected for this workspace. "
    "Connect it on Tools & Integrations, and then try again."
)
_CANNOT_LIST = "GitHub did not give us the list of repositories. Try again in a moment. If it keeps happening, connect GitHub again."
_NOT_ON_THIS_SERVER = "GitHub can't be connected this way on this server. Ask whoever runs it."


def _get_entity_id(db: Session, workspace_id) -> str:
    """Resolve the Composio entity_id for a workspace, or raise 424."""
    from uuid import UUID
    ws_uuid = UUID(str(workspace_id)) if not isinstance(workspace_id, UUID) else workspace_id
    manager = EntityManager(db)
    entity = manager.get_entity_by_workspace(ws_uuid)
    if not entity or not entity.get("composio_entity_id"):
        raise HTTPException(status_code=424, detail=_GITHUB_NOT_CONNECTED_MSG)
    return entity["composio_entity_id"]


def _account_of(repos: List[Dict[str, Any]]) -> Optional[str]:
    """The GitHub name a GitHub App is installed for: it only sees that account's repositories."""
    return next((str(one["full_name"]).split("/", 1)[0] for one in repos if "/" in str(one.get("full_name") or "")), None)


def _is_github_not_connected(error_msg: str) -> bool:
    """Detect Composio's ConnectedAccountNotFound error for GitHub."""
    if not error_msg:
        return False
    lowered = error_msg.lower()
    return (
        "connectedaccountnotfound" in lowered
        or "no connected account found" in lowered
        or "no active connection exists for toolkit 'github'" in lowered
    )


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class CloneRequest(BaseModel):
    repo_url: str = Field(..., description="Git clone URL (HTTPS)")
    branch: Optional[str] = Field(None, description="Branch to clone (default: repo default)")

    @field_validator("repo_url")
    @classmethod
    def validate_repo_url(cls, v: str) -> str:
        parsed = urlparse(v)
        if parsed.scheme != "https":
            raise ValueError("Only HTTPS clone URLs are allowed")
        if parsed.hostname not in _ALLOWED_CLONE_HOSTS:
            raise ValueError(f"Host not allowed: {parsed.hostname}")
        if parsed.username or parsed.password:
            raise ValueError("Clone URL must not contain embedded credentials")
        return v

    @field_validator("branch")
    @classmethod
    def validate_branch(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        v = v.strip()
        if not v:
            return None
        if ".." in v or "@{" in v or not _BRANCH_RE.match(v):
            raise ValueError("Invalid branch name")
        return v


# ---------------------------------------------------------------------------
# GET /api/workspaces/{workspace_id}/github/repos
# ---------------------------------------------------------------------------
@router.get("/repos")
async def list_github_repos(
    workspace_id: str,
    page: int = Query(1, ge=1),
    per_page: int = Query(30, ge=1, le=100),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """List GitHub repos: prefers Plane 1 github_app connection, falls back to Composio iff allowed."""
    if str(ctx.workspace_id) != workspace_id:
        raise HTTPException(status_code=403, detail="Workspace access denied")

    from core.composio.gate import composio_allowed
    from services import native_github

    native = await asyncio.to_thread(native_github.find_workspace_github_app, db, ctx.workspace_id)
    if native is not None:
        cred, fields = native
        try:
            repos = await native_github.list_installation_repos(
                db, cred, fields, workspace_id=ctx.workspace_id, page=page, per_page=per_page,
            )
            return {"repos": repos, "page": page, "per_page": per_page, "source": "github_app", "account": _account_of(repos)}
        except Exception as exc:  # noqa: BLE001 - any failure of the call is one answer to the person
            logger.warning("GitHub App repositories of workspace %s could not be listed: %s", ctx.workspace_id, exc)
            raise HTTPException(status_code=502, detail=_CANNOT_LIST) from exc

    if not composio_allowed():
        raise HTTPException(status_code=424, detail=_GITHUB_NOT_CONNECTED_MSG)

    try:
        from core.composio.client import get_composio_client
    except ImportError as err:
        raise HTTPException(status_code=501, detail=_NOT_ON_THIS_SERVER) from err

    client = get_composio_client()
    entity_id = _get_entity_id(db, ctx.workspace_id)

    result = await asyncio.to_thread(
        client.execute_action,
        action="GITHUB_LIST_REPOSITORIES_FOR_THE_AUTHENTICATED_USER",
        params={"per_page": per_page, "page": page},
        entity_id=entity_id,
    )

    if isinstance(result, dict) and not result.get("success", result.get("successful", True)):
        error_msg = result.get("error", "Failed to list GitHub repos")
        if _is_github_not_connected(str(error_msg)):
            raise HTTPException(status_code=424, detail=_GITHUB_NOT_CONNECTED_MSG)
        logger.warning("GitHub repositories of workspace %s could not be listed: %s", ctx.workspace_id, error_msg)
        raise HTTPException(status_code=502, detail=_CANNOT_LIST)

    # Extract repo list from Composio response
    # Structure: result.data.data.repositories (list)
    raw_data = result.get("data", {}) if isinstance(result, dict) else result

    repos_raw = []
    if isinstance(raw_data, dict):
        inner = raw_data.get("data", raw_data)
        if isinstance(inner, dict):
            # Composio wraps GitHub response: inner["repositories"] is the list
            repos_raw = inner.get("repositories", inner.get("items", inner.get("data", [])))
        elif isinstance(inner, list):
            repos_raw = inner
    elif isinstance(raw_data, list):
        repos_raw = raw_data

    if not isinstance(repos_raw, list):
        repos_raw = []

    repos = []
    for repo in repos_raw:
        if not isinstance(repo, dict):
            continue
        repos.append({
            "name": repo.get("name", ""),
            "full_name": repo.get("full_name", ""),
            "url": repo.get("clone_url") or repo.get("html_url", ""),
            "description": repo.get("description") or "",
            "default_branch": repo.get("default_branch", "main"),
            "private": repo.get("private", False),
            "language": repo.get("language"),
            "updated_at": repo.get("updated_at"),
        })

    # Whose sign-in it is does not come with the list, which also has the repositories of others that the person can see.
    return {"repos": repos, "page": page, "per_page": per_page, "account": None}


# ---------------------------------------------------------------------------
# POST /api/workspaces/{workspace_id}/github/clone
# ---------------------------------------------------------------------------
@router.post("/clone", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
@records("workspace:repository_cloned", "workspace", id="workspace_id", attempts=True)
async def clone_github_repo(
    workspace_id: str,
    body: CloneRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Clone a GitHub repo into the workspace via task submission.

    Attempts to retrieve the GitHub OAuth token from Composio to
    authenticate the clone (required for private repos). Falls back
    to unauthenticated HTTPS clone for public repos.
    """
    if str(ctx.workspace_id) != workspace_id:
        raise HTTPException(status_code=403, detail="Workspace access denied")

    from core.task_runner import get_task_runner

    runner = get_task_runner()
    if runner.backend_name != "queued":
        raise HTTPException(
            status_code=400,
            detail="Repo cloning requires TASK_RUNNER_BACKEND=queued. "
                   f"Current backend: {runner.backend_name}",
        )

    # Prefer Plane 1 github_app single-repo contents:read token; fall back to Composio iff allowed
    clone_url = body.repo_url
    try:
        from core.composio.gate import composio_allowed
        from services import native_github

        token = None
        allowed_host = "github.com"
        native = await asyncio.to_thread(native_github.find_workspace_github_app, db, ctx.workspace_id)
        if native is not None:
            cred, fields = native
            allowed_host = native_github.expected_git_host(fields.get("api_base_url"))
            token = await native_github.mint_read_only_clone_token(
                db, cred, fields, repo_url=body.repo_url, workspace_id=ctx.workspace_id,
            )
        elif composio_allowed():
            from core.composio.client import get_composio_client
            client = get_composio_client()
            entity_id = _get_entity_id(db, ctx.workspace_id)
            token = await asyncio.to_thread(
                client.get_app_access_token, entity_id, "GITHUB"
            )
        if token:
            injected = native_github.inject_clone_token(clone_url, token, allowed_host=allowed_host)
            if injected != clone_url:
                clone_url = injected
                logger.info("Injected GitHub token for authenticated clone")
    except Exception as e:
        logger.warning("Could not retrieve GitHub token (public clone only): %s", e)

    task_id = str(uuid4())
    now = datetime.now(timezone.utc)

    # Build a git_clone step
    step = {
        "action": "git_clone",
        "repo": clone_url,
        "description": f"Clone {body.repo_url}",
    }
    if body.branch:
        step["branch"] = body.branch

    payload = {
        "task_id": task_id,
        "task_type": "background_job",
        "workspace_id": workspace_id,
        "agent_id": None,
        "priority": "normal",
        "timeout_seconds": 300,
        "steps": [step],
        "created_at": now.isoformat(),
    }

    # Insert DB record first (before enqueue) for atomicity
    from sqlalchemy import text
    db.execute(text("""
        INSERT INTO task_executions (
            id, workspace_id, task_type, status, priority,
            runner_backend, configuration, submitted_at
        ) VALUES (
            :id, :workspace_id, :task_type, :status, :priority,
            :runner_backend, :configuration, :submitted_at
        )
    """), {
        "id": task_id,
        "workspace_id": workspace_id,
        "task_type": "background_job",
        "status": "queued",
        "priority": "normal",
        "runner_backend": "queued",
        "configuration": json.dumps({"steps": [step]}),
        "submitted_at": now,
    })
    db.commit()

    # Enqueue to Redis (after DB commit succeeds).
    # QueuedTaskRunner exposes an async client as `_aredis` — use it directly.
    redis = runner._aredis
    try:
        status_key = f"workspace:task:{task_id}:status"
        await redis.hset(status_key, mapping={
            "status": "queued",
            "workspace_id": workspace_id,
            "submitted_at": now.isoformat(),
            "priority": "normal",
            "task_type": "background_job",
        })
        await redis.expire(status_key, 7200)

        ws_active_key = f"workspace:ws:{workspace_id}:active_tasks"
        await redis.sadd(ws_active_key, task_id)

        await redis.lpush("workspace:tasks:normal", json.dumps(payload))
    except Exception as enqueue_err:
        # Redis enqueue failed after DB commit — mark DB row as failed
        logger.error("Redis enqueue failed for task %s: %s", task_id[:8], enqueue_err)
        db.execute(text(
            "UPDATE task_executions SET status = 'failed', error_message = :err WHERE id = :id"
        ), {"id": task_id, "err": f"Enqueue failed: {enqueue_err}"})
        db.commit()
        raise HTTPException(status_code=503, detail="Failed to enqueue task to worker") from enqueue_err

    logger.info(
        "Clone task %s submitted (workspace=%s, repo=%s)",
        task_id[:8], workspace_id[:8], body.repo_url,
    )

    # PRD-192 S6: the `events_url` field went with the deleted tasks router —
    # no consumer read it (the widget polls the workspace-files surface with
    # the task_id; grep-proven).
    return {
        "task_id": task_id,
        "status": "queued",
    }
