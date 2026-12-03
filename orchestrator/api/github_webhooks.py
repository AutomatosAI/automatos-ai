"""
GitHub Webhook Integration
===========================

Handles GitHub webhooks for automated workflow triggers.
Specifically designed for PR review workflows.
"""

import hashlib
import hmac
import logging
from typing import Optional
from fastapi import APIRouter, Request, HTTPException, Header, Depends, BackgroundTasks
from sqlalchemy.orm import Session

from config import config
from core.database.database import get_db

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/github", tags=["github"])


def verify_github_signature(payload: bytes, signature: str, secret: str) -> bool:
    """Verify GitHub webhook signature"""
    if not signature or not signature.startswith('sha256='):
        return False
    
    expected_signature = 'sha256=' + hmac.new(
        secret.encode('utf-8'),
        payload,
        hashlib.sha256
    ).hexdigest()
    
    return hmac.compare_digest(signature.encode('utf-8'), expected_signature.encode('utf-8'))


def require_github_signature(body: bytes, signature: Optional[str]) -> None:
    """Accept a GitHub delivery only when ``GITHUB_WEBHOOK_SECRET`` is configured and ``signature``
    (``X-Hub-Signature-256``) is the body's HMAC under it.

    No secret configured: 500 "Webhook secret not configured". No signature: 401 "Missing
    signature". A signature that does not match: 401 "Invalid signature".
    """
    webhook_secret = config.GITHUB_WEBHOOK_SECRET or ""
    if not webhook_secret:
        logger.error("GITHUB_WEBHOOK_SECRET not configured — rejecting webhook")
        raise HTTPException(status_code=500, detail="Webhook secret not configured")
    if not signature:
        logger.warning("Missing GitHub webhook signature header")
        raise HTTPException(status_code=401, detail="Missing signature")
    if not verify_github_signature(body, signature, webhook_secret):
        logger.warning("Invalid GitHub webhook signature")
        raise HTTPException(status_code=401, detail="Invalid signature")


@router.post("/webhook")
async def github_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    x_github_event: Optional[str] = Header(None),
    x_hub_signature_256: Optional[str] = Header(None),
    db: Session = Depends(get_db)
):
    """
    GitHub webhook endpoint for PR events
    
    Configure in GitHub:
    1. Go to repo Settings → Webhooks → Add webhook
    2. Payload URL: {API_URL}/api/github/webhook (replace {API_URL} with your API server URL)
    3. Content type: application/json
    4. Secret: (set GITHUB_WEBHOOK_SECRET env var)
    5. Events: Pull requests
    """
    
    # Get raw body for signature verification
    body = await request.body()
    payload = await request.json()

    require_github_signature(body, x_hub_signature_256)

    logger.info(f"📥 GitHub webhook: {x_github_event}")
    
    # Handle pull request events
    if x_github_event == "pull_request":
        action = payload.get("action")
        pr = payload.get("pull_request", {})
        repo = payload.get("repository", {})
        
        # Trigger on PR opened or synchronized (new commits)
        if action in ["opened", "synchronize", "reopened"]:
            pr_number = pr.get("number")
            pr_title = pr.get("title")
            pr_url = pr.get("html_url")
            pr_branch = pr.get("head", {}).get("ref")
            base_branch = pr.get("base", {}).get("ref")
            repo_name = repo.get("full_name")
            repo_url = repo.get("clone_url")
            
            logger.info(f"🔍 PR #{pr_number} {action}: {pr_title}")
            
            # Find the PR Review workflow by name - scoped to configured workspace
            from core.models import Workflow
            pr_workflow_name = config.GITHUB_PR_WORKFLOW_NAME or "PR Code Review"
            webhook_workspace_id = config.GITHUB_WEBHOOK_WORKSPACE_ID
            query = db.query(Workflow).filter(Workflow.name == pr_workflow_name)
            if webhook_workspace_id:
                query = query.filter(Workflow.workspace_id == webhook_workspace_id)
            pr_workflow = query.first()
            
            if not pr_workflow:
                logger.warning("PR Code Review workflow not found - creating from template")
                # Could auto-create here, but better to require manual setup
                return {
                    "status": "no_workflow",
                    "message": "PR Code Review workflow not found. Please create it first.",
                    "pr": pr_number
                }
            
            # Trigger workflow with PR context
            execution_data = {
                "workflow_id": pr_workflow.id,
                "options": {
                    "priority": "high"
                },
                "context": {
                    "pr_number": pr_number,
                    "pr_title": pr_title,
                    "pr_url": pr_url,
                    "pr_branch": pr_branch,
                    "base_branch": base_branch,
                    "repo_name": repo_name,
                    "repo_url": repo_url,
                    "action": action,
                    "triggered_by": "github_webhook"
                }
            }
            
            # PRD-172 F006 / PRD-125: the legacy workflow-execute path this
            # webhook called was a disabled no-op stub reached via a broken
            # argument list — it never actually ran a PR review. That dead
            # trigger was removed with the legacy execute routes. Migrating the
            # PR-review trigger onto the mission system is execution-spine work
            # (out of this tenancy-closure PRD's scope). Acknowledge the webhook
            # honestly instead of pretending to have started a run.
            logger.info(
                "PR #%s matched workflow %r, but legacy workflow execution is "
                "disabled (PRD-125). PR-review auto-trigger awaits mission "
                "migration.", pr_number, pr_workflow.name,
            )
            return {
                "status": "workflow_execution_disabled",
                "message": (
                    "Legacy workflow execution is disabled (PRD-125). "
                    "PR-review auto-trigger will move to the mission system."
                ),
                "pr": pr_number,
                "workflow": pr_workflow.name,
            }
    
    # Health check / ping event
    elif x_github_event == "ping":
        return {
            "status": "success",
            "message": "GitHub webhook configured successfully",
            "zen": payload.get("zen")
        }
    
    # Unsupported event
    return {
        "status": "ignored",
        "event": x_github_event,
        "message": "Event not configured for automation"
    }


@router.get("/health")
async def github_integration_health():
    """Liveness of the GitHub integration's routes."""
    return {"status": "healthy"}

