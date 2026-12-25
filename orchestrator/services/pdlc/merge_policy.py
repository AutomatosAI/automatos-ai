"""PRD-321 Wave 2B (D6): Workflow PR merge policy evaluator.

Workflow-initiated ``github.merge`` is allowed ONLY when ALL three gates are satisfied:
1. ``editions.current().core_pr_merge`` is True (Enterprise off unless operator sets
   ``ENTERPRISE_CORE_PR_MERGE_ENABLED=true``).
2. ``app.merge_enabled`` is True (per-app admin opt-in, default False).
3. ``app.repository`` is listed in operator allowlist ``TICKET_APPROVE_MERGES_PR_REPOS``.

Reads ``config.TICKET_APPROVE_MERGES_PR_REPOS`` directly without importing
``services.ticket_pr_merge`` (preserving the board-approval merge import boundary).
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict
from uuid import UUID

from config import config
from core import editions
from core.database.database import SessionLocal
from services.pdlc.app_check import find_pdlc_app


def _repo_is_listed(repository: str) -> bool:
    """Whether ``repository`` (``owner/repo``) is listed in ``TICKET_APPROVE_MERGES_PR_REPOS``."""
    clean = str(repository or "").strip().lower()
    if not clean:
        return False
    raw = str(getattr(config, "TICKET_APPROVE_MERGES_PR_REPOS", "") or "")
    allowed = frozenset(
        name
        for name in (part.strip().lower() for part in raw.split(","))
        if name.count("/") == 1 and all(name.split("/"))
    )
    return clean in allowed


def _evaluate_merge_policy_sync(workspace_id: UUID, app_ref: str) -> Dict[str, Any]:
    edition_allows = bool(editions.current().core_pr_merge)
    db = SessionLocal()
    try:
        app = find_pdlc_app(db, workspace_id, app_ref)
        if app is None:
            return {
                "allowed": False,
                "reason": f"PDLC app '{app_ref}' not found in this workspace.",
                "repository": "",
                "app_merge_enabled": False,
                "edition_allows": edition_allows,
                "repo_listed": False,
            }
        repository = str(app.repository or "")
        app_merge_enabled = bool(app.merge_enabled)
        app_name = str(app.name or repository)
    finally:
        db.close()

    repo_listed = _repo_is_listed(repository)
    allowed = edition_allows and app_merge_enabled and repo_listed
    if not edition_allows:
        reason = "Workflow PR merge is disabled by this edition (ENTERPRISE_CORE_PR_MERGE_ENABLED is off)."
    elif not app_merge_enabled:
        reason = f"Workflow PR merge is disabled for app '{app_name}' (merge_enabled is off)."
    elif not repo_listed:
        reason = f"Repository '{repository}' is not listed in TICKET_APPROVE_MERGES_PR_REPOS."
    else:
        reason = f"Workflow PR merge is allowed for '{repository}'."
    return {
        "allowed": allowed,
        "reason": reason,
        "repository": repository,
        "app_merge_enabled": app_merge_enabled,
        "edition_allows": edition_allows,
        "repo_listed": repo_listed,
    }


async def evaluate_merge_policy(workspace_id: UUID, app_ref: str) -> Dict[str, Any]:
    """Evaluate all three D6 workflow PR merge gates off the async event loop."""
    return await asyncio.to_thread(_evaluate_merge_policy_sync, workspace_id, app_ref)
