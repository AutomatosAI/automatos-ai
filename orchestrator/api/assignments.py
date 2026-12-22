"""
Assignments API
===============

Read-only endpoints for the Assignments page (Cluster 1 Part A).
"""

import logging
from typing import Dict, Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from core.database.database import get_db
from core.auth.hybrid import get_request_context_hybrid
from core.auth.dependencies import RequestContext

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/assignments", tags=["assignments"])


@router.get("/recommended")
def get_recommended(
    limit: int = Query(12, ge=1, le=24),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Marketplace discovery feed for the Assignments page.

    Returns approved marketplace playbooks the workspace has NOT yet installed,
    ranked by featured > install_count > recency. Excludes anything already
    cloned into this workspace (via cloned_from_id).
    """
    from services.marketplace_playbook_listings import feed_item, listed_playbooks

    items = [feed_item(listing.row) for listing in listed_playbooks(db, ctx.workspace_id, limit=limit)]

    return {
        "items": items,
        "workspace_count": 0,
        "marketplace_count": len(items),
    }
