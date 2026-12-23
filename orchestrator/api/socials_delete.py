"""
Delete a post (3 Oct 2026, Gerard: "I need to be able to add channels, edit a post ... delete")
================================================================================================

``DELETE /api/socials/posts/{post_id}``: the post is gone, with its channel rows (they
cascade). Owners and admins only (``documents:delete``): it cannot be undone.

The rule is ``services/socials_post_delete.py``, which ``platform_delete_social_post`` runs too:

* Refused (409) while it renders or publishes, and once any of it is live on a channel
  (published, partly published, or a channel row with a published time or a remote id):
  what went out keeps its record.
* A scheduled post's publish job goes with it; a plan's post skips its slot and frees its
  idea; the files the post made leave Deliverables.

This router has no prefix and no gate of its own: ``api/socials.py`` includes it in the
Socials router, whose ``require_socials_enabled`` answers 404 unless both switches are on.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services import socials_post_delete

router = APIRouter()

CAN_DELETE = Depends(require_workspace_permission("documents:delete"))


def _posts_api() -> Any:
    """``api/socials.py``: it includes this module, so it is imported when a request runs."""
    from api import socials

    return socials


@router.delete("/posts/{post_id}", status_code=204, dependencies=[CAN_DELETE])
def delete_social_post(
    post_id: UUID,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Response:
    """Delete the post (the module docstring): 204; 404 outside the caller's workspace;
    409 while it renders or publishes, or once it went out. A plain ``def`` (F105)."""
    post = _posts_api()._load(db, ctx, post_id)
    refusal = socials_post_delete.refusal(db, post)
    if refusal:
        raise HTTPException(status_code=409, detail=refusal)
    socials_post_delete.delete_post(db, ctx.workspace_id, post)
    return Response(status_code=204)
