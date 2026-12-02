"""A provider's suggested model, set or cleared by a system admin (PRD-287 R12, US-205).

``PUT /api/models/suggested/{provider}`` makes a model of the install's catalogue that provider's suggested
model; ``DELETE`` puts the provider back on this release's suggestion: the admin's choice is unmarked and the
model the release names is marked when its row is active, else the provider has none. The answer says which
model is suggested now. A later catalogue refresh applies that same name by the same rule, so it never undoes
a clear. The suggested model is install-wide, so both are for a
system admin only (``require_system_admin``, as the catalogue refresh routes), and touch nothing of any
one workspace. The rule itself (one for each provider, an active row of the install, refused under an
install lock) is ``core.llm.suggested_models``'s.

The path sits beside ``/api/models/platform-default`` and ``/api/models/policy``, the install's other
model settings, which stay when the Marketplace routes go (PRD-287 §4.5).
"""
from __future__ import annotations

import logging
from typing import Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.super_admin import require_system_admin
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from core.llm import suggested_models as suggested

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/models/suggested", tags=["models"])

MODEL_ID_MAX_LENGTH = 255  # llm_models.model_id is VARCHAR(255)
INSTALL_WIDE = [Depends(require_workspace_permission("workspace:manage")), Depends(require_system_admin)]

# What each refusal answers.
REFUSAL_STATUS: Dict[str, int] = {
    suggested.UNKNOWN_PROVIDER: status.HTTP_404_NOT_FOUND,
    suggested.NOT_ACTIVE: status.HTTP_422_UNPROCESSABLE_ENTITY,
    suggested.LOCKED: status.HTTP_409_CONFLICT,
    suggested.CHANGED_MEANWHILE: status.HTTP_409_CONFLICT,
}


class SuggestedModelIn(BaseModel):
    """The model to suggest: its id in the provider's catalogue (``llm_models.model_id``)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    model_id: str = Field(..., min_length=1, max_length=MODEL_ID_MAX_LENGTH)


class SuggestedModelOut(BaseModel):
    """A provider's suggested model after the change; ``model_id`` is None when it has none."""

    provider: str
    model_id: Optional[str] = None
    display_name: Optional[str] = None


def _refused(exc: suggested.SuggestedModelRefused) -> HTTPException:
    return HTTPException(status_code=REFUSAL_STATUS.get(exc.reason, status.HTTP_409_CONFLICT), detail=str(exc))


def _who(ctx: RequestContext) -> str:
    user = getattr(ctx, "user", None)
    return str(getattr(user, "id", None) or "unknown")


@router.put("/{provider}", response_model=SuggestedModelOut, dependencies=INSTALL_WIDE)
def set_suggested_model(
    provider: str,
    body: SuggestedModelIn,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> SuggestedModelOut:
    """Make ``body.model_id`` the provider's suggested model; the one before is unmarked."""
    try:
        row = suggested.set_suggested(db, provider, body.model_id)
    except suggested.SuggestedModelRefused as exc:
        raise _refused(exc) from exc
    logger.info("Suggested model for %s set to %s by user %s", row.serving_provider, row.model_id, _who(ctx))
    return SuggestedModelOut(provider=row.serving_provider, model_id=row.model_id, display_name=row.display_name)


@router.delete("/{provider}", response_model=SuggestedModelOut, dependencies=INSTALL_WIDE)
def clear_suggested_model(
    provider: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> SuggestedModelOut:
    """Put the provider back on this release's suggestion; the answer is the model suggested now, or none."""
    try:
        now = suggested.clear_provider_suggested(db, provider)
    except suggested.SuggestedModelRefused as exc:
        raise _refused(exc) from exc
    slug = suggested.provider_slug(provider)
    logger.info("Suggested model for %s cleared to %s by user %s", slug, now.model_id if now else None, _who(ctx))
    if now is None:
        return SuggestedModelOut(provider=slug)
    return SuggestedModelOut(provider=slug, model_id=now.model_id, display_name=now.display_name)
