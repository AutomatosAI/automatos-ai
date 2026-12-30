"""PRD-326 Wave 1 (US-101 / IDEA-076): Human-authenticated Shopify Custom App connect route.

Allows a signed-in workspace admin (``require_a_person`` + ``workspace:manage``)
to connect a single-store Shopify Custom App Admin API token directly to their
own workspace (``ctx.workspace_id`` — never trusting a caller-supplied workspace ID),
encrypting the token at rest via ``core.credentials.encryption`` (F058) and
emitting a signed ``PRD-313`` audit event (``shopify.custom_app.connected``).
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from core.auth.a_person import require_a_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.credentials.encryption import get_encryption_service
from core.database.database import get_db
from core.models.workspaces import Workspace
from core.workspaces.audit import AuditService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/shopify", tags=["Shopify Integration"])

_SHOP_DOMAIN_RE = re.compile(r"^[a-z0-9][a-z0-9-]*\.myshopify\.com$")
HUMAN = Depends(require_a_person)
MANAGER = Depends(require_workspace_permission("workspace:manage"))


class ShopifyCustomAppConnectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shop_domain: str = Field(..., min_length=15, max_length=200)
    access_token: str = Field(..., min_length=8, max_length=512)


def _normalize_shop_domain(raw: str) -> str:
    cleaned = str(raw or "").strip().lower()
    if not _SHOP_DOMAIN_RE.match(cleaned):
        raise HTTPException(
            status_code=400,
            detail="shop_domain must match '<store>.myshopify.com' (lowercase letters, digits, hyphens).",
        )
    return cleaned


def _heal_shopify_site(db: Session, workspace: Workspace) -> bool:
    """Ensure a ``type=shopify`` Site row exists for the workspace (mirrors ``api/shopify.py``)."""
    try:
        from services.sites import ensure_shopify_site_for_workspace

        ensure_shopify_site_for_workspace(db, workspace)
        return True
    except Exception as exc:  # noqa: BLE001 — never fail custom-app credential save on site heal
        logger.warning("ensure_shopify_site_for_workspace failed for workspace %s: %s", workspace.id, exc)
        return False


@router.post("/custom-app-connect", dependencies=[HUMAN, MANAGER])
def connect_shopify_custom_app(
    body: ShopifyCustomAppConnectRequest,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Save a single-store Shopify Custom App token to the caller's workspace and link its Shopify Site."""
    domain = _normalize_shop_domain(body.shop_domain)
    token = body.access_token.strip()
    if not token:
        raise HTTPException(status_code=400, detail="access_token must not be empty.")
    workspace = db.query(Workspace).filter(Workspace.id == ctx.workspace_id).first()
    if workspace is None:
        raise HTTPException(status_code=404, detail="Workspace not found.")

    settings = dict(workspace.settings or {})
    settings["shopify_domain"] = domain
    settings["shopify_access_token"] = get_encryption_service().encrypt(token)
    workspace.settings = settings
    flag_modified(workspace, "settings")

    AuditService(db).add(
        ctx.workspace_id,
        person,
        "shopify.custom_app.connected",
        resource_type="workspace",
        resource_id=str(workspace.id),
        resource_name=workspace.name,
        details={"shop_domain": domain, "mode": "custom_app"},
    )
    db.commit()
    site_linked = _heal_shopify_site(db, workspace)
    logger.info("Saved Shopify Custom App credentials for workspace %s (%s)", ctx.workspace_id, domain)
    return {"status": "credentials_saved", "shop_domain": domain, "site_linked": site_linked}
