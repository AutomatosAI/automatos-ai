"""
Marketplace API Endpoints

Provides REST APIs for the Community Marketplace feature including:
- Browsing and filtering marketplace items
- Installing items to user workspace
- Submitting items for approval
- Checking for updates
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal, Optional
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from services.agent_quota import AGENT_LIMIT_STATUS, AgentLimitReached
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy import desc, text
from sqlalchemy.exc import SQLAlchemyError

from core.auth.clerk_person import clerk_person_query
from core.auth.dependencies import RequestContext
from core.auth.workspace_permission import require_workspace_permission
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import Agent, Skill, User as UserModel, WorkflowTemplate as WorkflowRecipe
from api.agent_session_tools import with_session_tool_gaps  # PRD-256 F430
from services import marketplace_items
from services.marketplace_submit import AgentNotInWorkspace, submit_agent

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/marketplace", tags=["Marketplace"])


# ===================================================================
# Helpers
# ===================================================================

def is_admin(ctx: RequestContext) -> bool:
    """Check whether the current user has admin privileges."""
    if not ctx.user:
        return False
    # PRD-174 F043: shared admin check — super_admin ⊇ admin when the plane is on.
    from core.auth.roles import caller_is_admin
    return caller_is_admin(ctx.user)


def assert_admin(ctx: RequestContext) -> None:
    """Raise 403 if the current user is not an admin."""
    if not is_admin(ctx):
        raise HTTPException(status_code=403, detail="Admin access required")


# Marketplace items come from two tables with separate id sequences, so an id
# alone is ambiguous: every /items/{item_id} route takes the item's type too.
# The wire value for a playbook is 'recipe' — the same value list_items emits.
MarketplaceItemType = Literal["agent", "recipe"]
_ITEM_LABELS = {"agent": "Agent", "recipe": "Playbook"}
_ITEM_TYPE_QUERY = Query(..., description="The item's type, as list_items returns it: agent or recipe")


def _find_marketplace_item(db: Session, item_type: str, item_id: int, approved_only: bool = False):
    """The marketplace agent or playbook with this id (``services.marketplace_items.find_item``), or a 404."""
    item = marketplace_items.find_item(db, item_type, item_id, approved_only=approved_only)
    if not item:
        raise HTTPException(status_code=404, detail="Marketplace item not found")
    return item


# ===================================================================
# Pydantic Models
# ===================================================================

class MarketplaceItemOut(BaseModel):
    id: int
    type: str  # 'agent', 'recipe', 'skill', 'llm', 'tool'
    name: str
    description: str
    creator_name: Optional[str] = None  # a display name, never an email address
    icon: Optional[str] = None
    category: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    install_count: int = 0
    is_featured: bool = False
    is_approved: bool = True
    version: str = "1.0.0"
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime

    # Recipe-specific fields
    owner_type: Optional[str] = None
    steps: Optional[List[Dict[str, Any]]] = Field(default_factory=list)
    inputs: Optional[Dict[str, Any]] = None
    outputs: Optional[Dict[str, Any]] = None
    execution_config: Optional[Dict[str, Any]] = None
    schedule_config: Optional[Dict[str, Any]] = None

    class Config:
        from_attributes = True


class MarketplaceItemDetail(MarketplaceItemOut):
    """Extended model with dependency information"""
    dependencies: Dict[str, Any] = Field(default_factory=dict)
    # For recipes: required_agent_id, required_tools
    # For agents: assigned_tools, assigned_skills


class InstallRequest(BaseModel):
    item_id: int


class InstallResponse(BaseModel):
    success: bool
    message: str
    cloned_items: List[Dict[str, Any]] = Field(default_factory=list)
    installed_dependencies: List[Dict[str, Any]] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class SubmitRequest(BaseModel):
    item_type: str
    name: Optional[str] = None  # Optional - will use agent's name if not provided
    description: Optional[str] = None  # Optional - will use agent's description if not provided
    category: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class UpdateInfo(BaseModel):
    item_id: int
    item_name: str
    item_type: str
    current_version: str
    latest_version: str
    changelog: str


# ===================================================================
# GET /api/marketplace/items
# ===================================================================

@router.get("/items", response_model=List[MarketplaceItemOut])
def list_items(
    type: Optional[str] = Query(None, description="Filter by type: agent, recipe, skill, llm, tool"),
    category: Optional[str] = Query(None, description="Filter by category"),
    search: Optional[str] = Query(None, description="Search by name or description"),
    featured: Optional[bool] = Query(None, description="Filter featured items only"),
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    List marketplace items with filtering.
    Returns only approved items from agents and recipes tables.
    When fetching both types (type=None), pagination is applied globally.
    """
    try:
        items = marketplace_items.list_items(
            db, include_unapproved=is_admin(ctx), item_type=type, category=category, search=search,
            featured=featured, limit=limit, offset=offset)
        return [MarketplaceItemOut(**item) for item in items]

    except Exception as exc:
        logger.exception("Error listing marketplace items")
        raise HTTPException(status_code=500, detail="Internal server error") from exc


# ===================================================================
# GET /api/marketplace/items/count
# ===================================================================
# Declared before /items/{item_id}, as /items/pending below is.

class MarketplaceCountOut(BaseModel):
    total: int
    installs: int


@router.get("/items/count", response_model=MarketplaceCountOut)
def count_items(
    type: Optional[str] = Query(None, description="Filter by type: agent, recipe"),
    category: Optional[str] = Query(None, description="Filter by category"),
    search: Optional[str] = Query(None, description="Search by name or description"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, int]:
    """How many items the list above holds in all for the same filters, and their installs (PRD-315 3.8)."""
    return marketplace_items.listing_totals(
        db, include_unapproved=is_admin(ctx), item_type=type, category=category, search=search)


# ===================================================================
# GET /api/marketplace/items/pending (Admin only)
# ===================================================================
# Declared before /items/{item_id}: routes match in declaration order, so
# after it "pending" is parsed as an item id and the request is rejected.

@router.get("/items/pending")
def get_pending_items(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Get all pending marketplace items awaiting approval. Admin only.
    """
    assert_admin(ctx)
    try:
        # Query agents where owner_type='marketplace' and is_approved=false
        pending_agents = db.query(Agent).filter(
            Agent.owner_type == 'marketplace',
            Agent.is_approved == False
        ).order_by(desc(Agent.created_at)).all()

        items = []
        for agent in pending_agents:
            # Get creator info if available
            creator_name = None
            if agent.original_creator_id:
                creator = db.query(UserModel).filter(UserModel.id == agent.original_creator_id).first()
                if creator:
                    creator_name = creator.name or creator.email

            items.append({
                "id": agent.id,
                "name": agent.name,
                "description": agent.description,
                "type": "agent",
                "category": agent.marketplace_category or agent.agent_type,
                "icon": agent.marketplace_icon or "🤖",
                "creator": creator_name,
                "created_at": agent.created_at.isoformat() if agent.created_at else None,
                "version": agent.version
            })

        logger.info(f"Found {len(items)} pending marketplace items")

        return {
            "items": items,
            "total": len(items)
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error fetching pending items")
        raise HTTPException(status_code=500, detail="Internal server error") from exc


# ===================================================================
# GET /api/marketplace/items/:id
# ===================================================================

@router.get("/items/{item_id}", response_model=MarketplaceItemDetail)
def get_item(
    item_id: int,
    type: MarketplaceItemType = _ITEM_TYPE_QUERY,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Get detailed information about a marketplace item (agent or playbook)
    including dependencies.
    """
    try:
        item = _find_marketplace_item(db, type, item_id, approved_only=True)
        detail = MarketplaceItemDetail(**marketplace_items.item_detail(db, type, item))
        if type == "agent":
            return with_session_tool_gaps(detail, item)  # F430: a CLI copy's gaps
        return detail

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error fetching marketplace %s %s: %s", type, item_id, e, exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


# ===================================================================
# POST /api/marketplace/items/:id/install
# ===================================================================

def _approved_marketplace_agent(db: Session, item_id: int) -> Optional[Agent]:
    """The approved marketplace agent with this id, or None."""
    return db.query(Agent).filter(
        Agent.id == item_id,
        Agent.owner_type == 'marketplace',
        Agent.is_approved == True
    ).first()


def _installing_user_id(db: Session, ctx: RequestContext) -> Optional[int]:
    """The installer's users.id: the row their Clerk ID names, else the row with their email."""
    user_id_int = None
    if ctx.user.id:
        user = clerk_person_query(db, UserModel, ctx.user.id).first()
        if not user and ctx.user.email:
            user = db.query(UserModel).filter(UserModel.email == ctx.user.email).first()
        if user:
            user_id_int = user.id
    return user_id_int


def _record_agent_install(db: Session, marketplace_agent: Agent, cloned_agent: Agent,
                          user_id_int: Optional[int]) -> None:
    """One marketplace_installs row, in a savepoint; a failure is logged and the install goes on.

    ``item_id`` is required, so it is set to the marketplace agent's id.
    """
    install_query = text("""
        INSERT INTO marketplace_installs (item_id, user_id, marketplace_agent_id, cloned_agent_id, version, installed_at)
        VALUES (:item_id, :user_id, :marketplace_agent_id, :cloned_agent_id, :version, NOW())
        ON CONFLICT DO NOTHING
    """)

    try:
        with db.begin_nested():
            db.execute(install_query, {
                "item_id": marketplace_agent.id,
                "user_id": user_id_int,
                "marketplace_agent_id": marketplace_agent.id,
                "cloned_agent_id": cloned_agent.id,
                "version": marketplace_agent.version
            })
    except SQLAlchemyError as e:
        logger.warning(f"Could not record agent install in marketplace_installs: {e}")


async def _clone_and_record_agent(
    db: Session,
    ctx: RequestContext,
    marketplace_agent: Agent,
) -> InstallResponse:
    """Clone an approved marketplace agent, cascade deps, record install, and commit."""
    user_id_int = _installing_user_id(db, ctx)

    from modules.tools.discovery.cascade_installer import (
        clone_agent_to_workspace, cascade_agent_dependencies, install_message,
    )

    cloned_agent, agent_name = clone_agent_to_workspace(
        db, ctx.workspace_id, marketplace_agent, user_id_int,
    )
    cascade_result = await cascade_agent_dependencies(
        db, ctx.workspace_id, marketplace_agent, cloned_agent,
    )
    marketplace_agent.install_count = (marketplace_agent.install_count or 0) + 1
    _record_agent_install(db, marketplace_agent, cloned_agent, user_id_int)
    db.commit()

    return InstallResponse(
        success=True,
        message=install_message(marketplace_agent.name, cascade_result),
        cloned_items=[{"type": "agent", "name": agent_name, "id": cloned_agent.id}],
        installed_dependencies=list(cascade_result.installed_dependencies),
        warnings=list(cascade_result.warnings),
    )


@router.post("/items/{item_id}/install", response_model=InstallResponse, dependencies=[Depends(require_workspace_permission("agents:create"))])
async def install_item(
    item_id: int,
    request: Request,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Clone a marketplace agent to user's workspace.
    Automatically copies skills and increments install count.
    """
    try:
        # Get the marketplace agent
        marketplace_agent = _approved_marketplace_agent(db, item_id)

        if not marketplace_agent:
            raise HTTPException(status_code=404, detail="Marketplace item not found")

        from services.marketplace_bundles.review_tokens import require_cloud_disclosure_review

        require_cloud_disclosure_review(db, request=request, ctx=ctx, kind="agent", key=item_id)

        return await _clone_and_record_agent(db, ctx, marketplace_agent)

    except HTTPException:
        raise
    except AgentLimitReached as full:  # F200: the plan's limit, before anything is created
        db.rollback()
        raise HTTPException(status_code=full.refusal.get("http_status", AGENT_LIMIT_STATUS),
                            detail=full.refusal["message"])
    except Exception as e:
        logger.error(f"Error installing marketplace item {item_id}: {str(e)}")
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


# ===================================================================
# GET /api/marketplace/featured
# ===================================================================

@router.get("/featured", response_model=List[MarketplaceItemOut])
def get_featured(
    limit: int = Query(8, ge=1, le=20),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Get featured marketplace items for homepage.
    """
    try:
        items = marketplace_items.list_items(db, include_unapproved=False, item_type="agent", featured=True,
                                             limit=limit, offset=0)
        return [MarketplaceItemOut(**item) for item in items]

    except Exception as exc:
        logger.exception("Error fetching featured items")
        raise HTTPException(status_code=500, detail="Internal server error") from exc


# ===================================================================
# GET /api/marketplace/updates
# ===================================================================

@router.get("/updates", response_model=List[UpdateInfo])
def check_updates(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Check for updates to installed marketplace items.
    Returns items where installed version < latest version.
    """
    try:
        # Look up database user ID from Clerk user ID
        user_id_int = None
        if ctx.user.id:
            user = clerk_person_query(db, UserModel, ctx.user.id).first()
            if not user and ctx.user.email:
                user = db.query(UserModel).filter(UserModel.email == ctx.user.email).first()
            if user:
                user_id_int = user.id

        # Query marketplace_installs joined with agents table
        query = text("""
            SELECT
                marketplace_agent.id,
                marketplace_agent.name,
                mins.version as installed_version,
                marketplace_agent.version as latest_version
            FROM marketplace_installs mins
            JOIN agents marketplace_agent ON mins.marketplace_agent_id = marketplace_agent.id
            WHERE mins.user_id = :user_id
            AND mins.version != marketplace_agent.version
            AND marketplace_agent.owner_type = 'marketplace'
            ORDER BY marketplace_agent.updated_at DESC
        """)

        result = db.execute(query, {"user_id": user_id_int})

        updates = []
        for row in result:
            updates.append(UpdateInfo(
                item_id=row[0],
                item_name=row[1],
                item_type='agent',
                current_version=row[2],
                latest_version=row[3],
                changelog="No changelog available"
            ))

        return updates

    except Exception as e:
        logger.error(f"Error checking for updates: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")


# ===================================================================
# POST /api/marketplace/submit
# ===================================================================

@router.post("/submit", status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_workspace_permission("agents:create"))])
def submit_item(
    request: SubmitRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Submit a workspace agent to the marketplace for approval.
    Trusted users (5+ approved items) auto-publish; others go to approval queue.
    """
    try:
        # Validate that item_type is agent and get agent_id from metadata
        if request.item_type != 'agent':
            raise HTTPException(status_code=400, detail="Currently only agents can be submitted to marketplace")

        agent_id = request.metadata.get('agent_id')
        if not agent_id:
            raise HTTPException(status_code=400, detail="agent_id required in metadata")

        submitted = submit_agent(db, ctx.workspace_id, agent_id, submitter_user_id=_installing_user_id(db, ctx),
                                 category=request.category, icon=request.metadata.get('icon'))
        is_trusted = submitted["auto_approved"]
        message = "Agent published to marketplace successfully" if is_trusted else "Agent submitted for marketplace approval"

        return {
            "success": True,
            "message": message,
            "item_id": submitted["item_id"],
            "auto_approved": is_trusted
        }

    except AgentNotInWorkspace:
        raise HTTPException(status_code=404, detail="Agent not found in workspace") from None
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error submitting marketplace item: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


# ===================================================================
# POST /api/marketplace/items/:id/approve (Admin only)
# ===================================================================

@router.post("/items/{item_id}/approve")
def approve_marketplace_item(
    item_id: int,
    type: MarketplaceItemType = _ITEM_TYPE_QUERY,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Approve a pending marketplace agent or playbook. Admin only.
    """
    assert_admin(ctx)
    try:
        item = _find_marketplace_item(db, type, item_id)
        item.is_approved = True
        db.commit()

        logger.info("Marketplace %s approved - ID: %s, Name: %s", type, item.id, item.name)
        return {
            "success": True,
            "message": f"{_ITEM_LABELS[type]} '{item.name}' approved and published to marketplace",
            "item_id": item.id,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error approving marketplace %s %s: %s", type, item_id, e, exc_info=True)
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


# ===================================================================
# POST /api/marketplace/items/:id/toggle-featured (Admin only)
# ===================================================================

@router.post("/items/{item_id}/toggle-featured")
def toggle_featured(
    item_id: int,
    type: MarketplaceItemType = _ITEM_TYPE_QUERY,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Toggle the is_featured flag on a marketplace agent or playbook. Admin only.
    """
    assert_admin(ctx)
    try:
        item = _find_marketplace_item(db, type, item_id)
        item.is_featured = not item.is_featured
        db.commit()
        logger.info("Toggled featured for marketplace %s %s → %s", type, item_id, item.is_featured)
        return {"success": True, "is_featured": item.is_featured, "item_id": item_id}

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error toggling featured for %s %s: %s", type, item_id, e, exc_info=True)
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


# ===================================================================
# DELETE /api/marketplace/items/:id (Admin only)
# ===================================================================

@router.delete("/items/{item_id}")
def delete_marketplace_item(
    item_id: int,
    type: MarketplaceItemType = _ITEM_TYPE_QUERY,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Delete a marketplace agent or playbook. Admin only.
    """
    assert_admin(ctx)
    try:
        item = _find_marketplace_item(db, type, item_id)
        name = item.name
        db.delete(item)
        db.commit()

        logger.info("Marketplace %s deleted - ID: %s, Name: %s", type, item_id, name)
        return {
            "success": True,
            "message": f"{_ITEM_LABELS[type]} '{name}' removed from marketplace",
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error deleting marketplace %s %s: %s", type, item_id, e, exc_info=True)
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


# ===================================================================
# PRD-230 — Marketplace Packages (curated per-vertical bundles)
# ===================================================================
#
# A package is a curated bundle of EXISTING marketplace artifacts (agents,
# tools, skills, plugins, playbooks, LLMs) with matching metadata + a setup
# manifest (D4 — data, not code). These read/install routes back the marketplace
# Packages tab (US-007). Install reuses the US-006 tool handler so the invariant
# holds identically on the UI path: D1/D2/D3 (full closure, workspace-owned),
# D6 (one package during onboarding), and D9 (over-quota = the honest plan
# conversation, never a partial install). One install code path, not a parallel
# mechanism (§8 trap).


class PackageMemberOut(BaseModel):
    type: str  # agent | tool | skill | plugin | playbook | llm
    ref: Optional[str] = None
    name: Optional[str] = None
    description: Optional[str] = None


class PackageOut(BaseModel):
    id: str
    slug: str
    name: str
    description: Optional[str] = None
    vertical_tags: List[str] = Field(default_factory=list)
    matching: Dict[str, Any] = Field(default_factory=dict)
    members: List[Dict[str, Any]] = Field(default_factory=list)
    setup_manifest: Dict[str, Any] = Field(default_factory=dict)
    showcase: bool = False


@router.get("/packages", response_model=List[PackageOut])
def list_marketplace_packages(
    showcase: Optional[bool] = Query(None, description="Filter to showcased packages only"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """List marketplace packages, showcased first then by name.

    Each package carries full detail (members + setup_manifest) so the Packages
    tab's detail popup renders without a second fetch. All tiers see all packages
    (D9) — plan gating is a UI chip, never a filter. The one exception is a feature
    that is switched off: the Socials package is left out while Socials is off for
    the workspace (PRD-251B US-B106), and back on the next request once it is on.
    """
    from services.marketplace_packages import list_packages, list_showcased, packages_in_tab_order, visible_packages

    try:
        packages = list_showcased(db) if showcase else list_packages(db)
        packages = packages_in_tab_order(visible_packages(db, ctx.workspace_id, packages))
        return [p.to_dict() for p in packages]
    except Exception as e:
        logger.error(f"Error listing marketplace packages: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/packages/{slug}", response_model=PackageOut)
def get_marketplace_package(
    slug: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Fetch a single package by slug (deep-link / refresh support for the popup).

    The Socials package is not found while Socials is off for the workspace (PRD-251B
    US-B106): a deep link shows no more than the list does.
    """
    from services.marketplace_packages import get_by_slug, visible_packages

    package = get_by_slug(db, slug)
    if package is None or not visible_packages(db, ctx.workspace_id, [package]):
        raise HTTPException(status_code=404, detail="Package not found")
    return package.to_dict()


@router.post(
    "/packages/{slug}/install",
    dependencies=[Depends(require_workspace_permission("agents:create"))],
)
async def install_marketplace_package(
    slug: str,
    request: Request,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Install a package's full dependency closure into the workspace (US-005),
    via the US-006 tool handler so D6/D9 and the returned manifest are byte-for-byte
    the chat path. Returns the manifest on success, or the honest over-quota /
    onboarding-restriction payload — the CTA renders whatever comes back."""
    from modules.tools.discovery.handlers_packages import install_package_tool
    from services.marketplace_bundles.review_tokens import (
        record_cloud_install_audit,
        verify_cloud_disclosure_review,
    )

    try:
        digest = verify_cloud_disclosure_review(db, request=request, ctx=ctx, kind="package", key=slug)
        result = await install_package_tool(db, ctx.workspace_id, {"slug": slug})
        if digest is not None and isinstance(result, dict) and result.get("success") is True:
            record_cloud_install_audit(db, request=request, ctx=ctx, kind="package", key=slug, digest=digest)
            db.commit()
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error installing package {slug}: {str(e)}")
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")
