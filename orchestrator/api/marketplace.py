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

from fastapi import APIRouter, Depends, HTTPException, Query, status
from services.agent_quota import AGENT_LIMIT_STATUS, AgentLimitReached
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy import and_, or_, func, desc, text
from sqlalchemy.exc import SQLAlchemyError

from core.auth.clerk_person import clerk_person_query
from core.auth.dependencies import RequestContext
from core.auth.workspace_permission import require_workspace_permission
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import Agent, Skill, User as UserModel, WorkflowTemplate as WorkflowRecipe
from api.agent_session_tools import with_session_tool_gaps  # PRD-256 F430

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
_ITEM_MODELS = {"agent": Agent, "recipe": WorkflowRecipe}
_ITEM_LABELS = {"agent": "Agent", "recipe": "Playbook"}
_ITEM_TYPE_QUERY = Query(..., description="The item's type, as list_items returns it: agent or recipe")


def _find_marketplace_item(db: Session, item_type: str, item_id: int, approved_only: bool = False):
    """The marketplace agent or playbook with this id, or a 404."""
    model = _ITEM_MODELS[item_type]
    query = db.query(model).filter(model.id == item_id, model.owner_type == 'marketplace')
    if approved_only:
        query = query.filter(model.is_approved == True)  # noqa: E712 — SQLAlchemy column comparison
    item = query.first()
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
    creator_name: str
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

def _list_items_agent_out(db, agent):
    """Build the marketplace card for one agent."""
    # Get creator name
    creator_name = agent.created_by or "Unknown"
    if agent.original_creator_id:
        creator = db.query(UserModel).filter(UserModel.id == agent.original_creator_id).first()
        if creator:
            creator_name = creator.name or creator.email or f"User {creator.id}"

    # Get tool names and icons for the card
    tool_names = []
    tool_icons = []
    tool_assignments = db.execute(text('''
        SELECT ata.tool_id, cac.logo_url
        FROM agent_tool_assignments ata
        LEFT JOIN composio_apps_cache cac
            ON LOWER(cac.app_slug) = LOWER(ata.tool_id)
            OR LOWER(cac.app_name) = LOWER(ata.tool_id)
        WHERE ata.agent_id = :agent_id AND ata.enabled = true
        LIMIT 3
    '''), {"agent_id": agent.id}).fetchall()

    for tool_id, logo_url in tool_assignments:
        tool_names.append(tool_id.upper())
        if logo_url:
            tool_icons.append(logo_url)

    return MarketplaceItemOut(
        id=agent.id,
        type='agent',
        name=agent.name,
        description=agent.description or '',
        creator_name=creator_name,
        icon=agent.marketplace_icon,
        category=agent.marketplace_category,
        tags=agent.tags or [],
        install_count=agent.install_count,
        is_featured=agent.is_featured,
        is_approved=agent.is_approved,
        version=agent.version,
        metadata={
            'agent_type': agent.agent_type,
            'configuration': agent.configuration,
            'model_config': agent.model_config,
            'tool_names': tool_names,
            'tool_icons': tool_icons
        },
        created_at=agent.created_at,
        updated_at=agent.updated_at
    )


def _list_items_recipe_out(db, recipe):
    """Build the marketplace card for one recipe."""
    # Get creator name
    creator_name = "Unknown"
    if recipe.original_creator_id:
        creator = db.query(UserModel).filter(UserModel.id == recipe.original_creator_id).first()
        if creator:
            creator_name = creator.email or f"User {creator.id}"

    return MarketplaceItemOut(
        id=recipe.id,
        type='recipe',
        name=recipe.name,
        description=recipe.description or '',
        creator_name=creator_name,
        icon=recipe.marketplace_icon,
        category=recipe.marketplace_category,
        tags=recipe.tags or [],
        install_count=recipe.install_count,
        is_featured=recipe.is_featured,
        is_approved=recipe.is_approved,
        version=recipe.version,
        owner_type=recipe.owner_type,
        steps=recipe.steps or [],
        inputs=recipe.inputs,
        outputs=recipe.outputs,
        execution_config=recipe.execution_config,
        schedule_config=recipe.schedule_config,
        metadata={
            'required_tools': recipe.required_tools or [],
            'recommended_agents': recipe.recommended_agents or [],
            'quality_score': recipe.quality_score
        },
        created_at=recipe.created_at,
        updated_at=recipe.updated_at
    )


def _list_items_agents(db, user_is_admin, category, search, featured, single_type, limit, offset):
    """Marketplace agents matching the filters (paginated when a single type)."""
    # Build query for marketplace agents
    agent_query = db.query(Agent).filter(Agent.owner_type == 'marketplace')

    if not user_is_admin:
        agent_query = agent_query.filter(Agent.is_approved == True)

    # Apply filters
    if category:
        agent_query = agent_query.filter(Agent.marketplace_category == category)

    if search:
        agent_query = agent_query.filter(or_(
            Agent.name.ilike(f'%{search}%'),
            Agent.description.ilike(f'%{search}%')
        ))

    if featured is not None:
        agent_query = agent_query.filter(Agent.is_featured == featured)

    # Order by install count
    agent_query = agent_query.order_by(desc(Agent.install_count), desc(Agent.created_at))

    # Apply per-query pagination only when fetching a single type
    if single_type:
        agent_query = agent_query.limit(limit).offset(offset)

    agents = agent_query.all()
    return agents


def _list_items_recipes(db, user_is_admin, category, search, featured, single_type, limit, offset):
    """Marketplace recipes matching the filters (paginated when a single type)."""
    recipe_query = db.query(WorkflowRecipe).filter(WorkflowRecipe.owner_type == 'marketplace')

    if not user_is_admin:
        recipe_query = recipe_query.filter(WorkflowRecipe.is_approved == True)

    # Apply filters
    if category:
        recipe_query = recipe_query.filter(WorkflowRecipe.marketplace_category == category)

    if search:
        recipe_query = recipe_query.filter(or_(
            WorkflowRecipe.name.ilike(f'%{search}%'),
            WorkflowRecipe.description.ilike(f'%{search}%')
        ))

    if featured is not None:
        recipe_query = recipe_query.filter(WorkflowRecipe.is_featured == featured)

    # Order by install count
    recipe_query = recipe_query.order_by(desc(WorkflowRecipe.install_count), desc(WorkflowRecipe.created_at))

    # Apply per-query pagination only when fetching a single type
    if single_type:
        recipe_query = recipe_query.limit(limit).offset(offset)

    recipes = recipe_query.all()
    return recipes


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
        user_is_admin = is_admin(ctx)

        items = []

        # Filter by type if specified, otherwise get both
        include_agents = type is None or type == 'agent'
        include_recipes = type is None or type == 'recipe'

        # When querying a single type, apply limit/offset per query.
        # When querying both types, fetch all matching rows and apply global pagination.
        single_type = type is not None

        # Query agents
        if include_agents:
            agents = _list_items_agents(db, user_is_admin, category, search, featured, single_type, limit, offset)
            # Convert agents to response format
            for agent in agents:
                items.append(_list_items_agent_out(db, agent))
        # Query recipes
        if include_recipes:
            recipes = _list_items_recipes(db, user_is_admin, category, search, featured, single_type, limit, offset)
            # Convert recipes to response format
            for recipe in recipes:
                items.append(_list_items_recipe_out(db, recipe))
        # Sort combined items by install_count, then apply global pagination when fetching both types
        items.sort(key=lambda x: (x.install_count, x.created_at), reverse=True)

        if not single_type:
            items = items[offset:offset + limit]

        return items

    except Exception as e:
        logger.error(f"Error listing marketplace items: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")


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
        if type == "agent":
            return with_session_tool_gaps(_build_agent_detail(item, db), item)  # F430: a CLI copy's gaps
        return _build_recipe_detail(item, db)

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error fetching marketplace %s %s: %s", type, item_id, e, exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


def _build_agent_detail(agent: Agent, db: Session) -> MarketplaceItemDetail:
    """Build a MarketplaceItemDetail from an Agent model."""
    # Get creator name
    creator_name = agent.created_by or "Unknown"
    if agent.original_creator_id:
        creator = db.query(UserModel).filter(UserModel.id == agent.original_creator_id).first()
        if creator:
            creator_name = creator.name or creator.email or f"User {creator.id}"

    # Build dependencies info
    dependencies: Dict[str, Any] = {}
    if agent.skills:
        dependencies['skills'] = [{'id': s.id, 'name': s.name} for s in agent.skills]

    # Get skills with full details for metadata
    skills_data = []
    if agent.skills:
        for skill in agent.skills:
            skills_data.append({
                'id': skill.id,
                'name': skill.name,
                'description': skill.description,
                'category': skill.category,
                'skill_type': skill.skill_type
            })

    # Get tools data from agent_tool_assignments table with Composio details
    tool_names = []
    tool_icons = []
    tool_descriptions = []

    tool_assignments = db.execute(text('''
        SELECT ata.tool_id, cac.logo_url, cac.description, cac.display_name
        FROM agent_tool_assignments ata
        LEFT JOIN composio_apps_cache cac
            ON LOWER(cac.app_slug) = LOWER(ata.tool_id)
            OR LOWER(cac.app_name) = LOWER(ata.tool_id)
        WHERE ata.agent_id = :agent_id AND ata.enabled = true
    '''), {"agent_id": agent.id}).fetchall()

    if tool_assignments:
        for tool_id, logo_url, description, display_name in tool_assignments:
            tool_names.append((display_name or tool_id).upper())
            if logo_url:
                tool_icons.append(logo_url)
            if description:
                tool_descriptions.append(description)

    return MarketplaceItemDetail(
        id=agent.id,
        type='agent',
        name=agent.name,
        description=agent.description or '',
        creator_name=creator_name,
        icon=agent.marketplace_icon,
        category=agent.marketplace_category,
        tags=agent.tags or [],
        install_count=agent.install_count,
        is_featured=agent.is_featured,
        version=agent.version,
        metadata={
            'agent_type': agent.agent_type,
            'configuration': agent.configuration,
            'model_config': agent.model_config,
            'skills': skills_data,
            'tool_names': tool_names,
            'tool_icons': tool_icons,
            'tool_descriptions': tool_descriptions
        },
        created_at=agent.created_at,
        updated_at=agent.updated_at,
        dependencies=dependencies
    )


def _build_recipe_detail(recipe: WorkflowRecipe, db: Session) -> MarketplaceItemDetail:
    """Build a MarketplaceItemDetail from a WorkflowRecipe model."""
    # Get creator name
    creator_name = "Unknown"
    if recipe.original_creator_id:
        creator = db.query(UserModel).filter(UserModel.id == recipe.original_creator_id).first()
        if creator:
            creator_name = creator.email or f"User {creator.id}"

    return MarketplaceItemDetail(
        id=recipe.id,
        type='recipe',
        name=recipe.name,
        description=recipe.description or '',
        creator_name=creator_name,
        icon=recipe.marketplace_icon,
        category=recipe.marketplace_category,
        tags=recipe.tags or [],
        install_count=recipe.install_count,
        is_featured=recipe.is_featured,
        version=recipe.version or '1.0',
        metadata={
            'required_tools': recipe.required_tools or [],
            'recommended_agents': recipe.recommended_agents or [],
        },
        created_at=recipe.created_at,
        updated_at=recipe.updated_at,
        dependencies={}
    )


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


@router.post("/items/{item_id}/install", response_model=InstallResponse, dependencies=[Depends(require_workspace_permission("agents:create"))])
async def install_item(
    item_id: int,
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

        cloned_items = []
        installed_dependencies = []
        warnings = []

        # Look up database user ID from Clerk user ID
        user_id_int = _installing_user_id(db, ctx)

        # Clone agent to workspace using shared helper
        from modules.tools.discovery.cascade_installer import (
            clone_agent_to_workspace, cascade_agent_dependencies, install_message,
        )

        cloned_agent, agent_name = clone_agent_to_workspace(
            db, ctx.workspace_id, marketplace_agent, user_id_int,
        )

        cloned_items.append({
            "type": "agent",
            "name": agent_name,
            "id": cloned_agent.id
        })

        # Cascade dependencies: the model it was given, skills, tools, OAuth warnings
        cascade_result = await cascade_agent_dependencies(
            db, ctx.workspace_id, marketplace_agent, cloned_agent,
        )
        installed_dependencies.extend(cascade_result.installed_dependencies)
        warnings.extend(cascade_result.warnings)

        # Increment marketplace agent install count
        marketplace_agent.install_count = (marketplace_agent.install_count or 0) + 1

        # Record installation in marketplace_installs using a savepoint so
        # failures don't roll back the main agent install.
        _record_agent_install(db, marketplace_agent, cloned_agent, user_id_int)

        db.commit()

        return InstallResponse(
            success=True,
            message=install_message(marketplace_agent.name, cascade_result),
            cloned_items=cloned_items,
            installed_dependencies=installed_dependencies,
            warnings=warnings
        )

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
        # Query featured marketplace agents
        agents = db.query(Agent).filter(
            Agent.owner_type == 'marketplace',
            Agent.is_approved == True,
            Agent.is_featured == True
        ).order_by(desc(Agent.install_count), desc(Agent.created_at)).limit(limit).all()

        items = []
        for agent in agents:
            # Get creator name
            creator_name = "Unknown"
            if agent.original_creator_id:
                creator = db.query(UserModel).filter(UserModel.id == agent.original_creator_id).first()
                if creator:
                    creator_name = creator.email or f"User {creator.id}"

            items.append(MarketplaceItemOut(
                id=agent.id,
                type='agent',
                name=agent.name,
                description=agent.description or '',
                creator_name=creator_name,
                icon=agent.marketplace_icon,
                category=agent.marketplace_category,
                tags=agent.tags or [],
                install_count=agent.install_count,
                is_featured=agent.is_featured,
                version=agent.version,
                metadata={
                    'agent_type': agent.agent_type,
                    'configuration': agent.configuration,
                    'model_config': agent.model_config
                },
                created_at=agent.created_at,
                updated_at=agent.updated_at
            ))

        return items

    except Exception as e:
        logger.error(f"Error fetching featured items: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")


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

def _submit_item_trust(db, ctx):
    """Resolve the submitting DB user and whether they are trusted (5+ approved items)."""
    # Look up database user ID from Clerk user ID
    user = None
    user_id_int = None
    if ctx.user.id:
        user = clerk_person_query(db, UserModel, ctx.user.id).first()
        if user:
            user_id_int = user.id
        # Fallback: try email lookup
        elif ctx.user.email:
            user = db.query(UserModel).filter(UserModel.email == ctx.user.email).first()
            if user:
                user_id_int = user.id

    # Check if user is trusted (5+ approved marketplace items)
    approved_count = db.query(Agent).filter(
        Agent.original_creator_id == user_id_int,
        Agent.owner_type == 'marketplace',
        Agent.is_approved == True
    ).count() if user_id_int else 0

    is_trusted = approved_count >= 5

    logger.info(f"User approval status - User ID: {user_id_int}, Approved count: {approved_count}, Is trusted: {is_trusted}")
    return user_id_int, is_trusted


def _submit_item_clone(db, request, workspace_agent, user_id_int, is_trusted):
    """Create the marketplace clone of the workspace agent."""
    from services.module_host.agent_modules import without_workspace_modules

    # Clone to marketplace (strip workspace-specific module grants, PRD-297 §5.1)
    marketplace_agent = Agent(
        name=workspace_agent.name,
        description=workspace_agent.description,
        agent_type=workspace_agent.agent_type,
        configuration=without_workspace_modules(workspace_agent.configuration),
        model_config=workspace_agent.model_config,
        tags=workspace_agent.tags,
        status=workspace_agent.status,

        # Marketplace ownership
        owner_type='marketplace',
        owner_id='marketplace',
        workspace_id=None,

        # Creator tracking
        original_creator_id=user_id_int,
        cloned_from_id=workspace_agent.id,

        # Approval
        is_approved=is_trusted,
        marketplace_category=request.category or workspace_agent.agent_type,
        marketplace_icon=request.metadata.get('icon'),
        version='1.0.0'
    )

    db.add(marketplace_agent)
    db.flush()
    return marketplace_agent


def _submit_item_copy_links(db, workspace_agent, marketplace_agent):
    """Copy skills and tool assignments onto the marketplace agent."""
    # Copy skills
    if workspace_agent.skills:
        marketplace_agent.skills = workspace_agent.skills

    # Copy tool assignments
    tool_assignments = db.execute(text('''
        SELECT tool_id, enabled FROM agent_tool_assignments
        WHERE agent_id = :workspace_agent_id
    '''), {"workspace_agent_id": workspace_agent.id}).fetchall()

    if tool_assignments:
        logger.info(f"Copying {len(tool_assignments)} tool assignments to marketplace agent")
        for tool_id, enabled in tool_assignments:
            db.execute(text('''
                INSERT INTO agent_tool_assignments (agent_id, tool_id, enabled, created_at, updated_at)
                VALUES (:agent_id, :tool_id, :enabled, NOW(), NOW())
            '''), {
                "agent_id": marketplace_agent.id,
                "tool_id": tool_id,
                "enabled": enabled
            })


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

        # Get workspace agent
        workspace_agent = db.query(Agent).filter(
            Agent.id == agent_id,
            Agent.workspace_id == ctx.workspace_id,
            Agent.owner_type == 'workspace'
        ).first()

        if not workspace_agent:
            raise HTTPException(status_code=404, detail="Agent not found in workspace")

        user_id_int, is_trusted = _submit_item_trust(db, ctx)
        marketplace_agent = _submit_item_clone(db, request, workspace_agent, user_id_int, is_trusted)
        _submit_item_copy_links(db, workspace_agent, marketplace_agent)
        db.commit()

        logger.info(f"Marketplace agent created - ID: {marketplace_agent.id}, Name: {marketplace_agent.name}, Approved: {marketplace_agent.is_approved}")

        message = "Agent published to marketplace successfully" if is_trusted else "Agent submitted for marketplace approval"

        return {
            "success": True,
            "message": message,
            "item_id": marketplace_agent.id,
            "auto_approved": is_trusted
        }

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


def _socials_package_hidden(db: Session, workspace_id: Any) -> bool:
    """PRD-251B US-B106 (B3, off means invisible): the Socials package is shown only while
    Socials is on for the workspace. The seeder is unchanged, so turning Socials on later
    needs no boot: the next request lists it."""
    from core.models.workspaces import Workspace
    from modules.socials.settings import socials_actions_hidden

    return socials_actions_hidden(db.get(Workspace, workspace_id))


def _visible_packages(db: Session, workspace_id: Any, packages: List[Any]) -> List[Any]:
    """``packages`` less the Socials package while it is hidden for the workspace."""
    from modules.socials.settings import SOCIALS_PACKAGE_SLUG

    if not _socials_package_hidden(db, workspace_id):
        return list(packages)
    return [package for package in packages if package.slug != SOCIALS_PACKAGE_SLUG]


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
    from services.marketplace_packages import list_packages, list_showcased

    try:
        packages = list_showcased(db) if showcase else list_packages(db)
        packages = _visible_packages(db, ctx.workspace_id, packages)
        # Showcased first, then name — a stable default order for the tab.
        packages = sorted(
            packages, key=lambda p: (not bool(p.showcase), (p.name or "").lower())
        )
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
    from services.marketplace_packages import get_by_slug

    package = get_by_slug(db, slug)
    if package is None or not _visible_packages(db, ctx.workspace_id, [package]):
        raise HTTPException(status_code=404, detail="Package not found")
    return package.to_dict()


@router.post(
    "/packages/{slug}/install",
    dependencies=[Depends(require_workspace_permission("agents:create"))],
)
async def install_marketplace_package(
    slug: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Install a package's full dependency closure into the workspace (US-005),
    via the US-006 tool handler so D6/D9 and the returned manifest are byte-for-byte
    the chat path. Returns the manifest on success, or the honest over-quota /
    onboarding-restriction payload — the CTA renders whatever comes back."""
    from modules.tools.discovery.handlers_packages import install_package_tool

    try:
        return await install_package_tool(db, ctx.workspace_id, {"slug": slug})
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error installing package {slug}: {str(e)}")
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")
