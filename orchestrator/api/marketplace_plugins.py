"""
Public Marketplace Plugin API Endpoints (PRD-42: US-010)
========================================================

Provides REST APIs for browsing approved marketplace plugins:
- List approved + active plugins with filters (category, search, tags, sort)
- Get full plugin details including manifest from S3
- Get full plugin content (skills, commands) from S3
- List plugin categories
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import asc, desc, or_
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from services.marketplace_plugin_reads import plugin_categories, plugin_detail, plugin_files

logger = logging.getLogger(__name__)


def _is_admin(ctx: RequestContext) -> bool:
    """Check if current user has admin role."""
    # PRD-174 F043: shared admin check — super_admin ⊇ admin when the plane is on.
    from core.auth.roles import caller_is_admin
    return caller_is_admin(ctx.user)

router = APIRouter(prefix="/api/marketplace/plugins", tags=["Marketplace Plugins"])


# ===================================================================
# Pydantic Response Models
# ===================================================================

class CategoryOut(BaseModel):
    id: str
    slug: str
    name: str
    description: Optional[str] = None
    icon: Optional[str] = None
    sort_order: int = 0
    parent_id: Optional[str] = None

    class Config:
        from_attributes = True


class PluginSummaryOut(BaseModel):
    id: str
    slug: str
    name: str
    version: str
    description: Optional[str] = None
    category_id: Optional[str] = None
    category_name: Optional[str] = None
    tags: Optional[List[str]] = None
    skills_count: int = 0
    commands_count: int = 0
    agents_count: int = 0
    hooks_count: int = 0
    token_estimate: int = 0
    enable_count: int = 0
    is_featured: bool = False
    security_status: Optional[str] = None
    original_author: Optional[str] = None
    license: Optional[str] = None
    created_at: Optional[str] = None

    class Config:
        from_attributes = True


class PluginContentItem(BaseModel):
    """A skill, command, or agent inside a plugin."""
    name: str
    description: Optional[str] = None


class PluginDetailOut(BaseModel):
    id: str
    slug: str
    name: str
    version: str
    description: Optional[str] = None
    long_description: Optional[str] = None
    category_id: Optional[str] = None
    category_name: Optional[str] = None
    tags: Optional[List[str]] = None
    skills_count: int = 0
    commands_count: int = 0
    agents_count: int = 0
    hooks_count: int = 0
    token_estimate: int = 0
    recommended_models: Optional[List[str]] = None
    enable_count: int = 0
    is_featured: bool = False
    is_active: bool = True
    approval_status: Optional[str] = None
    security_status: Optional[str] = None
    source_type: Optional[str] = None
    source_url: Optional[str] = None
    original_author: Optional[str] = None
    license: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    manifest: Optional[Dict[str, Any]] = None
    # Enriched content lists extracted from manifest
    skills: List[PluginContentItem] = Field(default_factory=list)
    commands: List[PluginContentItem] = Field(default_factory=list)
    agents: List[PluginContentItem] = Field(default_factory=list)

    class Config:
        from_attributes = True


class PluginContentOut(BaseModel):
    plugin_id: str
    slug: str
    version: str
    files: Dict[str, str] = Field(default_factory=dict, description="Map of file path to content")


# ===================================================================
# Helpers
# ===================================================================

def _list_plugins_apply_filters(
    db: Session, query, category: Optional[str], search: Optional[str], tags: Optional[List[str]], sort: str
):
    """Apply the category, search, tags filters and the sort order to the plugin query."""
    from core.models.marketplace_plugins import MarketplacePlugin, PluginCategory

    # Category filter (by slug) — return empty set if category not found
    if category:
        cat = db.query(PluginCategory).filter(
            PluginCategory.slug == category,
        ).first()
        if cat:
            query = query.filter(MarketplacePlugin.category_id == cat.id)
        else:
            # Unknown category → return nothing rather than ignoring the filter
            query = query.filter(MarketplacePlugin.id == None)

    # Search filter
    if search:
        search_term = f"%{search}%"
        query = query.filter(
            or_(
                MarketplacePlugin.name.ilike(search_term),
                MarketplacePlugin.description.ilike(search_term),
                MarketplacePlugin.slug.ilike(search_term),
            )
        )

    # Tags filter
    if tags:
        for tag in tags:
            query = query.filter(MarketplacePlugin.tags.any(tag))

    # Sorting
    if sort == "popular":
        query = query.order_by(desc(MarketplacePlugin.enable_count))
    elif sort == "newest":
        query = query.order_by(desc(MarketplacePlugin.created_at))
    elif sort == "name":
        query = query.order_by(asc(MarketplacePlugin.name))
    else:
        query = query.order_by(desc(MarketplacePlugin.enable_count))
    return query.order_by(asc(MarketplacePlugin.id))  # PRD-315 3.8: equal rows keep one order, so no page repeats one


def _list_plugins_items(db: Session, plugins: list) -> list:
    """Summary rows for the page of plugins, with their category names."""
    from core.models.marketplace_plugins import PluginCategory

    items = []
    for p in plugins:
        cat_name = None
        if p.category_id:
            cat = db.query(PluginCategory).filter(
                PluginCategory.id == p.category_id,
            ).first()
            if cat:
                cat_name = cat.name

        items.append(PluginSummaryOut(
            id=str(p.id),
            slug=p.slug,
            name=p.name,
            version=p.version,
            description=p.description,
            category_id=str(p.category_id) if p.category_id else None,
            category_name=cat_name,
            tags=p.tags or [],
            skills_count=p.skills_count or 0,
            commands_count=p.commands_count or 0,
            agents_count=p.agents_count or 0,
            hooks_count=p.hooks_count or 0,
            token_estimate=p.token_estimate or 0,
            enable_count=p.enable_count or 0,
            is_featured=p.is_featured or False,
            security_status=p.security_status,
            original_author=p.original_author,
            license=p.license,
            created_at=p.created_at.isoformat() if p.created_at else None,
        ))
    return items


# ===================================================================
# Endpoints
# ===================================================================

@router.get("", response_model=None)
def list_plugins(
    category: Optional[str] = Query(None, description="Filter by category slug"),
    search: Optional[str] = Query(None, description="Search plugin name/description"),
    tags: Optional[List[str]] = Query(None, description="Filter by tags"),
    sort: str = Query("popular", description="Sort: popular, newest, name"),
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """List approved and active marketplace plugins with optional filters."""
    try:
        from core.models.marketplace_plugins import MarketplacePlugin

        query = db.query(MarketplacePlugin).filter(
            MarketplacePlugin.approval_status == "approved",
            MarketplacePlugin.is_active == True,
        )

        query = _list_plugins_apply_filters(db, query, category, search, tags, sort)

        total = query.count()
        offset = (page - 1) * limit
        plugins = query.offset(offset).limit(limit).all()

        # Build response with category names
        items = _list_plugins_items(db, plugins)

        return {
            "items": [item.model_dump() for item in items],
            "total": total,
            "page": page,
            "limit": limit,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error listing marketplace plugins: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/categories", response_model=List[CategoryOut])
def list_categories(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """List all plugin categories."""
    try:
        return [CategoryOut(**category) for category in plugin_categories(db)]

    except Exception as e:
        logger.error("Error listing categories: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/{plugin_id}", response_model=PluginDetailOut)
async def get_plugin_detail(
    plugin_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Get full plugin details including contents manifest from S3."""
    try:
        from core.models.marketplace_plugins import MarketplacePlugin

        # Admins can view any plugin (pending, blocked, deactivated) for review.
        # Regular users only see approved, active plugins, as the content route does.
        query = db.query(MarketplacePlugin).filter(MarketplacePlugin.id == plugin_id)
        if not _is_admin(ctx):
            query = query.filter(MarketplacePlugin.approval_status == "approved",
                                 MarketplacePlugin.is_active.is_(True))
        plugin = query.first()

        if not plugin:
            raise HTTPException(status_code=404, detail="Plugin not found")

        return PluginDetailOut(**await plugin_detail(db, plugin))

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error fetching plugin %s: %s", plugin_id, e)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/{plugin_id}/content", response_model=PluginContentOut)
async def get_plugin_content(
    plugin_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Get full plugin content (skills text, commands text) loaded from S3.

    Used by AgentFactory to build the full agent context at runtime.
    """
    try:
        from core.models.marketplace_plugins import MarketplacePlugin

        plugin = db.query(MarketplacePlugin).filter(
            MarketplacePlugin.id == plugin_id,
            MarketplacePlugin.approval_status == "approved",
            MarketplacePlugin.is_active == True,
        ).first()

        if not plugin:
            raise HTTPException(status_code=404, detail="Plugin not found")

        read = await plugin_files(plugin)
        return PluginContentOut(
            plugin_id=str(plugin.id),
            slug=plugin.slug,
            version=plugin.version,
            files=read["files"],
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error fetching plugin content %s: %s", plugin_id, e)
        raise HTTPException(status_code=500, detail="Internal server error")
