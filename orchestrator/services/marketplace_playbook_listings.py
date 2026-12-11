"""PRD-299 Wave 4 (playbooks): the Marketplace's approved Playbooks, as the Assignments feed and the browse action
read them.

``listed_playbooks`` answers the approved Marketplace Playbooks (``owner_type`` marketplace, ``is_approved``),
featured first, then by installs, then the newest; by default only those the workspace has not installed yet
(a workspace Playbook whose ``cloned_from_id`` names the listing). A listing waiting for review or rejected is
never in it, on any turn. Each listing says whether the workspace has installed it and whether it is an
Automatos Cloud item (a ``marketplace_cloud_items`` mapping points at it). Nothing is written.

``feed_item`` is one listing as ``GET /api/assignments/recommended`` has always answered it.
"""
from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Set

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from core.models.core import WorkflowTemplate

MARKETPLACE, WORKSPACE = "marketplace", "workspace"
PLAYBOOK_ITEM = "playbook"
DEFAULT_LIMIT = 12
DEFAULT_CATEGORY = "Marketplace"
LIKE_ESCAPE = "\\"


class Listing(NamedTuple):
    """One approved Marketplace Playbook, whether this workspace has installed it, and whether it is a Cloud item."""

    row: Any
    installed: bool
    from_the_cloud: bool


def _installed_ids(workspace_id: Any) -> Any:
    """The listings this workspace has installed: its own Playbooks' ``cloned_from_id``."""
    return select(WorkflowTemplate.cloned_from_id).where(
        WorkflowTemplate.owner_type == WORKSPACE,
        WorkflowTemplate.workspace_id == workspace_id,
        WorkflowTemplate.cloned_from_id.isnot(None),
    )


def _escaped(words: str) -> str:
    return words.replace(LIKE_ESCAPE, LIKE_ESCAPE * 2).replace("%", LIKE_ESCAPE + "%").replace("_", LIKE_ESCAPE + "_")


def _filtered(query: Any, workspace_id: Any, include_installed: bool, search: Optional[str],
              category: Optional[str], featured: Optional[bool]) -> Any:
    if not include_installed:
        query = query.filter(WorkflowTemplate.id.notin_(_installed_ids(workspace_id)))
    if search:
        like = f"%{_escaped(search)}%"
        query = query.filter(or_(WorkflowTemplate.name.ilike(like, escape=LIKE_ESCAPE),
                                 WorkflowTemplate.description.ilike(like, escape=LIKE_ESCAPE)))
    if category:
        query = query.filter(WorkflowTemplate.marketplace_category == category)
    if featured:
        query = query.filter(WorkflowTemplate.is_featured.is_(True))
    return query


def _cloud_ids(db: Session, ids: List[int]) -> Set[int]:
    from core.models.marketplace_cloud import MarketplaceCloudItem

    if not ids:
        return set()
    rows = (db.query(MarketplaceCloudItem.recipe_id)
            .filter(MarketplaceCloudItem.item_type == PLAYBOOK_ITEM, MarketplaceCloudItem.recipe_id.in_(ids)).all())
    return {row[0] for row in rows}


def _installed_among(db: Session, workspace_id: Any, ids: List[int]) -> Set[int]:
    if not ids:
        return set()
    rows = db.execute(_installed_ids(workspace_id).where(WorkflowTemplate.cloned_from_id.in_(ids))).all()
    return {row[0] for row in rows}


def listed_playbooks(db: Session, workspace_id: Any, *, include_installed: bool = False,
                     search: Optional[str] = None, category: Optional[str] = None,
                     featured: Optional[bool] = None, limit: int = DEFAULT_LIMIT) -> List[Listing]:
    """The approved Marketplace Playbooks (see the module), at most ``limit``."""
    query = db.query(WorkflowTemplate).filter(WorkflowTemplate.owner_type == MARKETPLACE,
                                              WorkflowTemplate.is_approved.is_(True))
    rows = (_filtered(query, workspace_id, include_installed, search, category, featured)
            .order_by(WorkflowTemplate.is_featured.desc(), WorkflowTemplate.install_count.desc(),
                      WorkflowTemplate.created_at.desc(), WorkflowTemplate.id.desc())
            .limit(limit).all())
    ids = [row.id for row in rows]
    installed = _installed_among(db, workspace_id, ids) if include_installed else set()
    cloud = _cloud_ids(db, ids)
    return [Listing(row, row.id in installed, row.id in cloud) for row in rows]


def feed_item(row: Any) -> Dict[str, Any]:
    """One listing as the Assignments feed answers it."""
    return {
        "id": row.id,
        "type": PLAYBOOK_ITEM,
        "name": row.name,
        "description": row.description or "",
        "icon": row.marketplace_icon or ((row.tags or [None])[0] if row.tags else None),
        "category": row.marketplace_category or DEFAULT_CATEGORY,
        "install_count": row.install_count or 0,
        "is_featured": bool(row.is_featured),
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "source": MARKETPLACE,
    }


__all__ = ["DEFAULT_LIMIT", "Listing", "feed_item", "listed_playbooks"]
