"""PRD-299 Wave 4 (playbooks): installing a Marketplace Playbook into a workspace, and submitting a workspace's
Playbook to the Marketplace. The routes (``POST /api/workflow-recipes/install/{recipe_id}`` and
``POST /api/workflow-recipes/submit``) and the platform actions call these, so both do the same.

- ``install_marketplace_playbook`` makes the workspace's own, editable copy of an approved listing (a name the
  workspace already uses gets ' (Copy)'), installs the Marketplace agents its steps name with it
  (``cascade_installer.cascade_recipe_dependencies``), counts the install and commits.
- ``submit_playbook`` adds a Marketplace copy of the Playbook, published at once only for a submitter whose
  earlier items the Marketplace approved five times or more, otherwise waiting for review; a name the
  Marketplace already holds is refused (``NameTaken``).

Neither copy carries the source's ``schedule_config``: its timer and its webhook address stay with the
Playbook they belong to, so an install starts with no trigger of its own and a listing shows none.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from core.models.core import WorkflowTemplate

logger = logging.getLogger(__name__)

MARKETPLACE, WORKSPACE = "marketplace", "workspace"
TRUSTED_AFTER = 5  # approved Marketplace items (agents or Playbooks) after which a submission publishes at once
DEFAULT_CATEGORY = "General"
DEFAULT_VERSION = "1.0"
COPY = "{name} (Copy)"
NAME_TAKEN = "A Marketplace Playbook named '{name}' already exists"
NOT_TRACKED = "Install tracking is not available for Playbooks yet"
INSTALLED = "{name} installed successfully"
PUBLISHED = "Playbook published to the Marketplace successfully"
FOR_REVIEW = "Playbook submitted for Marketplace approval"
RECORD_INSTALL = text("""
    INSERT INTO marketplace_installs (item_id, user_id, marketplace_recipe_id, cloned_recipe_id, version, installed_at)
    VALUES (:item_id, :user_id, :marketplace_recipe_id, :cloned_recipe_id, :version, NOW())
    ON CONFLICT DO NOTHING
""")


class NameTaken(ValueError):
    """The Marketplace already holds a Playbook by this name; its message is the route's words."""


class Submitted(NamedTuple):
    listing: Any
    published: bool
    message: str


def approved_listing(db: Session, listing_id: Any) -> Optional[Any]:
    """The approved Marketplace Playbook with this id, or None."""
    return db.query(WorkflowTemplate).filter(WorkflowTemplate.id == listing_id,
                                             WorkflowTemplate.owner_type == MARKETPLACE,
                                             WorkflowTemplate.is_approved.is_(True)).first()


def _installed_name(db: Session, workspace_id: Any, listing: Any) -> str:
    taken = db.query(WorkflowTemplate.id).filter(WorkflowTemplate.name == listing.name,
                                                 WorkflowTemplate.workspace_id == workspace_id,
                                                 WorkflowTemplate.owner_type == WORKSPACE).first() is not None
    return COPY.format(name=listing.name) if taken else listing.name


def _copied_fields(source: Any) -> Dict[str, Any]:
    """What a copy takes from its source: everything but its timer and trigger (``schedule_config``)."""
    return {"description": source.description, "template_definition": source.template_definition,
            "tags": source.tags, "steps": source.steps, "inputs": source.inputs, "outputs": source.outputs,
            "execution_config": source.execution_config, "schedule_config": None,
            "recommended_agents": source.recommended_agents, "required_tools": source.required_tools,
            "preview_image": source.preview_image, "documentation_url": source.documentation_url}


def _cloned_row(db: Session, workspace_id: Any, listing: Any, name: str, user_id: Optional[int],
                created_by: str) -> Any:
    from services.package_installer import free_template_id

    template_id = free_template_id(db, listing.template_id.replace("marketplace-", ""), workspace_id)
    cloned = WorkflowTemplate(
        template_id=template_id, name=name, version=listing.version, **_copied_fields(listing),
        owner_type=WORKSPACE, owner_id=str(workspace_id), workspace_id=workspace_id, created_by_user_id=user_id,
        cloned_from_id=listing.id, original_creator_id=listing.original_creator_id,
        is_public=True, is_featured=False, is_system=False, is_approved=True, install_count=0, use_count=0,
        created_by=created_by)
    db.add(cloned)
    db.flush()
    return cloned


def _record_install(db: Session, listing: Any, cloned: Any, user_id: Optional[int]) -> Tuple[str, ...]:
    """One marketplace_installs row, in a savepoint; when it cannot be written, the warning to show."""
    try:
        with db.begin_nested():
            db.execute(RECORD_INSTALL, {"item_id": listing.id, "user_id": user_id, "marketplace_recipe_id": listing.id,
                                        "cloned_recipe_id": cloned.id, "version": listing.version})
    except SQLAlchemyError:
        logger.warning("[playbook-marketplace] the install of listing %s was not recorded", listing.id, exc_info=True)
        return (NOT_TRACKED,)
    return ()


def _agents_made_by(db: Session, workspace_id: Any, cloned_items: List[Dict[str, Any]], made_by: str) -> None:
    """Each agent the install cloned recorded as ``made_by``'s."""
    from core.models.core import Agent

    ids = [item.get("id") for item in cloned_items if item.get("type") == "agent" and item.get("id")]
    if ids:
        (db.query(Agent).filter(Agent.workspace_id == workspace_id, Agent.id.in_(ids))
         .update({Agent.created_by: made_by}, synchronize_session=False))


async def install_marketplace_playbook(db: Session, workspace_id: Any, listing: Any, *, user_id: Optional[int],
                                       created_by: str, agents_made_by: Optional[str] = None) -> Dict[str, Any]:
    """Install the approved ``listing`` (see the module) and commit: what was cloned, the dependencies
    installed and the warnings. ``agents_made_by``, when given, is recorded as the maker of each agent cloned."""
    from modules.tools.discovery.cascade_installer import cascade_recipe_dependencies

    name = _installed_name(db, workspace_id, listing)
    cloned = _cloned_row(db, workspace_id, listing, name, user_id, created_by)
    cascade = await cascade_recipe_dependencies(db=db, workspace_id=workspace_id, marketplace_recipe=listing,
                                                cloned_recipe=cloned, user_id_int=user_id)
    cloned_items = [{"type": "recipe", "name": name, "id": cloned.id, "template_id": cloned.template_id},
                    *cascade.cloned_items]
    if agents_made_by:
        _agents_made_by(db, workspace_id, cascade.cloned_items, agents_made_by)
    listing.install_count = (listing.install_count or 0) + 1
    warnings = [*cascade.warnings, *_record_install(db, listing, cloned, user_id)]
    db.commit()
    return {"message": INSTALLED.format(name=listing.name), "cloned_items": cloned_items,
            "installed_dependencies": cascade.installed_dependencies, "warnings": warnings}


def name_taken(db: Session, name: Any) -> bool:
    """Whether the Marketplace already holds a Playbook called ``name``."""
    return db.query(WorkflowTemplate.id).filter(WorkflowTemplate.name == name,
                                                WorkflowTemplate.owner_type == MARKETPLACE).first() is not None


def approved_items(db: Session, user_id: Optional[int]) -> int:
    """How many of the person's Marketplace agents and Playbooks the Marketplace has approved (0 for no person)."""
    from core.models.core import Agent

    if not user_id:
        return 0
    agents = db.query(Agent).filter(Agent.original_creator_id == user_id, Agent.owner_type == MARKETPLACE,
                                    Agent.is_approved.is_(True)).count()
    playbooks = db.query(WorkflowTemplate).filter(WorkflowTemplate.original_creator_id == user_id,
                                                  WorkflowTemplate.owner_type == MARKETPLACE,
                                                  WorkflowTemplate.is_approved.is_(True)).count()
    return agents + playbooks


def _listing_of(playbook: Any, user_id: Optional[int], published: bool, created_by: str,
                category: Optional[str], icon: Optional[str]) -> Any:
    return WorkflowTemplate(
        template_id=f"marketplace-{playbook.template_id}-{datetime.now().timestamp()}", name=playbook.name,
        version=playbook.version or DEFAULT_VERSION, **_copied_fields(playbook),
        owner_type=MARKETPLACE, owner_id=MARKETPLACE, workspace_id=None,
        original_creator_id=user_id, created_by_user_id=user_id, cloned_from_id=playbook.id,
        is_approved=published,
        marketplace_category=category or (playbook.tags[0] if playbook.tags else DEFAULT_CATEGORY),
        marketplace_icon=icon or playbook.marketplace_icon,
        is_public=True, is_featured=False, is_system=False, install_count=0, use_count=0, created_by=created_by)


def submit_playbook(db: Session, playbook: Any, *, submitter_user_id: Optional[int], created_by: str,
                    category: Optional[str] = None, icon: Optional[str] = None) -> Submitted:
    """Submit the workspace's ``playbook`` (see the module) and commit. Raises ``NameTaken``."""
    if name_taken(db, playbook.name):
        raise NameTaken(NAME_TAKEN.format(name=playbook.name))
    approved = approved_items(db, submitter_user_id)
    published = approved >= TRUSTED_AFTER
    logger.info("[playbook-marketplace] submitter %s has %d approved items; published at once: %s",
                submitter_user_id, approved, published)
    listing = _listing_of(playbook, submitter_user_id, published, created_by, category, icon)
    db.add(listing)
    db.commit()
    db.refresh(listing)
    return Submitted(listing, published, PUBLISHED if published else FOR_REVIEW)


__all__ = ["FOR_REVIEW", "NAME_TAKEN", "NOT_TRACKED", "NameTaken", "PUBLISHED", "Submitted", "approved_items",
           "approved_listing", "install_marketplace_playbook", "name_taken", "submit_playbook"]
