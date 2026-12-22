"""A workspace's agent submitted to the Marketplace: one function for ``POST /api/marketplace/submit`` and for
``platform_submit_marketplace_agent``.

``submit_agent`` copies one of the workspace's own agents (``owner_type`` 'workspace') into a Marketplace listing
of no workspace: its persona, configuration (without the submitter's own values: the workspace's module grants,
PRD-297 section 5.1, a session runtime's folder, partner packs and MCP servers; ``api.marketplace_submitted_config``),
model settings and tags, its skills and its app assignments. The listing waits for a platform admin's review, unless
the person it is submitted for is trusted (``trusted``: at least ``TRUSTED_AFTER`` of their listings approved),
when it is published at once. A submission made for no person (a server key's, an agent's own run) is never
trusted, and the listing names no creator.

The caller decides who the submission is made for: the REST route resolves its signed-in person, the action passes
the person the executor says the call is made for.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.models.core import Agent

logger = logging.getLogger(__name__)

WORKSPACE_OWNER, MARKETPLACE_OWNER = "workspace", "marketplace"
TRUSTED_AFTER = 5  # approved listings that make a person's next submission publish at once
FIRST_VERSION = "1.0.0"

_ASSIGNED_APPS = text('''
    SELECT tool_id, enabled FROM agent_tool_assignments
    WHERE agent_id = :workspace_agent_id
''')
_ASSIGN_APP = text('''
    INSERT INTO agent_tool_assignments (agent_id, tool_id, enabled, created_at, updated_at)
    VALUES (:agent_id, :tool_id, :enabled, NOW(), NOW())
''')


class AgentNotInWorkspace(LookupError):
    """The agent named is not one of the workspace's own."""


def workspace_agent(db: Session, workspace_id: Any, agent_id: Any) -> Optional[Agent]:
    """The workspace's own agent ``agent_id`` names; None for another workspace's, the Marketplace's or a
    module's row."""
    return db.query(Agent).filter(
        Agent.id == agent_id,
        Agent.workspace_id == workspace_id,
        Agent.owner_type == WORKSPACE_OWNER,
    ).first()


def trusted(db: Session, user_id: Optional[int]) -> bool:
    """Whether the person ``user_id`` names has at least ``TRUSTED_AFTER`` approved Marketplace listings; never
    for no person."""
    if not user_id:
        return False
    approved = db.query(Agent).filter(
        Agent.original_creator_id == user_id,
        Agent.owner_type == MARKETPLACE_OWNER,
        Agent.is_approved == True,  # noqa: E712 — SQLAlchemy column comparison
    ).count()
    logger.info("Marketplace submitter %s has %s approved listings", user_id, approved)
    return approved >= TRUSTED_AFTER


def _listing_of(workspace_agent_row: Agent, submitter_user_id: Optional[int], is_trusted: bool,
                category: Optional[str], icon: Optional[str]) -> Agent:
    """The Marketplace listing copied from the workspace's agent (the submitter's own configuration values left
    out)."""
    from api.marketplace_submitted_config import marketplace_configuration

    source = workspace_agent_row
    return Agent(
        name=source.name, description=source.description, agent_type=source.agent_type,
        configuration=marketplace_configuration(source.configuration), model_config=source.model_config,
        tags=source.tags, status=source.status,
        owner_type=MARKETPLACE_OWNER, owner_id=MARKETPLACE_OWNER, workspace_id=None,
        original_creator_id=submitter_user_id, cloned_from_id=source.id,
        is_approved=is_trusted, marketplace_category=category or source.agent_type, marketplace_icon=icon,
        version=FIRST_VERSION,
    )


def _copy_links(db: Session, source: Agent, listing: Agent) -> None:
    """The workspace agent's skills and app assignments, given to the listing."""
    if source.skills:
        listing.skills = source.skills
    assignments = db.execute(_ASSIGNED_APPS, {"workspace_agent_id": source.id}).fetchall()
    if assignments:
        logger.info("Copying %s app assignments to marketplace agent", len(assignments))
    for tool_id, enabled in assignments:
        db.execute(_ASSIGN_APP, {"agent_id": listing.id, "tool_id": tool_id, "enabled": enabled})


def submit_agent(db: Session, workspace_id: Any, agent_id: Any, *, submitter_user_id: Optional[int],
                 category: Optional[str] = None, icon: Optional[str] = None) -> Dict[str, Any]:
    """Copy the workspace's own agent ``agent_id`` into a Marketplace listing, committed:
    ``{"item_id", "auto_approved"}``. Raises ``AgentNotInWorkspace`` when the agent is not the workspace's own."""
    source = workspace_agent(db, workspace_id, agent_id)
    if source is None:
        raise AgentNotInWorkspace(agent_id)
    is_trusted = trusted(db, submitter_user_id)
    listing = _listing_of(source, submitter_user_id, is_trusted, category, icon)
    db.add(listing)
    db.flush()
    _copy_links(db, source, listing)
    db.commit()
    logger.info("Marketplace agent created - ID: %s, Name: %s, Approved: %s", listing.id, listing.name,
                listing.is_approved)
    return {"item_id": listing.id, "auto_approved": is_trusted}


__all__ = ["AgentNotInWorkspace", "FIRST_VERSION", "TRUSTED_AFTER", "submit_agent", "trusted", "workspace_agent"]
