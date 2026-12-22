"""PRD-299 Wave 3 (marketplace, skills): the catalogue rows a server key's call names, read the way a key may.

A key names what it installs, gives or runs by a well-formed key the handler reads the same way, never by a
loose name, and it reaches only what the Marketplace approved:

- a Marketplace plugin: by ``plugin_id`` when it is given (a well-formed id), else by ``plugin_slug``, as
  ``handlers_marketplace.install_plugin`` reads them; approved and active (``plugin_named``), or switched on
  for the workspace (``plugin_switched_on``, for giving one to an agent);
- a Marketplace listing (an agent to install): by its integer ``agent_id``, a row the Marketplace owns,
  approved and active, as the REST list gives it to a member who is no admin (``listing_named``);
- a Marketplace skill: by its integer ``skill_id``, global and active, and approved: one a plugin brought is
  approved while its plugin is approved and active; one that came with no plugin is the platform's own
  (``catalogue_skill_named``);
- a skill of the workspace's own (``own_skill_named``), by its integer ``skill_id``.

Another workspace's row, a pending or withdrawn listing and a row that is not there all read as None, so a
key is answered the same way for each. ``from_the_cloud`` says whether an install names an Automatos Cloud
item (``services.marketplace_bundles.chat_disclosure.cloud_target``). These are plain reads, made off the
event loop by their callers.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional
from uuid import UUID

APPROVED = "approved"
MARKETPLACE_OWNER = "marketplace"
ACTIVE = "active"
PLUGIN_ID, PLUGIN_SLUG = "plugin_id", "plugin_slug"


def whole_number(value: Any) -> Optional[int]:
    """``value`` when it is an integer (never a bool); None for anything else, a numeric string included."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def well_formed_id(value: Any) -> Optional[UUID]:
    """The UUID ``value`` spells, as the handler would read it; None when it spells none."""
    try:
        return UUID(str(value))
    except (TypeError, ValueError, AttributeError):
        return None


def _plugin_query(db: Any, params: Mapping[str, Any]) -> Any:
    """The plugin query the call's ``plugin_id`` (when given) or ``plugin_slug`` names; None when it names
    none in a well-formed way."""
    from core.models.marketplace_plugins import MarketplacePlugin

    plugin_id, slug = params.get(PLUGIN_ID), params.get(PLUGIN_SLUG)
    query = db.query(MarketplacePlugin)
    if plugin_id:
        wanted = well_formed_id(plugin_id)
        return None if wanted is None else query.filter(MarketplacePlugin.id == wanted)
    if not isinstance(slug, str) or not slug:
        return None
    return query.filter(MarketplacePlugin.slug == slug)


def plugin_named(db: Any, params: Mapping[str, Any]) -> Any:
    """The approved, active Marketplace plugin the call names; None otherwise."""
    from core.models.marketplace_plugins import MarketplacePlugin

    query = _plugin_query(db, params)
    if query is None:
        return None
    return query.filter(MarketplacePlugin.approval_status == APPROVED, MarketplacePlugin.is_active.is_(True)).first()


def plugin_switched_on(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Any:
    """The approved, active plugin the call names when ``workspace_id`` has switched it on; None otherwise."""
    plugin = plugin_named(db, params)
    return plugin if plugin is not None and is_switched_on(db, workspace_id, plugin) else None


def is_switched_on(db: Any, workspace_id: Any, plugin: Any) -> bool:
    """Whether ``workspace_id`` has switched ``plugin`` on."""
    from core.models.marketplace_plugins import WorkspaceEnabledPlugin

    return (db.query(WorkspaceEnabledPlugin.plugin_id)
            .filter(WorkspaceEnabledPlugin.workspace_id == workspace_id, WorkspaceEnabledPlugin.plugin_id == plugin.id)
            .first()) is not None


def listing_named(db: Any, agent_id: Any) -> Any:
    """The Marketplace listing ``agent_id`` names: a row the Marketplace owns, approved and active; None
    otherwise (a workspace's own agent, a pending or withdrawn listing, an id that is not a whole number)."""
    from core.models.core import Agent

    wanted = whole_number(agent_id)
    if wanted is None:
        return None
    return (db.query(Agent)
            .filter(Agent.id == wanted, Agent.owner_type == MARKETPLACE_OWNER, Agent.is_approved.is_(True),
                    Agent.status == ACTIVE)
            .first())


def catalogue_skill_named(db: Any, skill_id: Any) -> Any:
    """The Marketplace skill ``skill_id`` names: global, active and approved (module docstring); None
    otherwise, a workspace's own skill included."""
    from core.models.core import Skill
    from core.models.marketplace_plugins import MarketplacePlugin

    wanted = whole_number(skill_id)
    if wanted is None:
        return None
    skill = db.query(Skill).filter(Skill.id == wanted, Skill.workspace_id.is_(None), Skill.is_active.is_(True)).first()
    if skill is None or not skill.package_slug:
        return skill
    plugin = (db.query(MarketplacePlugin.id)
              .filter(MarketplacePlugin.slug == skill.package_slug, MarketplacePlugin.approval_status == APPROVED,
                      MarketplacePlugin.is_active.is_(True))
              .first())
    return skill if plugin is not None else None


def own_skill_named(db: Any, workspace_id: Any, skill_id: Any, *, active_only: bool = False) -> Any:
    """The skill of ``workspace_id``'s own that ``skill_id`` names (only an active one when ``active_only``);
    None otherwise: a Marketplace skill, another workspace's, or an id that is not a whole number."""
    from core.models.core import Skill

    wanted = whole_number(skill_id)
    if wanted is None:
        return None
    query = db.query(Skill).filter(Skill.id == wanted, Skill.workspace_id == workspace_id)
    if active_only:
        query = query.filter(Skill.is_active.is_(True))
    return query.first()


def catalogue_skill_any_state(db: Any, skill_id: Any) -> Any:
    """The global skill ``skill_id`` names, whatever its state; None otherwise."""
    from core.models.core import Skill

    wanted = whole_number(skill_id)
    if wanted is None:
        return None
    return db.query(Skill).filter(Skill.id == wanted, Skill.workspace_id.is_(None)).first()


def from_the_cloud(db: Any, action: str, params: Mapping[str, Any]) -> bool:
    """Whether the install call names an Automatos Cloud item (a row a Sync with Automatos Cloud wrote)."""
    from services.marketplace_bundles.chat_disclosure import cloud_target

    return cloud_target(db, action, params) is not None


__all__ = ["catalogue_skill_any_state", "catalogue_skill_named", "from_the_cloud", "is_switched_on",
           "listing_named", "own_skill_named", "plugin_named", "plugin_switched_on", "well_formed_id",
           "whole_number"]
