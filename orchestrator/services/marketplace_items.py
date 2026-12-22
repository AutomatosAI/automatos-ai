"""The Marketplace's listings of agents and Playbooks, read for the Marketplace page and for platform actions.

``GET /api/marketplace/items`` (and ``/items/count``), ``GET /api/marketplace/featured`` and ``GET /api/marketplace/items/{item_id}``
(``api/marketplace.py``) answer from these functions, and so do ``platform_browse_marketplace_items`` and
``platform_get_marketplace_item`` (``modules/tools/discovery/handlers_marketplace_items.py``): one query and one
shape for every caller. Each function returns plain dicts; a route builds its response model from them.

A listing is a row the Marketplace owns (``owner_type`` 'marketplace'): an agent in ``agents``, or a Playbook in
``workflow_recipes`` (``recipe`` on the wire, as the REST list has always said it). Only approved listings are read
unless the caller passes ``include_unapproved`` (the REST list does for a platform admin). The two tables keep
separate id sequences, so one listing is named by its type and its id.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import desc, func, or_, text
from sqlalchemy.orm import Session

from api.marketplace_listing_fields import card_schedule_config, creator_display_name
from core.models.core import Agent, WorkflowTemplate as WorkflowRecipe

AGENT, RECIPE = "agent", "recipe"
MODELS = {AGENT: Agent, RECIPE: WorkflowRecipe}
MARKETPLACE_OWNER = "marketplace"
CARD_APPS = 3  # the apps a listing's card shows

# The apps an agent uses, with each app's logo, description and display name where the app catalogue has them.
_APPS_OF = text('''
    SELECT ata.tool_id, cac.logo_url, cac.description, cac.display_name
    FROM agent_tool_assignments ata
    LEFT JOIN composio_apps_cache cac
        ON LOWER(cac.app_slug) = LOWER(ata.tool_id)
        OR LOWER(cac.app_name) = LOWER(ata.tool_id)
    WHERE ata.agent_id = :agent_id AND ata.enabled = true
''')
_CARD_APPS_OF = text('''
    SELECT ata.tool_id, cac.logo_url
    FROM agent_tool_assignments ata
    LEFT JOIN composio_apps_cache cac
        ON LOWER(cac.app_slug) = LOWER(ata.tool_id)
        OR LOWER(cac.app_name) = LOWER(ata.tool_id)
    WHERE ata.agent_id = :agent_id AND ata.enabled = true
    LIMIT :most
''')


# ── The listings query ─────────────────────────────────────────────────────────


def _filtered(db: Session, model: Any, include_unapproved: bool, category: Optional[str], search: Optional[str],
              featured: Optional[bool]) -> Any:
    """The Marketplace's rows of ``model`` matching the filters, most installed first, then newest;
    equal rows by id, so a page never repeats a row of the page before (PRD-315 3.8)."""
    query = db.query(model).filter(model.owner_type == MARKETPLACE_OWNER)
    if not include_unapproved:
        query = query.filter(model.is_approved == True)  # noqa: E712 — SQLAlchemy column comparison
    if category:
        query = query.filter(model.marketplace_category == category)
    if search:
        query = query.filter(or_(model.name.ilike(f'%{search}%'), model.description.ilike(f'%{search}%')))
    if featured is not None:
        query = query.filter(model.is_featured == featured)
    return query.order_by(desc(model.install_count), desc(model.created_at), model.id)


def listed_agents(db: Session, include_unapproved: bool, category: Optional[str], search: Optional[str],
                  featured: Optional[bool], single_type: bool, limit: int, offset: int) -> List[Any]:
    """Marketplace agents matching the filters (paged here when only agents are listed)."""
    query = _filtered(db, Agent, include_unapproved, category, search, featured)
    return (query.limit(limit).offset(offset) if single_type else query).all()


def listed_recipes(db: Session, include_unapproved: bool, category: Optional[str], search: Optional[str],
                   featured: Optional[bool], single_type: bool, limit: int, offset: int) -> List[Any]:
    """Marketplace Playbooks matching the filters (paged here when only Playbooks are listed)."""
    query = _filtered(db, WorkflowRecipe, include_unapproved, category, search, featured)
    return (query.limit(limit).offset(offset) if single_type else query).all()


def _types(item_type: Optional[str]) -> Tuple[bool, bool]:
    """Whether agents, and whether Playbooks, are listed for ``item_type`` (None: both)."""
    return item_type in (None, AGENT), item_type in (None, RECIPE)


def list_items(db: Session, *, include_unapproved: bool, item_type: Optional[str] = None,
               category: Optional[str] = None, search: Optional[str] = None, featured: Optional[bool] = None,
               limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
    """The listings' cards, most installed first, then newest. One type is paged in its query; both types are
    read whole, merged, ordered and then paged."""
    with_agents, with_recipes = _types(item_type)
    single_type = item_type is not None
    filters = (include_unapproved, category, search, featured, single_type, limit, offset)
    items: List[Dict[str, Any]] = []
    if with_agents:
        items += [agent_card(db, agent) for agent in listed_agents(db, *filters)]
    if with_recipes:
        items += [recipe_card(db, recipe) for recipe in listed_recipes(db, *filters)]
    items.sort(key=lambda item: (item["install_count"] or 0, item["created_at"]), reverse=True)
    return items if single_type else items[offset:offset + limit]


def count_items(db: Session, *, include_unapproved: bool, item_type: Optional[str] = None,
                category: Optional[str] = None, search: Optional[str] = None,
                featured: Optional[bool] = None) -> int:
    """How many listings match the filters, before paging."""
    return listing_totals(db, include_unapproved=include_unapproved, item_type=item_type, category=category,
                          search=search, featured=featured)["total"]


def listing_totals(db: Session, *, include_unapproved: bool, item_type: Optional[str] = None,
                   category: Optional[str] = None, search: Optional[str] = None,
                   featured: Optional[bool] = None) -> Dict[str, int]:
    """How many listings match the filters, before paging, and how often they were installed in all."""
    with_agents, with_recipes = _types(item_type)
    models = [model for wanted, model in ((with_agents, Agent), (with_recipes, WorkflowRecipe)) if wanted]
    rows = [_filtered(db, model, include_unapproved, category, search, featured).order_by(None).with_entities(
        func.count(model.id), func.coalesce(func.sum(model.install_count), 0)).one() for model in models]
    return {"total": sum(int(total) for total, _ in rows), "installs": sum(int(installs) for _, installs in rows)}


# ── A listing's card ───────────────────────────────────────────────────────────


def agent_creator_name(db: Session, agent: Any) -> Optional[str]:
    """Who made an agent listing, by display name: the creator's name, else the agent's ``created_by``; never an
    email address (``api.marketplace_listing_fields.creator_display_name``), None when there is no such name."""
    return creator_display_name(db, agent.original_creator_id, fallback=agent.created_by)


def recipe_creator_name(db: Session, recipe: Any) -> Optional[str]:
    """Who made a Playbook listing, by display name; never an email address, None when the creator has no name."""
    return creator_display_name(db, recipe.original_creator_id)


def _common(row: Any, item_type: str, creator_name: Optional[str]) -> Dict[str, Any]:
    """The fields every listing carries."""
    return {
        "id": row.id, "type": item_type, "name": row.name, "description": row.description or '',
        "creator_name": creator_name, "icon": row.marketplace_icon, "category": row.marketplace_category,
        "tags": row.tags or [], "install_count": row.install_count, "is_featured": row.is_featured,
        "version": row.version, "created_at": row.created_at, "updated_at": row.updated_at,
    }


def agent_card(db: Session, agent: Any) -> Dict[str, Any]:
    """One agent listing's card, with the first apps it uses and their logos."""
    apps = db.execute(_CARD_APPS_OF, {"agent_id": agent.id, "most": CARD_APPS}).fetchall()
    return {
        **_common(agent, AGENT, agent_creator_name(db, agent)),
        "is_approved": agent.is_approved,
        "metadata": {
            'agent_type': agent.agent_type, 'configuration': agent.configuration,
            'model_config': agent.model_config,
            'tool_names': [tool_id.upper() for tool_id, _logo in apps],
            'tool_icons': [logo for _tool_id, logo in apps if logo],
        },
    }


def _recipe_fields(recipe: Any) -> Dict[str, Any]:
    return {
        "owner_type": recipe.owner_type, "steps": recipe.steps or [], "inputs": recipe.inputs,
        "outputs": recipe.outputs, "execution_config": recipe.execution_config,
        "schedule_config": card_schedule_config(recipe.schedule_config),  # no trigger address or signing secret
    }


def recipe_card(db: Session, recipe: Any) -> Dict[str, Any]:
    """One Playbook listing's card, with its steps and what it needs."""
    return {
        **_common(recipe, RECIPE, recipe_creator_name(db, recipe)),
        "is_approved": recipe.is_approved,
        **_recipe_fields(recipe),
        "metadata": {
            'required_tools': recipe.required_tools or [],
            'recommended_agents': recipe.recommended_agents or [],
            'quality_score': recipe.quality_score,
        },
    }


# ── One listing whole ──────────────────────────────────────────────────────────


def find_item(db: Session, item_type: str, item_id: Any, approved_only: bool = False) -> Optional[Any]:
    """The Marketplace agent or Playbook of ``item_type`` with this id (only an approved one when
    ``approved_only``); None when there is none."""
    model = MODELS[item_type]
    query = db.query(model).filter(model.id == item_id, model.owner_type == MARKETPLACE_OWNER)
    if approved_only:
        query = query.filter(model.is_approved == True)  # noqa: E712 — SQLAlchemy column comparison
    return query.first()


def _skills_of(agent: Any) -> List[Dict[str, Any]]:
    return [{'id': skill.id, 'name': skill.name, 'description': skill.description, 'category': skill.category,
             'skill_type': skill.skill_type} for skill in (agent.skills or [])]


def _apps_in_detail(db: Session, agent_id: int) -> Dict[str, List[str]]:
    rows = db.execute(_APPS_OF, {"agent_id": agent_id}).fetchall()
    return {
        'tool_names': [(display_name or tool_id).upper() for tool_id, _logo, _desc, display_name in rows],
        'tool_icons': [logo for _tool_id, logo, _desc, _name in rows if logo],
        'tool_descriptions': [about for _tool_id, _logo, about, _name in rows if about],
    }


def agent_detail(db: Session, agent: Any) -> Dict[str, Any]:
    """One agent listing whole: its skills with their descriptions, the apps it uses, what it depends on."""
    dependencies: Dict[str, Any] = {}
    if agent.skills:
        dependencies['skills'] = [{'id': skill.id, 'name': skill.name} for skill in agent.skills]
    return {
        **_common(agent, AGENT, agent_creator_name(db, agent)),
        "metadata": {
            'agent_type': agent.agent_type, 'configuration': agent.configuration,
            'model_config': agent.model_config, 'skills': _skills_of(agent), **_apps_in_detail(db, agent.id),
        },
        "dependencies": dependencies,
    }


def recipe_detail(db: Session, recipe: Any) -> Dict[str, Any]:
    """One Playbook listing whole: what it needs."""
    return {
        **_common(recipe, RECIPE, recipe_creator_name(db, recipe)),
        "version": recipe.version or '1.0',
        "metadata": {
            'required_tools': recipe.required_tools or [],
            'recommended_agents': recipe.recommended_agents or [],
        },
        "dependencies": {},
    }


def item_detail(db: Session, item_type: str, item: Any) -> Dict[str, Any]:
    """The listing ``item`` of ``item_type`` whole."""
    return agent_detail(db, item) if item_type == AGENT else recipe_detail(db, item)


__all__ = ["AGENT", "MARKETPLACE_OWNER", "MODELS", "RECIPE", "agent_card", "agent_creator_name", "agent_detail",
           "count_items", "find_item", "item_detail", "list_items", "listing_totals", "listed_agents", "listed_recipes",
           "recipe_card", "recipe_creator_name", "recipe_detail"]
