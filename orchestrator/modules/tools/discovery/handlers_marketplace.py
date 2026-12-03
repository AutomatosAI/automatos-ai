"""Marketplace discovery & workspace inventory handlers for PlatformActionExecutor (PRD-71)."""

import logging
from typing import Any, Dict, Optional
from uuid import UUID

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


async def browse_marketplace_plugins(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Browse/search approved marketplace plugins."""
    from core.models.marketplace_plugins import (
        MarketplacePlugin, PluginCategory, WorkspaceEnabledPlugin,
    )

    query = db.query(MarketplacePlugin).filter(
        MarketplacePlugin.approval_status == "approved",
        MarketplacePlugin.is_active == True,
    )

    search = (params.get("search") or "").strip()
    if search:
        like = f"%{search}%"
        query = query.filter(
            MarketplacePlugin.name.ilike(like)
            | MarketplacePlugin.description.ilike(like)
            | MarketplacePlugin.slug.ilike(like)
        )

    category_slug = params.get("category")
    if category_slug:
        cat = db.query(PluginCategory).filter(
            PluginCategory.slug == category_slug,
        ).first()
        if cat:
            query = query.filter(MarketplacePlugin.category_id == cat.id)

    limit = min(params.get("limit", 20), 50)
    plugins = query.order_by(MarketplacePlugin.enable_count.desc()).limit(limit).all()

    # Cross-reference enabled plugins for this workspace
    enabled_ids = set()
    try:
        rows = (
            db.query(WorkspaceEnabledPlugin.plugin_id)
            .filter(WorkspaceEnabledPlugin.workspace_id == workspace_id)
            .all()
        )
        enabled_ids = {r.plugin_id for r in rows}
    except Exception:
        pass

    # Resolve category names in one query
    cat_ids = {p.category_id for p in plugins if p.category_id}
    cat_map = {}
    if cat_ids:
        cats = db.query(PluginCategory).filter(PluginCategory.id.in_(cat_ids)).all()
        cat_map = {c.id: c.name for c in cats}

    return {
        "success": True,
        "plugins": [
            {
                "id": str(p.id),
                "slug": p.slug,
                "name": p.name,
                "description": (p.description or "")[:200],
                "category": cat_map.get(p.category_id),
                "skills_count": p.skills_count or 0,
                "enable_count": p.enable_count or 0,
                "is_featured": p.is_featured,
                "is_enabled": p.id in enabled_ids,
            }
            for p in plugins
        ],
        "count": len(plugins),
    }


async def browse_marketplace_agents(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Browse/search marketplace agent templates (owner_type='marketplace')."""
    from core.models.core import Agent, agent_skills, Skill

    query = db.query(Agent).filter(
        Agent.owner_type == "marketplace",
        Agent.status == "active",
    )

    search = (params.get("search") or "").strip()
    if search:
        like = f"%{search}%"
        query = query.filter(
            Agent.name.ilike(like)
            | Agent.description.ilike(like)
            | Agent.marketplace_category.ilike(like)
        )

    category = params.get("category")
    if category:
        query = query.filter(Agent.marketplace_category.ilike(f"%{category}%"))

    limit = min(params.get("limit", 20), 50)
    agents = query.order_by(Agent.install_count.desc()).limit(limit).all()

    # Check which marketplace agents are already cloned into this workspace
    cloned_from_ids = set()
    try:
        rows = (
            db.query(Agent.cloned_from_id)
            .filter(
                Agent.workspace_id == workspace_id,
                Agent.cloned_from_id.isnot(None),
            )
            .all()
        )
        cloned_from_ids = {r.cloned_from_id for r in rows}
    except Exception:
        pass

    results = []
    for a in agents:
        # Get skill names
        skill_names = []
        try:
            if a.skills:
                skill_names = [s.name for s in a.skills if s.name]
        except Exception:
            pass

        # Extract model info
        model_id = None
        if a.model_config and isinstance(a.model_config, dict):
            model_id = a.model_config.get("model_id")

        results.append({
            "id": a.id,
            "name": a.name,
            "description": (a.description or "")[:300],
            "category": a.marketplace_category,
            "model": model_id,
            "skills": skill_names,
            "tags": a.tags or [],
            "install_count": a.install_count or 0,
            "is_featured": a.is_featured,
            "is_installed": a.id in cloned_from_ids,
        })

    return {
        "success": True,
        "searched": "marketplace_agents",  # F184: half of what "nothing ready-made" rests on
        "agents": results,
        "count": len(results),
    }


async def browse_marketplace_skills(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Browse/search global marketplace skills (workspace_id IS NULL)."""
    from core.models.core import Skill
    from core.models.marketplace_plugins import WorkspaceEnabledSkill

    query = db.query(Skill).filter(
        Skill.workspace_id.is_(None),
        Skill.is_active == True,
    )

    search = (params.get("search") or "").strip()
    if search:
        like = f"%{search}%"
        query = query.filter(
            Skill.name.ilike(like) | Skill.description.ilike(like)
        )

    category = params.get("category")
    if category:
        query = query.filter(Skill.category == category)

    limit = min(params.get("limit", 20), 50)
    skills = query.order_by(Skill.name).limit(limit).all()

    # Cross-reference enabled skills for this workspace
    enabled_ids = set()
    try:
        rows = (
            db.query(WorkspaceEnabledSkill.skill_id)
            .filter(WorkspaceEnabledSkill.workspace_id == workspace_id)
            .all()
        )
        enabled_ids = {r.skill_id for r in rows}
    except Exception:
        pass

    return {
        "success": True,
        "skills": [
            {
                "id": s.id,
                "name": s.name,
                "description": (s.description or "")[:200],
                "category": s.category,
                "skill_type": s.skill_type,
                "estimated_tokens": len(s.prompt_template or "") // 4,
                "is_enabled": s.id in enabled_ids,
            }
            for s in skills
        ],
        "count": len(skills),
    }


async def list_workspace_plugins(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """List plugins enabled for this workspace."""
    from core.models.marketplace_plugins import (
        WorkspaceEnabledPlugin, MarketplacePlugin, PluginCategory,
    )

    rows = (
        db.query(WorkspaceEnabledPlugin, MarketplacePlugin)
        .join(MarketplacePlugin, WorkspaceEnabledPlugin.plugin_id == MarketplacePlugin.id)
        .filter(WorkspaceEnabledPlugin.workspace_id == workspace_id)
        .order_by(WorkspaceEnabledPlugin.enabled_at.desc())
        .all()
    )

    # Resolve category names
    cat_ids = {mp.category_id for _, mp in rows if mp.category_id}
    cat_map = {}
    if cat_ids:
        cats = db.query(PluginCategory).filter(PluginCategory.id.in_(cat_ids)).all()
        cat_map = {c.id: c.name for c in cats}

    return {
        "success": True,
        "plugins": [
            {
                "id": str(mp.id),
                "slug": mp.slug,
                "name": mp.name,
                "description": (mp.description or "")[:200],
                "category": cat_map.get(mp.category_id),
                "skills_count": mp.skills_count or 0,
                "enabled_at": wep.enabled_at.isoformat() if wep.enabled_at else None,
            }
            for wep, mp in rows
        ],
        "count": len(rows),
    }


async def list_workspace_skills(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """List skills enabled for this workspace."""
    from core.models.core import Skill
    from core.models.marketplace_plugins import WorkspaceEnabledSkill

    rows = (
        db.query(WorkspaceEnabledSkill, Skill)
        .join(Skill, WorkspaceEnabledSkill.skill_id == Skill.id)
        .filter(WorkspaceEnabledSkill.workspace_id == workspace_id)
        .order_by(WorkspaceEnabledSkill.enabled_at.desc())
        .all()
    )

    return {
        "success": True,
        "skills": [
            {
                "id": skill.id,
                "name": skill.name,
                "description": (skill.description or "")[:200],
                "category": skill.category,
                "skill_type": skill.skill_type,
                "estimated_tokens": len(skill.prompt_template or "") // 4,
                "enabled_at": wes.enabled_at.isoformat() if wes.enabled_at else None,
            }
            for wes, skill in rows
        ],
        "count": len(rows),
    }


# The ``source`` of a model the workspace added itself (its own server's model, or an Azure deployment it
# named): its own catalogue row is the model, with no ``workspace_models`` row (PRD-287 US-306).
ADDED_BY_THE_WORKSPACE = "added"


def _model_entry(llm: Any, source: str, added_at: Any) -> Dict[str, Any]:
    """One model as ``platform_list_workspace_models`` lists it."""
    return {
        "model_id": llm.model_id,
        "display_name": llm.display_name,
        "provider": llm.provider,
        "input_cost_per_1k": llm.input_cost_per_1k_tokens,
        "output_cost_per_1k": llm.output_cost_per_1k_tokens,
        "context_length": llm.context_window,
        "supports_tools": llm.supports_functions,
        "supports_vision": llm.supports_vision,
        "category": llm.category,
        "source": source,
        "installed_at": added_at.isoformat() if added_at else None,
    }


def _not_in(ids: set) -> Any:
    from sqlalchemy import true

    from core.models.core import LLMModel

    return ~LLMModel.id.in_(ids) if ids else true()


async def list_workspace_models(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """List the LLM models installed for this workspace, the models it added itself, and the default
    models, each once. On your own model server only the rows of the server that serves this workspace
    (PRD-285 §5.4, §5.12), as the catalogue lists them: a name there can be held by the install's list and
    by this workspace's own server, with two sizes.

    A model the workspace added itself (on its own server, or an Azure deployment it named) is its own
    active catalogue row: it is listed with no ``workspace_models`` row (PRD-287 US-306)."""
    from core.llm.own_server_models import ACTIVE, as_uuid, listed_clause
    from core.models.core import LLMModel, WorkspaceModel

    listed = listed_clause(db, workspace_id)
    installed = (
        db.query(WorkspaceModel, LLMModel)
        .join(LLMModel, WorkspaceModel.model_id == LLMModel.id)
        .filter(WorkspaceModel.workspace_id == workspace_id, WorkspaceModel.is_active.is_(True), listed)
        .all()
    )
    seen = {llm.id for _, llm in installed}
    owner = as_uuid(workspace_id)
    added = [] if owner is None else (
        db.query(LLMModel)
        .filter(LLMModel.workspace_id == owner, LLMModel.status == ACTIVE, listed, _not_in(seen))
        .all()
    )
    seen = seen | {llm.id for llm in added}
    defaults = (
        db.query(LLMModel)
        .filter(LLMModel.is_default.is_(True), LLMModel.status == ACTIVE, listed, _not_in(seen))
        .all()
    )
    models = (
        [_model_entry(llm, wm.source, wm.installed_at) for wm, llm in installed]
        + [_model_entry(llm, ADDED_BY_THE_WORKSPACE, llm.created_at) for llm in added]
        + [_model_entry(llm, "default", None) for llm in defaults]
    )
    return {"success": True, "models": models, "count": len(models)}


async def install_plugin(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Enable a marketplace plugin for this workspace."""
    from core.models.marketplace_plugins import (
        MarketplacePlugin, WorkspaceEnabledPlugin,
    )

    plugin_id = params.get("plugin_id")
    plugin_slug = params.get("plugin_slug")

    if not plugin_id and not plugin_slug:
        return {"success": False, "error": "Provide plugin_id or plugin_slug"}

    # Resolve plugin
    query = db.query(MarketplacePlugin)
    if plugin_id:
        from uuid import UUID as _UUID
        query = query.filter(MarketplacePlugin.id == _UUID(str(plugin_id)))
    else:
        query = query.filter(MarketplacePlugin.slug == plugin_slug)

    plugin = query.first()
    if not plugin:
        from modules.tools.discovery.not_found_candidates import find_candidates, not_found_error

        requested = str(plugin_slug or plugin_id)
        candidates = await find_candidates(browse_marketplace_plugins, db, workspace_id, requested, list_key="plugins")
        return not_found_error("Plugin", requested, candidates, search_tool="platform_browse_marketplace_plugins")

    if plugin.approval_status != "approved" or not plugin.is_active:
        return {"success": False, "error": "Plugin is not approved or inactive"}

    # Idempotency check
    existing = (
        db.query(WorkspaceEnabledPlugin)
        .filter(
            WorkspaceEnabledPlugin.workspace_id == workspace_id,
            WorkspaceEnabledPlugin.plugin_id == plugin.id,
        )
        .first()
    )
    if existing:
        return {
            "success": True,
            "already_enabled": True,
            "plugin": {"id": str(plugin.id), "slug": plugin.slug, "name": plugin.name},
            "message": f"Plugin '{plugin.name}' is already enabled for this workspace.",
        }

    # Create junction record
    junction = WorkspaceEnabledPlugin(
        workspace_id=workspace_id,
        plugin_id=plugin.id,
    )
    db.add(junction)

    # Increment enable_count
    plugin.enable_count = (plugin.enable_count or 0) + 1
    db.flush()

    logger.info(
        "[PlatformExecutor] Installed plugin '%s' (id=%s) for workspace %s",
        plugin.name, plugin.id, workspace_id,
    )

    return {
        "success": True,
        "plugin": {"id": str(plugin.id), "slug": plugin.slug, "name": plugin.name},
        "message": f"Plugin '{plugin.name}' enabled for this workspace.",
    }


async def uninstall_plugin(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Disable a marketplace plugin for this workspace (PRD-143 S11).

    Mirrors DELETE /api/workspaces/{id}/plugins/{plugin_id}: removes the
    workspace junction record, cascades agent assignments for this
    workspace's agents, and decrements the plugin's enable_count. The
    cascade is why the action is destructive + requires_confirmation.
    """
    from core.models.marketplace_plugins import (
        AgentAssignedPlugin, MarketplacePlugin, WorkspaceEnabledPlugin,
    )

    plugin_id = params.get("plugin_id")
    if not plugin_id:
        return {"success": False, "error": "plugin_id is required"}

    from uuid import UUID as _UUID
    try:
        plugin_uuid = _UUID(str(plugin_id))
    except (TypeError, ValueError):
        return {"success": False, "error": f"plugin_id must be a UUID, got {plugin_id!r}"}

    junction = (
        db.query(WorkspaceEnabledPlugin)
        .filter(
            WorkspaceEnabledPlugin.workspace_id == workspace_id,
            WorkspaceEnabledPlugin.plugin_id == plugin_uuid,
        )
        .first()
    )
    if not junction:
        return {"success": False, "error": "Plugin is not enabled for this workspace"}

    from core.models.core import Agent

    workspace_agent_ids = [
        a.id for a in db.query(Agent.id).filter(Agent.workspace_id == workspace_id).all()
    ]

    removed_agent_count = 0
    if workspace_agent_ids:
        removed_agent_count = (
            db.query(AgentAssignedPlugin)
            .filter(
                AgentAssignedPlugin.agent_id.in_(workspace_agent_ids),
                AgentAssignedPlugin.plugin_id == plugin_uuid,
            )
            .delete(synchronize_session="fetch")
        )

    db.delete(junction)

    plugin = db.query(MarketplacePlugin).filter(MarketplacePlugin.id == plugin_uuid).first()
    if plugin and plugin.enable_count and plugin.enable_count > 0:
        plugin.enable_count = plugin.enable_count - 1

    db.commit()

    logger.info(
        "[PlatformExecutor] Uninstalled plugin %s for workspace %s (%s agent assignments removed)",
        plugin_uuid, workspace_id, removed_agent_count,
    )

    return {
        "success": True,
        "plugin_id": str(plugin_uuid),
        "agents_unassigned": removed_agent_count,
        "message": (
            f"Plugin disabled for this workspace"
            + (f" ({removed_agent_count} agent assignments removed)." if removed_agent_count else ".")
        ),
    }


async def install_skill(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Enable a marketplace skill for this workspace."""
    from core.models.core import Skill
    from core.models.marketplace_plugins import WorkspaceEnabledSkill

    skill_id = params.get("skill_id")
    skill_name = params.get("skill_name")

    if not skill_id and not skill_name:
        return {"success": False, "error": "Provide skill_id or skill_name"}

    # Resolve skill
    query = db.query(Skill).filter(Skill.workspace_id.is_(None))
    if skill_id:
        query = query.filter(Skill.id == skill_id)
    else:
        query = query.filter(Skill.name.ilike(f"%{skill_name}%"))

    skill = query.first()
    if not skill:
        from modules.tools.discovery.not_found_candidates import find_candidates, not_found_error

        requested = str(skill_name or skill_id)
        candidates = await find_candidates(browse_marketplace_skills, db, workspace_id, requested, list_key="skills")
        return not_found_error("Marketplace skill", requested, candidates, search_tool="platform_browse_marketplace_skills")

    if not skill.is_active:
        return {"success": False, "error": "Skill is inactive"}

    # Idempotency check
    existing = (
        db.query(WorkspaceEnabledSkill)
        .filter(
            WorkspaceEnabledSkill.workspace_id == workspace_id,
            WorkspaceEnabledSkill.skill_id == skill.id,
        )
        .first()
    )
    if existing:
        return {
            "success": True,
            "already_enabled": True,
            "skill": {"id": skill.id, "name": skill.name},
            "message": f"Skill '{skill.name}' is already enabled for this workspace.",
        }

    # Create junction record
    junction = WorkspaceEnabledSkill(
        workspace_id=workspace_id,
        skill_id=skill.id,
    )
    db.add(junction)
    db.flush()

    logger.info(
        "[PlatformExecutor] Installed skill '%s' (id=%d) for workspace %s",
        skill.name, skill.id, workspace_id,
    )

    return {
        "success": True,
        "skill": {"id": skill.id, "name": skill.name},
        "message": f"Skill '{skill.name}' enabled for this workspace.",
    }


def _catalogue_route(db: Session, model_id: str, route: Optional[str]) -> Any:
    """The active row for ``model_id`` on ``route``; with no route OpenRouter's, else any, else a
    suffix match ("llama-3.3-70b-instruct" → "meta-llama/llama-3.3-70b-instruct"). A name alone
    never selects a row on your own model server (PRD-285 §5.4): that row belongs to one server; nor a
    deployment a workspace named on Azure (PRD-287 US-204)."""
    from core.llm.model_size import not_own_server_clause
    from core.models.core import LLMModel

    not_own = not_own_server_clause()
    q = db.query(LLMModel).filter(LLMModel.model_id == model_id, LLMModel.status == "active", not_own)
    if route:
        return q.filter(LLMModel.serving_provider == route).first()
    found = q.filter(LLMModel.serving_provider == "openrouter").first() or q.first()
    if found:
        return found
    return db.query(LLMModel).filter(LLMModel.model_id.endswith(f"/{model_id}"), not_own).first()


async def install_model(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Install an LLM model for this workspace from the OpenRouter catalog."""
    from core.models.core import LLMModel, WorkspaceModel
    from core.models.openrouter_cache import OpenRouterModelCache

    model_id = params.get("model_id")
    if not model_id:
        return {"success": False, "error": "Missing required parameter: model_id"}

    # Find or create LLMModel from OpenRouter cache
    # Try exact match first, then suffix match (seed data may omit provider prefix)
    # PRD-236 W1: one row per route — honour an explicit provider, else prefer
    # the OpenRouter route (the platform key everyone has), else any row.
    from core.llm.model_policy_install import check_install_chat_model
    from core.llm.providers import model_is_deployment_name, normalize_slug
    route = normalize_slug(params.get("provider"))
    allowed, reason = check_install_chat_model(route, model_id)
    if not allowed:
        return {"success": False, "error": reason, "status_code": 422}
    from core.llm import own_server_models as own_server

    if model_is_deployment_name(route):
        # PRD-285, PRD-287 US-204, US-307: only this workspace's row (its own server's, or the Azure deployment
        # it named, else the install's of that name), never another workspace's, never the cache
        llm = own_server.named_row(db, model_id, workspace_id, route)
        if not llm:
            return {"success": False, "error": own_server.not_named_sentence(db, model_id, workspace_id, route)}
    else:
        llm = _catalogue_route(db, model_id, route)

    if not llm:
        cached = db.query(OpenRouterModelCache).filter(
            OpenRouterModelCache.model_id == model_id,
        ).first()
        if not cached:
            # Suffix match on OpenRouter cache
            cached = db.query(OpenRouterModelCache).filter(
                OpenRouterModelCache.model_id.endswith(f"/{model_id}"),
            ).first()
        if not cached:
            return {"success": False, "error": f"Model '{model_id}' not found in OpenRouter catalog"}
        cache_ok, cache_reason = check_install_chat_model("openrouter", cached.model_id)
        if not cache_ok:
            return {"success": False, "error": cache_reason, "status_code": 422}

        llm = LLMModel(
            provider=cached.provider,
            model_id=cached.model_id,
            display_name=cached.display_name,
            description=cached.description,
            model_family=cached.provider,
            context_window=cached.context_length or 0,
            max_output_tokens=cached.max_completion_tokens or 0,
            input_cost_per_1k_tokens=(cached.prompt_cost or 0) * 1000,
            output_cost_per_1k_tokens=(cached.completion_cost or 0) * 1000,
            supports_functions=cached.supports_tools or False,
            supports_vision=cached.supports_vision or False,
            supports_streaming=cached.supports_streaming if cached.supports_streaming is not None else True,
            status="active",
            sourcing="aggregator",
            serving_provider="openrouter",
            category=cached.category,
            tags=cached.tags or [],
            capabilities={},
            recommended_for=[],
            external_id=cached.model_id,
        )
        db.add(llm)
        db.flush()
        logger.info("[PlatformExecutor] Auto-created LLMModel from cache: %s", model_id)

    route_ok, route_reason = check_install_chat_model(llm.serving_provider, llm.model_id)
    if not route_ok:
        return {"success": False, "error": route_reason, "status_code": 422}

    # Check for existing workspace install
    existing = (
        db.query(WorkspaceModel)
        .filter(
            WorkspaceModel.workspace_id == workspace_id,
            WorkspaceModel.model_id == llm.id,
        )
        .first()
    )

    if existing:
        if existing.is_active:
            return {
                "success": True,
                "already_installed": True,
                "model": {
                    "model_id": llm.model_id,
                    "display_name": llm.display_name,
                    "provider": llm.provider,
                },
                "message": f"Model '{llm.display_name}' is already installed.",
            }
        # Re-activate
        existing.is_active = True
        db.flush()
        logger.info("[PlatformExecutor] Re-activated model '%s' for workspace %s", model_id, workspace_id)
        return {
            "success": True,
            "reactivated": True,
            "model": {
                "model_id": llm.model_id,
                "display_name": llm.display_name,
                "provider": llm.provider,
            },
            "message": f"Model '{llm.display_name}' re-activated for this workspace.",
        }

    # Create new workspace install
    wm = WorkspaceModel(
        workspace_id=workspace_id,
        model_id=llm.id,
        source="marketplace",
    )
    db.add(wm)

    # Increment install_count
    llm.install_count = (llm.install_count or 0) + 1
    db.flush()

    logger.info(
        "[PlatformExecutor] Installed model '%s' for workspace %s",
        model_id, workspace_id,
    )

    return {
        "success": True,
        "model": {
            "model_id": llm.model_id,
            "display_name": llm.display_name,
            "provider": llm.provider,
        },
        "message": f"Model '{llm.display_name}' installed for this workspace.",
    }
