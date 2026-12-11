"""Marketplace discovery & workspace inventory handlers for PlatformActionExecutor (PRD-71)."""

import logging
from typing import Any, Dict, List, Optional, Set
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.marketplace_key_view import approved_listings_only, listings_this_turn_reads
from modules.tools.discovery.marketplace_key_writes import INSTALL_PLUGIN, INSTALL_SKILL, a_keys_install

logger = logging.getLogger(__name__)

DESCRIPTION_CHARS = 200  # a listed skill's description (PRD-299 5.4, workspace:read)

# The escape character for the ilike patterns below: a search word's own % and _ are matched as written.
LIKE_ESCAPE = "\\"
ENABLED_READ_FAILED = "Could not read what this workspace already has, so nothing is listed. Try again."


def _contains(text: str) -> str:
    """An ilike pattern matching ``text`` anywhere, its ``%``, ``_`` and escape character taken literally."""
    literal = text.replace(LIKE_ESCAPE, LIKE_ESCAPE * 2).replace("%", LIKE_ESCAPE + "%").replace("_", LIKE_ESCAPE + "_")
    return f"%{literal}%"


def _read_ids(db: Session, column: Any, *criteria: Any) -> Optional[Set[Any]]:
    """The values of ``column`` on the rows matching ``criteria``; None when the read failed (logged)."""
    try:
        return {row[0] for row in db.query(column).filter(*criteria).all()}
    except Exception:
        logger.exception("[marketplace] could not read %s for this workspace", column)
        return None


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
        like = _contains(search)
        query = query.filter(
            MarketplacePlugin.name.ilike(like, escape=LIKE_ESCAPE)
            | MarketplacePlugin.description.ilike(like, escape=LIKE_ESCAPE)
            | MarketplacePlugin.slug.ilike(like, escape=LIKE_ESCAPE)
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
    enabled_ids = _read_ids(db, WorkspaceEnabledPlugin.plugin_id, WorkspaceEnabledPlugin.workspace_id == workspace_id)
    if enabled_ids is None:
        return {"success": False, "error": ENABLED_READ_FAILED}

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


@approved_listings_only  # PRD-299 Wave 3: a server key reads approved listings only
async def browse_marketplace_agents(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Browse/search marketplace agent templates (owner_type='marketplace')."""
    from core.models.core import Agent, agent_skills, Skill

    # Approved agents only, as the Marketplace page lists them for a member.
    query = db.query(Agent).filter(
        Agent.owner_type == "marketplace",
        Agent.status == "active",
        Agent.is_approved == True,  # noqa: E712
    )
    query = listings_this_turn_reads(query)

    search = (params.get("search") or "").strip()
    if search:
        like = _contains(search)
        query = query.filter(
            Agent.name.ilike(like, escape=LIKE_ESCAPE)
            | Agent.description.ilike(like, escape=LIKE_ESCAPE)
            | Agent.marketplace_category.ilike(like, escape=LIKE_ESCAPE)
        )

    category = params.get("category")
    if category:
        query = query.filter(Agent.marketplace_category.ilike(_contains(str(category)), escape=LIKE_ESCAPE))

    limit = min(params.get("limit", 20), 50)
    agents = query.order_by(Agent.install_count.desc()).limit(limit).all()

    # Check which marketplace agents are already cloned into this workspace
    cloned_from_ids = _read_ids(
        db, Agent.cloned_from_id, Agent.workspace_id == workspace_id, Agent.cloned_from_id.isnot(None),
    )
    if cloned_from_ids is None:
        return {"success": False, "error": ENABLED_READ_FAILED}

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


SKILL_SOURCE_MAX, SKILL_TAGS_MAX, SKILL_TAG_MAX, SKILL_OFFSET_MAX = 100, 10, 64, 10_000
SKILL_SOURCE_REFUSED = "source is text of at most 100 characters."
SKILL_TAGS_REFUSED = "tags is a list of at most 10 tags, each text of at most 64 characters."
SKILL_OFFSET_REFUSED = "offset is a whole number from 0 to 10000."


def _skill_browse_refusal(params: Dict[str, Any]) -> Optional[str]:
    """Why a skills browse is refused before any query (a bound passed); None when it may run."""
    source, tags, offset = params.get("source"), params.get("tags"), params.get("offset")
    if source is not None and (not isinstance(source, str) or len(source) > SKILL_SOURCE_MAX):
        return SKILL_SOURCE_REFUSED
    if tags is not None and (not isinstance(tags, list) or len(tags) > SKILL_TAGS_MAX or not all(
            isinstance(tag, str) and len(tag) <= SKILL_TAG_MAX for tag in tags)):
        return SKILL_TAGS_REFUSED
    if offset is not None and (isinstance(offset, bool) or not isinstance(offset, int)
                               or not 0 <= offset <= SKILL_OFFSET_MAX):
        return SKILL_OFFSET_REFUSED
    return None


def _skills_matching(query: Any, params: Dict[str, Any]) -> Any:
    """The skills query narrowed by the call's search, category, source and tags."""
    from core.models.core import Skill

    search = (params.get("search") or "").strip()
    if search:
        like = _contains(search)
        query = query.filter(
            Skill.name.ilike(like, escape=LIKE_ESCAPE) | Skill.description.ilike(like, escape=LIKE_ESCAPE)
        )
    if params.get("category"):
        query = query.filter(Skill.category == params["category"])
    if params.get("source"):
        query = query.filter(Skill.skill_source == params["source"])
    for tag in params.get("tags") or []:
        query = query.filter(Skill.tags.contains([tag]))
    return query


def _files_of(skill: Any) -> List[Dict[str, Any]]:
    """A skill's files without their summaries (``services.skill_records``): path, type, size, tokens, level."""
    from services.skill_records import skill_files

    return [{key: value for key, value in listed.items() if key != "content_summary"} for listed in skill_files(skill)]


async def browse_marketplace_skills(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Browse/search global marketplace skills (workspace_id IS NULL), as GET /api/v1/skills lists them to a
    member who is no platform admin, ordered by name."""
    from core.models.core import Skill
    from core.models.marketplace_plugins import WorkspaceEnabledSkill

    refusal = _skill_browse_refusal(params)
    if refusal:
        return {"success": False, "error": refusal}
    query = _skills_matching(db.query(Skill).filter(Skill.workspace_id.is_(None), Skill.is_active == True), params)
    total = query.count()
    limit = min(params.get("limit", 20), 50)
    skills = query.order_by(Skill.name).offset(params.get("offset") or 0).limit(limit).all()

    # Cross-reference enabled skills for this workspace
    enabled_ids = _read_ids(db, WorkspaceEnabledSkill.skill_id, WorkspaceEnabledSkill.workspace_id == workspace_id)
    if enabled_ids is None:
        return {"success": False, "error": ENABLED_READ_FAILED}

    return {
        "success": True,
        "skills": [
            {
                "id": s.id,
                "name": s.name,
                "description": (s.description or "")[:200],
                "category": s.category,
                "skill_type": s.skill_type,
                "tags": s.tags or [],
                "skill_version": s.skill_version,
                "skill_source": s.skill_source,
                "files": _files_of(s),
                "estimated_tokens": len(s.prompt_template or "") // 4,
                "is_enabled": s.id in enabled_ids,
            }
            for s in skills
        ],
        "count": len(skills),
        "total": total,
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
    """List the skills this workspace can use, as ``GET /api/workspaces/{id}/skills`` lists them
    (``services.workspace_skill_listing``): its own skills (``origin`` ``workspace``, with the Marketplace skill a
    fork came from) and the Marketplace skills it switched on (``origin`` ``marketplace``), each with how many of
    its agents hold it, and the Marketplace's size. A description is its first 200 characters; a skill's text is
    ``platform_get_skill_content``'s."""
    from services.workspace_skill_listing import listed_skills, marketplace_total

    listed = listed_skills(db, workspace_id)
    return {
        "success": True,
        "skills": [_workspace_skill_line(out, skill) for out, skill in listed],
        "count": len(listed),
        "marketplace_total": marketplace_total(db),
    }


def _workspace_skill_line(out: Any, skill: Any) -> Dict[str, Any]:
    """One skill as the action lists it: the route's entry, its id as ``id``, its type, a short description."""
    return {
        "id": out.skill_id,
        "name": out.name,
        "description": (out.description or "")[:DESCRIPTION_CHARS],
        "category": out.category,
        "skill_type": skill.skill_type,
        "estimated_tokens": out.estimated_tokens,
        "enabled_at": out.enabled_at,
        "origin": out.origin,
        "forked_from_skill_id": out.forked_from_skill_id,
        "assigned_agent_count": out.assigned_agent_count,
        "skill_version": out.skill_version,
        "tags": out.tags,
        "skill_source": out.skill_source,
    }


PLUGIN_ID_REFUSED = "plugin_id must be a UUID"


def _as_uuid(raw: Any) -> Optional[UUID]:
    """``raw`` as a UUID, or None when it is not one."""
    try:
        return UUID(str(raw))
    except ValueError:
        return None


@a_keys_install(INSTALL_PLUGIN)  # PRD-299 Wave 3: a key's install, after a person's yes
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
        plugin_uuid = _as_uuid(plugin_id)
        if plugin_uuid is None:
            return {"success": False, "error": PLUGIN_ID_REFUSED}
        query = query.filter(MarketplacePlugin.id == plugin_uuid)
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


def _first_by_name(query: Any) -> Any:
    """The first skill of ``query`` by name, then id: the same one on every call."""
    from core.models.core import Skill

    return next(iter(query.order_by(Skill.name, Skill.id).limit(1).all()), None)


def _marketplace_skill(db: Session, skill_id: Any, skill_name: Any) -> Any:
    """The Marketplace skill a call names: by id; else by its exact name; else the
    first whose name holds the words as written, by name then id."""
    from core.models.core import Skill

    query = db.query(Skill).filter(Skill.workspace_id.is_(None))
    if skill_id:
        return query.filter(Skill.id == skill_id).first()
    name = str(skill_name)
    exact = _first_by_name(query.filter(Skill.name == name))
    if exact is not None:
        return exact
    return _first_by_name(query.filter(Skill.name.ilike(_contains(name), escape=LIKE_ESCAPE)))


@a_keys_install(INSTALL_SKILL)  # PRD-299 Wave 3: a key's install of an approved skill, after a person's yes
async def install_skill(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Enable a marketplace skill for this workspace."""
    from core.models.marketplace_plugins import WorkspaceEnabledSkill

    skill_id = params.get("skill_id")
    skill_name = params.get("skill_name")

    if not skill_id and not skill_name:
        return {"success": False, "error": "Provide skill_id or skill_name"}

    skill = _marketplace_skill(db, skill_id, skill_name)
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
