from typing import AbstractSet, Any, Dict, List, Optional
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, joinedload, subqueryload
from sqlalchemy import and_, or_, func, text
from sqlalchemy.exc import SQLAlchemyError
import logging

from core.database.database import get_db
from core.utils.background_tasks import launch_guarded, on_the_event_loop
from services.agent_availability import with_unavailable
from core.models import Agent, Skill, Pattern, agent_skills
# New cache tables (rewrite)
from core.models.composio_cache import AgentAppAssignment, ComposioAppCache
# Plugin assignment models
from core.models.marketplace_plugins import AgentAssignedPlugin, MarketplacePlugin
# The workspace's connected apps and an agent's own (what a save may assign: PRD-286 §4.2)
from core.composio.workspace_apps import active_app_names, agent_assigned_apps
from services.new_agent_start import new_agent_model_within_limit  # PRD-287 D23, US-401, US-404
from core.models import (
    AgentCreate, AgentUpdate, AgentResponse,
    SkillCreate, SkillUpdate, SkillResponse,
    AgentStatus, AgentType
)
# Import hybrid auth (supports both Clerk JWT and API key)
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.auth.dependencies import RequestContext
from core.workspaces.audit_capture import changes_to
from api.agent_session_tools import AgentDetailResponse, agent_detail, reject_unknown_tool_groups, requested_groups, skill_gaps
from services.dashboards.telemetry.agent_datasources import canonicalize_telemetry_datasources_configuration

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/agents", tags=["agents"])


def _reject_invalid_runtime(configuration, *, previous=None) -> None:
    """PRD-234 S1a: validate the runtime fields of an agent configuration.

    ``runtime: cli`` (session mode) needs ``CLI_RUNTIME_ENABLED`` (local edition
    only), a known provider and a CLI-shaped model — an OpenRouter id on a session
    agent is rejected here, not discovered at dispatch (PRD-223). API agents pass
    untouched.
    """
    from config import config as _cfg
    from consumers.chatbot.lean_request import allow_list_errors
    from consumers.chatbot.lean_turn import profile_errors
    from core.security.memory_audience import AUDIENCE_KEY, audience_errors
    from modules.memory.memory_profiles import slug_errors
    from modules.tools.partner.offer import partner_pack_errors
    from services.dashboards.telemetry.agent_datasources import telemetry_datasource_list_errors
    from services.module_host.agent_modules import module_list_errors
    from core.cli_runtime import validate_runtime_configuration

    reject_unknown_tool_groups(configuration)  # #942: an unknown session tool group is a 422
    errors = validate_runtime_configuration(
        configuration, cli_enabled=bool(getattr(_cfg, "CLI_RUNTIME_ENABLED", False))
    ) + profile_errors(configuration) + allow_list_errors(configuration) + slug_errors(configuration) \
        + audience_errors((configuration or {}).get(AUDIENCE_KEY), f"configuration.{AUDIENCE_KEY}")  # Waves 2, 4
    errors = errors + partner_pack_errors(configuration)  # PRD-275: partner_packs is a list of pack names
    errors = errors + module_list_errors(configuration, previous=previous)  # PRD-297 US-101
    errors = errors + telemetry_datasource_list_errors(configuration, previous=previous)  # PRD-311 D1
    if errors:
        raise HTTPException(status_code=400, detail={"errors": errors})


def _reject_unavailable_modules(db: Session, workspace_id: Any, configuration: Any, previous: Any = None) -> None:
    """PRD-297 §5.1 (US-101): refuse choosing any module that is not currently on in the workspace."""
    from services.module_host.agent_modules import workspace_module_errors

    errors = workspace_module_errors(db, workspace_id, configuration, previous=previous)
    if errors:
        raise HTTPException(status_code=400, detail={"errors": errors})


def _reject_unavailable_telemetry_datasources(
    db: Session,
    ctx: RequestContext,
    configuration: Any,
    previous: Any = None,
) -> None:
    """PRD-311 D1: require workspace:manage to add new telemetry_datasources and verify each is enabled."""
    from core.auth.workspace_permission import workspace_permission_granted
    from services.dashboards.telemetry.agent_datasources import (
        added_telemetry_datasources,
        workspace_telemetry_datasource_errors,
    )

    added = added_telemetry_datasources(configuration, previous=previous)
    if added and not workspace_permission_granted(db, ctx, "workspace:manage"):
        raise HTTPException(
            status_code=403,
            detail="Permission denied: workspace:manage is required to grant telemetry datasources to an agent.",
        )
    errors = workspace_telemetry_datasource_errors(db, ctx.workspace_id, configuration, previous=previous)
    if errors:
        raise HTTPException(status_code=400, detail={"errors": errors})


# ------------------------------------------------------------------
# PRD-64: Semantic embedding helper (fire-and-forget)
# ------------------------------------------------------------------

def _reindex_agent_embedding(agent: Agent, db: Session) -> None:
    """Trigger semantic re-embedding for a single agent in background.

    Creates its own DB session to avoid lifecycle issues with the request session.
    Non-blocking: failures are logged but never bubble up to the API caller.
    The embed runs on the event loop whether the route runs there or in the
    threadpool (F105); with no loop at all (a script) nothing is re-embedded.
    """
    import asyncio

    agent_id = agent.id  # Capture before session closes (and here, never on the loop's thread)

    async def _do_embed():
        from core.database.database import SessionLocal
        _db = SessionLocal()
        try:
            from core.routing.semantic_indexer import embed_agent
            _agent = _db.query(Agent).get(agent_id)
            if _agent:
                await embed_agent(_agent, _db)
        except Exception:
            logger.warning("[semantic] Background embed failed for agent %d", agent_id, exc_info=True)
        finally:
            _db.close()

    def _start() -> None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return  # no loop (a script): nothing is re-embedded, as before
        launch_guarded(_do_embed(), subsystem="agents", operation="reindex_embedding", agent_id=agent_id)

    on_the_event_loop(_start)


def _stable_tool_id(name: str) -> int:
    """Match frontend stableId() hash (negative int)."""
    h = 0
    for ch in (name or ""):
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
        # convert to signed 32-bit
        if h & 0x80000000:
            h = -((~h + 1) & 0xFFFFFFFF)
    if h == 0:
        return -1
    return -abs(int(h))


def _fetch_attachable_skills(db: Session, skill_ids: List[int], ctx: RequestContext) -> List["Skill"]:
    """Resolve skill ids to rows the caller may attach (PRD-191 S5, Sec §3.2.a).

    Visibility parity with api/skills.py: global (workspace_id IS NULL) or
    own-workspace skills only — a foreign workspace's private skill is
    reported exactly like a nonexistent id, never silently attached (and thus
    never prompt-injected into the caller's agent).
    """
    from api.skills import _skill_visible_to

    rows = db.query(Skill).filter(
        Skill.id.in_(skill_ids),
        Skill.is_active == True  # noqa: E712
    ).all()
    visible = [sk for sk in rows if _skill_visible_to(sk, ctx)]
    if len(visible) != len(skill_ids):
        found_ids = {sk.id for sk in visible}
        missing_ids = [sid for sid in skill_ids if sid not in found_ids]
        raise HTTPException(status_code=404, detail=f"Skills not found: {missing_ids}")
    return visible


def _assigned_by_user_id(ctx: RequestContext) -> Optional[int]:
    """
    `agent_app_assignments.assigned_by` is an INTEGER in Postgres.
    Our RequestContext `user.id` is currently a Clerk user id string (e.g. "user_..."),
    so we must never write it into this column.
    """
    try:
        raw = getattr(getattr(ctx, "user", None), "id", None)
        if raw is None:
            return None
        # Only accept numeric values
        return int(raw)
    except Exception:
        return None


def _resolve_tool_ids_to_app_names(db: Session, ctx: RequestContext, tool_ids: List[int],
                                   agent_id: Optional[int] = None) -> List[str]:
    """Resolve incoming tool IDs (ComposioAppCache.id or frontend stable hash) into app_name strings.

    A save may assign an app the workspace has connected (``active``), or one this agent
    already has assigned and switched on (PRD-286 §4.2): an installed agent saved before its
    apps are connected keeps them. A new agent (no ``agent_id``) may be given connected apps only.
    """
    if not tool_ids:
        return []
    allowed = active_app_names(db, ctx.workspace_id) | agent_assigned_apps(db, agent_id)
    if not allowed:
        return []
    id_to_app: Dict[int, str] = {_stable_tool_id(app_name): app_name for app_name in allowed}
    cached_apps = db.query(ComposioAppCache).filter(ComposioAppCache.app_name.in_(sorted(allowed))).all()
    for a in cached_apps:
        id_to_app[int(a.id)] = a.app_name

    resolved: List[str] = []
    for tid in tool_ids:
        app_name = id_to_app.get(int(tid))
        if app_name and app_name not in resolved:
            resolved.append(app_name)
    return resolved


def _normalize_tags(raw_tags) -> List[str]:
    """Normalize incoming tags into a list of unique, lower-trimmed strings."""
    if raw_tags is None:
        return []
    items: List[str] = []
    if isinstance(raw_tags, str):
        items = [segment.strip() for segment in raw_tags.split(',')]
    elif isinstance(raw_tags, (list, tuple, set)):
        for value in raw_tags:
            if isinstance(value, str):
                items.extend([segment.strip() for segment in value.split(',')])
    else:
        return []

    # Deduplicate while preserving order
    seen = set()
    normalized = []
    for item in items:
        if not item:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(item)
    return normalized


def _session_tool_gaps(agent: Agent, groups: Optional[List[str]] = None) -> Optional[List[Dict[str, Any]]]:
    """PRD-245 S1.5 / #942: the platform tools this agent's skills name that its sessions
    cannot call, given its tool groups (``groups`` previews others), each ``kind: "skill"``.
    A list for EVERY agent, so the page warns before a switch to cli; ``None`` only when it
    cannot be computed: a form field is never worth a 500."""
    try:
        return [{**gap, "kind": "skill"} for gap in skill_gaps(agent, groups)]
    except Exception:  # noqa: BLE001 — logged; the form renders without the gaps
        logger.exception("session tool gaps unavailable for agent %s", getattr(agent, "id", "?"))
        return None


def completed_task_counts(db: Session, agent_ids: List[int]) -> Dict[int, int]:
    """How many board tickets each of these agents actually finished.

    ``agents.performance_metrics`` is a JSON counter somebody has to remember to
    write, and night 1 (2026-09-18) found it last written on 2026-09-08: the
    roster showed 0 tasks completed for every agent while ``board_tasks`` held
    OPS 20, NEWSROOM 13, WRITER 10 and so on for that same night. One query for
    the whole roster, so the list endpoint stays a single round trip.
    """
    if not agent_ids:
        return {}
    try:
        rows = db.execute(
            text("""
                SELECT assigned_agent_id AS agent_id, COUNT(*) AS completed
                FROM board_tasks
                WHERE assigned_agent_id = ANY(:agent_ids) AND status = 'done'
                GROUP BY assigned_agent_id
            """),
            {"agent_ids": list(agent_ids)},
        ).fetchall()
    except Exception:  # noqa: BLE001 — a roster must render without its counts
        logger.warning("[agents] completed-task counts unavailable", exc_info=True)
        return {}
    return {int(row.agent_id): int(row.completed) for row in rows}


def _build_agent_tools_and_mode(
    agent: Agent, db: Session, connected: AbstractSet[str]
) -> tuple[List[Dict[str, Any]], str]:
    """Active tool assignments (agent_app_assignments) plus PRD-318 US-302.4 ``app_access_mode``
    from a single query on ``agent_app_assignments`` (no extra round-trip per agent).

    Active rows are enriched from the Composio app cache and marked ``connected`` when the
    CALLER's workspace has the app connected (PRD-286 §4.2). Any EXTERNAL row (active or
    inactive) means the agent was explicitly configured (``'selected'``); no EXTERNAL rows
    means it inherits every connected app (``'all'``).
    """
    all_rows = (
        db.query(AgentAppAssignment)
        .filter(AgentAppAssignment.agent_id == agent.id)
        .all()
    )
    has_external = any(
        getattr(a, "app_type", "EXTERNAL") == "EXTERNAL" and str(getattr(a, "app_name", "") or "").strip()
        for a in all_rows
    )
    mode = "selected" if has_external else "all"
    assignments = [a for a in all_rows if getattr(a, "is_active", True)]
    if not assignments:
        return [], mode
    app_names = [a.app_name.upper() for a in assignments if a.app_name]
    cache = {
        a.app_name: a
        for a in db.query(ComposioAppCache).filter(ComposioAppCache.app_name.in_(app_names)).all()
    }
    tools = []
    for assignment in assignments:
        app_name = (assignment.app_name or "").upper()
        cached = cache.get(app_name)
        tools.append({
            "id": cached.id if cached else None,
            "assignment_id": assignment.id,
            "name": app_name,
            "description": (cached.description if cached else "") or "",
            "provider": "Composio" if cached else None,
            "category": ((cached.categories or [None])[0] if cached else None),
            "icon": cached.logo_url if cached else None,
            "permissions": {},
            "configuration": assignment.config or {},
            "assigned_at": assignment.assigned_at,
            "connected": app_name in connected,
        })
    return tools, mode


def _build_agent_tools_list(agent: Agent, db: Session, connected: AbstractSet[str]) -> List[Dict[str, Any]]:
    """Back-compat helper returning only the active tools list."""
    tools, _ = _build_agent_tools_and_mode(agent, db, connected)
    return tools


def _build_agent_plugins_list(agent: Agent, db: Session) -> List[Dict[str, Any]]:
    """Assigned marketplace plugins, from the eager-loaded relationship or a fallback query."""
    assigned_plugins = getattr(agent, 'assigned_plugins', None)
    if assigned_plugins is None:
        assigned_plugins = (
            db.query(AgentAssignedPlugin)
            .filter(AgentAssignedPlugin.agent_id == agent.id)
            .all()
        )
    plugins = []
    for ap in assigned_plugins or []:
        mp = getattr(ap, 'plugin', None)
        if mp is None:
            # Relationship not loaded — single fallback query
            mp = db.query(MarketplacePlugin).filter(MarketplacePlugin.id == ap.plugin_id).first()
        if mp:
            plugins.append({
                "plugin_id": str(mp.id),
                "slug": mp.slug,
                "name": mp.name,
                "version": mp.version,
                "description": mp.description or "",
                "skills_count": mp.skills_count or 0,
                "commands_count": mp.commands_count or 0,
            })
    return plugins


def _configuration_without_tags(agent: Agent) -> Dict[str, Any]:
    """Read-time legacy cleanup: agent.tags is the single source of truth, so a copy of the
    configuration without any ``tags`` key it still carries."""
    configuration = agent.configuration.copy() if agent.configuration else {}
    if "tags" in configuration:
        configuration.pop("tags", None)
        logger.debug(f"Removed legacy tags from configuration for agent {agent.id}")
    return configuration


def _build_agent_response(agent: Agent, db: Session, *, connected: AbstractSet[str],
                          tasks_completed: Optional[int] = None) -> AgentResponse:
    """Build agent response with skills, tools, and plugins (``connected``: see ``_build_agent_tools_list``)"""
    # PRD-15: Debug logging for model_config
    logger.debug(f"Agent {agent.id} model_config: {getattr(agent, 'model_config', None)}")

    tools, mode = _build_agent_tools_and_mode(agent, db, connected)
    plugins = _build_agent_plugins_list(agent, db)

    configuration = _configuration_without_tags(agent)

    return AgentResponse(
        id=agent.id,
        public_id=str(agent.public_id) if getattr(agent, 'public_id', None) else None,
        name=agent.name,
        description=agent.description,
        job_title=getattr(agent, 'job_title', None),
        # #831: previously only GET /api/agents/org-chart returned these.
        team=getattr(agent, 'team', None),
        reports_to_id=getattr(agent, 'reports_to_id', None),
        agent_type=agent.agent_type,
        status=agent.status,
        configuration=configuration,
        skills=[SkillResponse(
            id=skill.id,
            name=skill.name,
            description=skill.description,
            skill_type=skill.skill_type,
            category=getattr(skill, 'category', None) or skill.skill_type,  # Fallback to skill_type if category missing
            is_active=skill.is_active,
            created_at=skill.created_at,
            updated_at=skill.updated_at
        ).model_dump() for skill in agent.skills] if agent.skills else [],
        tools=tools,
        app_access_mode=mode,
        plugins=plugins,
        tags=_normalize_tags(agent.tags) if getattr(agent, 'tags', None) else [],
        created_at=agent.created_at,
        updated_at=agent.updated_at or agent.created_at,
        # The stale JSON counter, with the real number laid over it when the
        # caller derived one from board_tasks (CLAUDE.md §5: one source of truth).
        performance_metrics=(
            {**(agent.performance_metrics or {}), "tasks_completed": tasks_completed}
            if tasks_completed is not None else (agent.performance_metrics or {})
        ),
        created_by=agent.created_by,
        agent_model_config=getattr(agent, 'model_config', None),  # PRD-15: Include model config (field renamed to agent_model_config)
        model_usage_stats=getattr(agent, 'model_usage_stats', None),  # PRD-54: LLM usage stats
        # PRD-67: System agent fields
        is_system_agent=getattr(agent, 'is_system_agent', False) or False,
        slug=getattr(agent, 'slug', None),
        session_tool_gaps=_session_tool_gaps(agent),
        required_role=getattr(agent, 'required_role', None),
        marketplace_category=getattr(agent, 'marketplace_category', None),
)

# SPECIFIC ROUTES FIRST (before {agent_id})
@router.get("/types")
async def get_agent_types(ctx: RequestContext = Depends(get_request_context_hybrid)):
    """Get available agent types"""
    return {
        "data": [
            "code_architect", 
            "security_expert", 
            "performance_optimizer",
            "data_analyst", 
            "infrastructure_manager", 
            "custom", 
            "system", 
            "specialized"
        ],
        "descriptions": {
            "code_architect": "Designs and reviews code architecture",
            "security_expert": "Performs security analysis and audits", 
            "performance_optimizer": "Optimizes system performance",
            "data_analyst": "Analyzes data and generates insights",
            "infrastructure_manager": "Manages infrastructure and deployments",
            "custom": "Custom agent configuration",
            "system": "System-level operations",
            "specialized": "Specialized domain expertise"
        }
    }

@router.get("/stats")
def get_agent_stats(ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)):
    """Get comprehensive agent statistics"""
    try:
        # Filter by workspace
        total_agents = db.query(func.count(Agent.id)).filter(Agent.workspace_id == ctx.workspace_id).scalar() or 0
        active_agents = db.query(func.count(Agent.id)).filter(Agent.workspace_id == ctx.workspace_id, Agent.status == "active").scalar() or 0
        inactive_agents = db.query(func.count(Agent.id)).filter(Agent.workspace_id == ctx.workspace_id, Agent.status == "inactive").scalar() or 0
        
        # Get agent counts by type (filtered by workspace)
        agent_types = {}
        for agent_type in AgentType:
            count = db.query(func.count(Agent.id)).filter(Agent.workspace_id == ctx.workspace_id, Agent.agent_type == agent_type.value).scalar() or 0
            agent_types[agent_type.value] = count
        
        return {
            "total_agents": total_agents,
            "active_agents": active_agents,
            "inactive_agents": inactive_agents,
            "agents_by_type": agent_types,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.error(f"Error getting agent stats: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

def _refuse_past_the_agent_limit(db: Session, workspace_id: Any, adding: int = 1) -> None:
    """F200: an agent past the plan's limit is refused before anything is created."""
    from services.agent_quota import AGENT_LIMIT_STATUS, agent_limit_refusal

    refusal = agent_limit_refusal(db, workspace_id, adding)
    if refusal:
        raise HTTPException(status_code=refusal.get("http_status", AGENT_LIMIT_STATUS), detail=refusal["message"])


def _resolve_agent_org_fields(db: Session, workspace_id: Any, agent_data: AgentCreate) -> tuple:
    """#831: validate a new agent's ``team``/``reports_to_id`` — same rule the
    tool handler uses (``services.agent_org_fields``). 422 on a rule violation."""
    from services.agent_org_fields import AgentOrgFieldError, normalized_team_or_none, validate_manager

    try:
        clean_team = normalized_team_or_none(agent_data.team)
        manager_id = validate_manager(db, workspace_id, agent_id=None, reports_to_id=agent_data.reports_to_id)
    except AgentOrgFieldError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return clean_team, manager_id


def _seed_inactive_app_row(db: Session, ctx: RequestContext, agent_id: int) -> None:
    seed_app = (sorted(active_app_names(db, ctx.workspace_id)) or ["__NONE__"])[0]
    db.add(AgentAppAssignment(
        agent_id=agent_id, app_name=seed_app, app_type="EXTERNAL",
        assigned_by=_assigned_by_user_id(ctx), is_active=False, priority=0, config={},
    ))


def _apply_desired_apps(
    db: Session,
    ctx: RequestContext,
    agent_id: int,
    current_map: Dict[str, AgentAppAssignment],
    desired_set: set[str],
) -> None:
    if desired_set and "__NONE__" in current_map:
        db.delete(current_map.pop("__NONE__"))
    for app_name, row in current_map.items():
        if app_name not in desired_set:
            row.is_active = False
    for app_name in desired_set:
        if app_name in current_map:
            current_map[app_name].is_active = True
        else:
            db.add(AgentAppAssignment(
                agent_id=agent_id, app_name=app_name, app_type="EXTERNAL",
                assigned_by=_assigned_by_user_id(ctx), is_active=True, priority=0, config={},
            ))


def _sync_agent_tool_assignments(
    db: Session,
    ctx: RequestContext,
    agent: Agent,
    tool_ids: Optional[List[int]],
    app_access_mode: Optional[str] = None,
) -> None:
    """Reconcile ``agent_app_assignments`` with ``tool_ids`` and ``app_access_mode`` (PRD-318 US-302.4 D1).

    - ``app_access_mode == 'all'`` deletes EXTERNAL assignment rows so the agent inherits every connected app.
    - ``app_access_mode == 'selected'`` with no ticked apps keeps/creates one inactive EXTERNAL row so the
      agent is explicitly opted out of inheritance (all-off state) without migrating existing rows.
    """
    if app_access_mode is not None and app_access_mode not in ("all", "selected"):
        raise HTTPException(status_code=422, detail="app_access_mode must be 'all' or 'selected'.")

    if app_access_mode == "all":
        db.query(AgentAppAssignment).filter(
            AgentAppAssignment.agent_id == agent.id,
            AgentAppAssignment.app_type == "EXTERNAL",
        ).delete(synchronize_session=False)
        return

    current = (
        db.query(AgentAppAssignment)
        .filter(AgentAppAssignment.agent_id == agent.id, AgentAppAssignment.app_type == "EXTERNAL")
        .all()
    )
    current_map = {c.app_name.upper(): c for c in current if c.app_name}

    if tool_ids is None:
        if app_access_mode == "selected" and not current_map:
            _seed_inactive_app_row(db, ctx, agent.id)
        return

    desired_set = {a.upper() for a in _resolve_tool_ids_to_app_names(db, ctx, tool_ids, agent.id)}
    _apply_desired_apps(db, ctx, agent.id, current_map, desired_set)
    if app_access_mode == "selected" and not desired_set and not current_map:
        _seed_inactive_app_row(db, ctx, agent.id)


def _add_agent_tool_assignments(db: Session, ctx: RequestContext, agent_id: int, tool_ids: List[int]) -> None:
    """Create active tool assignments (agent_app_assignments) for a newly created agent."""
    desired_apps = _resolve_tool_ids_to_app_names(db, ctx, tool_ids)
    for app_name in desired_apps:
        db.add(
            AgentAppAssignment(
                agent_id=agent_id,
                app_name=app_name,
                app_type="EXTERNAL",
                assigned_by=_assigned_by_user_id(ctx),
                is_active=True,
                priority=0,
                config={},
            )
        )


def _apply_agent_org_update(db: Session, workspace_id: Any, agent: Agent, agent_update: AgentUpdate) -> None:
    """#831: validate and apply a ``team``/``reports_to_id`` edit in place —
    same rule the tool handler uses (``services.agent_org_fields``). 422 on a
    rule violation (cross-workspace manager, self-report, or a cycle)."""
    from services.agent_org_fields import AgentOrgFieldError, normalized_team_or_none, validate_manager

    try:
        if agent_update.team is not None:
            agent.team = normalized_team_or_none(agent_update.team)
        if agent_update.reports_to_id is not None:
            agent.reports_to_id = validate_manager(
                db, workspace_id, agent_id=agent.id, reports_to_id=agent_update.reports_to_id,
            )
    except AgentOrgFieldError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/bulk", response_model=List[AgentResponse], dependencies=[Depends(require_workspace_permission("agents:create"))])
def create_agents_bulk(agents: List[AgentCreate], ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)):
    """Create multiple agents at once"""
    try:
        created_agents = []
        # F200: the plan's agent limit, for the whole batch, before any is created.
        _refuse_past_the_agent_limit(db, ctx.workspace_id, adding=len(agents))

        for agent_data in agents:
            _reject_invalid_runtime(agent_data.configuration)  # PRD-234 S1a
            _reject_unavailable_modules(db, ctx.workspace_id, agent_data.configuration)  # PRD-297 US-101
            _reject_unavailable_telemetry_datasources(db, ctx, agent_data.configuration)  # PRD-311 D1
            tags = _normalize_tags(getattr(agent_data, 'tags', None))
            # Check if agent with this name already exists in workspace
            existing = db.query(Agent).filter(Agent.workspace_id == ctx.workspace_id, Agent.name == agent_data.name).first()
            if existing:
                raise HTTPException(status_code=400, detail=f"Agent with name '{agent_data.name}' already exists")
            
            # Create agent with workspace
            agent = Agent(
                name=agent_data.name,
                description=agent_data.description,
                agent_type=agent_data.agent_type,
                configuration=canonicalize_telemetry_datasources_configuration(agent_data.configuration or {}),
                model_config=new_agent_model_within_limit(db, ctx.workspace_id),  # Auto's model, inside the limit
                tags=tags,
                workspace_id=ctx.workspace_id,
                created_by="api"
            )

            db.add(agent)
            db.flush()  # Get the ID

            # Add skills if provided (PRD-191 S5: visibility-gated)
            if agent_data.skill_ids:
                skills = _fetch_attachable_skills(db, agent_data.skill_ids, ctx)
                agent.skills.extend(skills)
            
            # Note: agent.tags is the single source of truth for tags.
            # Tags are NOT stored in agent.configuration to avoid duplicate state.
            # Legacy clients reading tags from configuration should migrate to use agent.tags.
            
            created_agents.append(agent)
        
        db.commit()

        # Refresh and build responses
        result = []
        connected = active_app_names(db, ctx.workspace_id)  # the caller's workspace (PRD-286 §4.2)
        for agent in created_agents:
            db.refresh(agent)
            # PRD-64: Trigger semantic embedding (non-blocking)
            _reindex_agent_embedding(agent, db)
            agent_with_skills = db.query(Agent).options(joinedload(Agent.skills)).filter(Agent.id == agent.id).first()
            result.append(_build_agent_response(agent_with_skills, db, connected=connected))

        return result
        
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Error creating bulk agents: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/", response_model=AgentResponse, dependencies=[Depends(require_workspace_permission("agents:create"))])
def create_agent(agent_data: AgentCreate, ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)):
    """Create a new agent with enhanced fields; it starts on the workspace's default model (PRD-287 D23)."""
    try:
        logger.info(f"🔧 Creating agent: {agent_data.name} in workspace {ctx.workspace_id}, tool_ids: {agent_data.tool_ids}")
        
        # Check if agent name already exists in workspace
        existing = db.query(Agent).filter(Agent.workspace_id == ctx.workspace_id, Agent.name == agent_data.name).first()
        if existing:
            raise HTTPException(status_code=400, detail="Agent with this name already exists")
        _refuse_past_the_agent_limit(db, ctx.workspace_id)  # F200 (night 6: #330 made past the limit)
        
        tags = _normalize_tags(agent_data.tags if hasattr(agent_data, 'tags') else None)
        _reject_invalid_runtime(agent_data.configuration)  # PRD-234 S1a
        _reject_unavailable_modules(db, ctx.workspace_id, agent_data.configuration)  # PRD-297 US-101
        _reject_unavailable_telemetry_datasources(db, ctx, agent_data.configuration)  # PRD-311 D1
        clean_team, manager_id = _resolve_agent_org_fields(db, ctx.workspace_id, agent_data)  # #831

        # Create agent with workspace
        from uuid import uuid4 as _uuid4
        agent = Agent(
            public_id=_uuid4(),
            name=agent_data.name,
            description=agent_data.description,
            job_title=getattr(agent_data, 'job_title', None),
            team=clean_team,
            reports_to_id=manager_id,
            agent_type=agent_data.agent_type,
            configuration=canonicalize_telemetry_datasources_configuration(agent_data.configuration or {}),
            model_config=new_agent_model_within_limit(db, ctx.workspace_id),  # Auto's model, inside the limit
            marketplace_category=getattr(agent_data, 'marketplace_category', None),
            tags=tags,
            workspace_id=ctx.workspace_id,
            created_by="api"
        )
        
        db.add(agent)
        db.flush()  # Get the ID
        # Add skills if provided (PRD-191 S5: visibility-gated)
        if agent_data.skill_ids:
            skills = _fetch_attachable_skills(db, agent_data.skill_ids, ctx)
            agent.skills.extend(skills)

        # Note: agent.tags is the single source of truth for tags.
        # Tags are NOT stored in agent.configuration to avoid duplicate state.
        # Legacy clients reading tags from configuration should migrate to use agent.tags.
        
        # Add tools (NEW: agent_app_assignments)
        if agent_data.tool_ids:
            _add_agent_tool_assignments(db, ctx, agent.id, agent_data.tool_ids)

        db.commit()
        db.refresh(agent)

        # PRD-64: Trigger semantic embedding (non-blocking)
        _reindex_agent_embedding(agent, db)

        # Load skills and tools for response
        agent_with_skills_and_tools = db.query(Agent).options(
            joinedload(Agent.skills),
        ).filter(Agent.id == agent.id).first()

        return _build_agent_response(agent_with_skills_and_tools, db, connected=active_app_names(db, ctx.workspace_id))

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Error creating agent: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

def _list_agents_scope(ctx: RequestContext):
    """The roster's scope: the workspace's agents, or them and the system agents the caller's role sees."""
    # PRD-67: Build a single unified query covering workspace agents
    # AND visible system agents, so filters and pagination apply to all.
    user_role = getattr(ctx.user, "system_role", "user") if ctx.user else "user"
    _ROLE_HIERARCHY = {"super_admin": {"super_admin", "admin"}, "admin": {"admin"}}
    visible_roles = _ROLE_HIERARCHY.get(user_role, set())

    # Base scope: workspace agents OR visible system agents
    workspace_predicate = Agent.workspace_id == ctx.workspace_id
    if visible_roles:
        system_predicate = and_(
            Agent.is_system_agent.is_(True),
            Agent.status == "active",
            or_(Agent.required_role.is_(None), Agent.required_role.in_(visible_roles)),
        )
        return or_(workspace_predicate, system_predicate)
    return workspace_predicate


def _list_agents_filtered(query, status: Optional[AgentStatus], agent_type: Optional[AgentType],
                          search: Optional[str]):
    """The roster query with the list's filters applied, to workspace and system agents alike."""
    # Apply filters uniformly to all agents (workspace + system)
    if status:
        query = query.filter(Agent.status == status.value)

    if agent_type:
        query = query.filter(Agent.agent_type == agent_type.value)

    if search:
        search_filter = or_(
            Agent.name.ilike(f"%{search}%"),
            Agent.description.ilike(f"%{search}%")
        )
        query = query.filter(search_filter)
    return query


@router.get("/", response_model=List[AgentResponse])
@with_unavailable  # F244: an agent that can't run now says why
def list_agents(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    status: Optional[AgentStatus] = None,
    agent_type: Optional[AgentType] = None,
    search: Optional[str] = None,
    include_workspace_system: bool = Query(
        False,
        description=(
            "When true, include the workspace's system agents (e.g. Auto) in "
            "the result set. Used by task assignee pickers so Auto can be "
            "assigned work without being shown in the main Roster."
        ),
    ),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """List agents with enhanced filtering and pagination"""
    try:
        scope_filter = _list_agents_scope(ctx)

        query = (
            db.query(Agent)
            .options(joinedload(Agent.skills), subqueryload(Agent.assigned_plugins))
            .filter(scope_filter)
            .filter(Agent.agent_type != "ephemeral")  # defensive: keep any legacy ephemeral clone rows out of the roster (their creator was retired, no new ones are made)
        )

        # By default hide per-workspace system agents (Auto) from the Roster —
        # they are managed in Settings > Orchestrator. Assignee pickers pass
        # ``include_workspace_system=true`` so Auto is selectable as a task
        # owner without being listed alongside regular agents.
        if not include_workspace_system:
            query = query.filter(
                ~and_(Agent.is_system_agent.is_(True), Agent.workspace_id.isnot(None))
            )

        query = _list_agents_filtered(query, status, agent_type, search)

        # Deduplicate by id (system agents with workspace_id=NULL won't overlap,
        # but guard against edge cases) and apply pagination
        query = query.distinct(Agent.id)
        agents = query.offset(skip).limit(limit).all()

        completed = completed_task_counts(db, [a.id for a in agents])
        connected = active_app_names(db, ctx.workspace_id)  # once per list (PRD-286), never per agent
        return [
            _build_agent_response(agent, db, tasks_completed=completed.get(agent.id, 0), connected=connected)
            for agent in agents
        ]
        
    except Exception as e:
        logger.error(f"Error listing agents: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/org-chart")
def get_org_chart(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Get agents organized as an org-chart hierarchy tree.

    Returns nodes (one per agent), edges (reports_to relationships),
    and a distinct team list for grouping in the UI. The chart is
    ``services.agent_org_chart.org_chart``, the one platform_get_agent_org_chart reads.
    """
    try:
        from services.agent_org_chart import org_chart

        return {"success": True, **org_chart(db, ctx.workspace_id)}
    except Exception as e:
        logger.error(f"Org chart query error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/{agent_id}/status")
def get_agent_status(agent_id: int, ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)):
    """Get current status of a specific agent"""
    try:
        agent = db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == ctx.workspace_id).first()
        if not agent:
            raise HTTPException(status_code=404, detail="Agent not found")
            
        return {
            "agent_id": agent_id,
            "name": agent.name,
            "status": agent.status,
            "agent_type": agent.agent_type,
            "created_at": agent.created_at.isoformat() if agent.created_at else None,
            "updated_at": agent.updated_at.isoformat() if agent.updated_at else None,
            "configuration": agent.configuration or {}
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting agent status: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/{agent_id:int}", response_model=AgentDetailResponse)
async def get_agent(agent_id: int, groups: Optional[str] = Query(None), ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)):
    """An agent with skills, tools and its session tool groups; ``?groups=a,b`` previews others (#942)"""
    try:
        preview = requested_groups(groups)  # 422 on an unknown id
        agent = (
            db.query(Agent)
            .options(joinedload(Agent.skills), subqueryload(Agent.assigned_plugins))
            .filter(Agent.id == agent_id, Agent.workspace_id == ctx.workspace_id)
            .first()
        )
        if not agent:
            raise HTTPException(status_code=404, detail="Agent not found")
        built = _build_agent_response(agent, db, connected=active_app_names(db, ctx.workspace_id))
        return await agent_detail(built, agent, db, preview, _session_tool_gaps(agent, preview))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting agent: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/{agent_id}/integrations")
def get_agent_integrations(
    agent_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """PRD-318 US-302.5 (D12): Read-only summary of custom connectors and MCP servers for one agent.

    Accessible to workspace members (including editors) while keeping ``/api/partner-packs`` and
    ``/api/mcp-connectors`` gated on ``workspace:manage``. Returns only names and reachability
    (no addresses, no URLs, no credential IDs).
    """
    from modules.tools.agent_integrations import agent_integrations_summary

    agent = db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == ctx.workspace_id).first()
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")
    return agent_integrations_summary(db, ctx.workspace_id, agent)


@router.get("/{agent_id}/skills")
def get_agent_skills(agent_id: int, ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)):
    """Get skills for a specific agent"""
    try:
        agent = db.query(Agent).options(joinedload(Agent.skills)).filter(Agent.id == agent_id, Agent.workspace_id == ctx.workspace_id).first()
        if not agent:
            raise HTTPException(status_code=404, detail="Agent not found")
        
        skills = [SkillResponse(
            id=skill.id,
            name=skill.name,
            description=skill.description,
            skill_type=skill.skill_type,
            category=getattr(skill, 'category', None) or skill.skill_type,  # Fallback to skill_type if category missing
            is_active=skill.is_active,
            created_at=skill.created_at,
            updated_at=skill.updated_at
        ).model_dump() for skill in agent.skills] if agent.skills else []
        
        return {"data": skills}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting agent skills: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/{agent_id}/skills", dependencies=[Depends(require_workspace_permission("agents:update"))])
def add_agent_skills(agent_id: int, skill_ids: List[int], ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)):
    """Add skills to an agent"""
    try:
        agent = db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == ctx.workspace_id).first()
        if not agent:
            raise HTTPException(status_code=404, detail="Agent not found")
        
        skills = _fetch_attachable_skills(db, skill_ids, ctx)  # PRD-191 S5
        agent.skills.extend(skills)
        db.commit()

        # PRD-64: Trigger semantic embedding (non-blocking)
        _reindex_agent_embedding(agent, db)

        return {"data": {"message": "Skills added successfully", "agent_id": agent_id, "skill_ids": skill_ids}}
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Error adding agent skills: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.delete("/{agent_id}/skills/{skill_id}", dependencies=[Depends(require_workspace_permission("agents:update"))])
def remove_agent_skill(agent_id: int, skill_id: int, ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)):
    """Remove a single skill from an agent"""
    try:
        agent = db.query(Agent).options(joinedload(Agent.skills)).filter(
            Agent.id == agent_id, Agent.workspace_id == ctx.workspace_id
        ).first()
        if not agent:
            raise HTTPException(status_code=404, detail="Agent not found")

        agent.skills = [s for s in agent.skills if s.id != skill_id]
        db.commit()

        _reindex_agent_embedding(agent, db)

        return {"data": {"message": "Skill removed", "agent_id": agent_id, "skill_id": skill_id}}
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Error removing skill from agent: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

def _renamed_to_taken_name(db: Session, workspace_id, agent: Agent, new_name: str) -> bool:
    """True only when ``new_name`` is a real rename AND another agent in the workspace holds it.

    An unchanged name is never re-validated. Legacy data can hold two agents
    with one name (two "Bob"s, 2026-08-29); the old Configure popup sent the
    name on every save, so re-checking it made every save of either agent 400
    "already exists" for the name it had all along (2026-09-03). The agent page
    sends only what changed, but any client may still send the unchanged name.
    """
    if new_name == agent.name:
        return False
    return (
        db.query(Agent)
        .filter(Agent.workspace_id == workspace_id, Agent.name == new_name, Agent.id != agent.id)
        .first()
        is not None
    )


def _update_agent_identity(db: Session, ctx: RequestContext, agent: Agent, agent_update: AgentUpdate) -> None:
    """Who the agent is: name (refused when another agent has it), description, job title,
    team and manager, and status."""
    # Update fields if provided
    if agent_update.name is not None:
        if _renamed_to_taken_name(db, ctx.workspace_id, agent, agent_update.name):
            raise HTTPException(status_code=400, detail="Agent with this name already exists")
        agent.name = agent_update.name
    
    if agent_update.description is not None:
        agent.description = agent_update.description

    if agent_update.job_title is not None:
        # Empty string clears the job title; non-empty stores the trimmed value.
        trimmed = agent_update.job_title.strip()
        agent.job_title = trimmed if trimmed else None

    _apply_agent_org_update(db, ctx.workspace_id, agent, agent_update)  # #831: team / reports_to_id

    if agent_update.status is not None:
        _set_status(db, agent, agent_update.status.value)


def _set_status(db: Session, agent: Agent, new_status: str) -> None:
    """PRD-290 US-103: the one status setter; a status that belongs to the agent's module is a 409, in its words."""
    from services.agent_status import StatusRefused, set_agent_status

    try:
        set_agent_status(db, agent, new_status)
    except StatusRefused as refused:
        raise HTTPException(status_code=409, detail=refused.message) from None


def _update_agent_settings(db: Session, ctx: RequestContext, agent: Agent, agent_update: AgentUpdate) -> None:
    """How the agent works: tags, type, marketplace category, configuration (validated
    merged) and its tools."""
    if agent_update.tags is not None:
        tags = _normalize_tags(agent_update.tags)
        agent.tags = tags
        # Remove tags from configuration if present (cleanup legacy data)
        if agent.configuration and "tags" in agent.configuration:
            config = agent.configuration.copy()
            config.pop("tags", None)
            agent.configuration = config

    # Update agent_type if provided
    if agent_update.agent_type is not None:
        agent.agent_type = agent_update.agent_type

    # Update marketplace_category if provided (used for icon mapping)
    if agent_update.marketplace_category is not None:
        agent.marketplace_category = agent_update.marketplace_category

    # Update configuration if provided
    if agent_update.configuration is not None:
        # Merge with existing configuration (shallow — PRD-234 validates the
        # MERGED result so a runtime/provider/model split across two updates
        # can never leave a cli agent half-configured).
        previous = agent.configuration or {}
        merged = {**previous, **agent_update.configuration}
        _reject_invalid_runtime(merged, previous=previous)  # PRD-234 S1a & PRD-297 US-101
        _reject_unavailable_modules(db, ctx.workspace_id, agent_update.configuration, previous=previous)  # PRD-297
        _reject_unavailable_telemetry_datasources(db, ctx, agent_update.configuration, previous=previous)  # PRD-311 D1
        agent.configuration = canonicalize_telemetry_datasources_configuration(merged)

    # Handle tool updates (NEW: agent_app_assignments + PRD-318 US-302.4 app_access_mode)
    if agent_update.tool_ids is not None or agent_update.app_access_mode is not None:
        _sync_agent_tool_assignments(
            db, ctx, agent, agent_update.tool_ids, app_access_mode=agent_update.app_access_mode,
        )


@router.put("/{agent_id}", response_model=AgentResponse, dependencies=[Depends(require_workspace_permission("agents:update"))])
def update_agent(agent_id: int, agent_update: AgentUpdate, ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)):
    """Update an existing agent"""
    try:
        agent = db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == ctx.workspace_id).first()
        if not agent:
            raise HTTPException(status_code=404, detail="Agent not found")
        
        _update_agent_identity(db, ctx, agent, agent_update)
        _update_agent_settings(db, ctx, agent, agent_update)

        db.commit()
        db.refresh(agent)

        # PRD-64: Trigger semantic embedding (non-blocking)
        _reindex_agent_embedding(agent, db)

        # Load with skills for response
        agent_with_skills = db.query(Agent).options(joinedload(Agent.skills)).filter(Agent.id == agent.id).first()

        return _build_agent_response(agent_with_skills, db, connected=active_app_names(db, ctx.workspace_id))

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Error updating agent: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

def _delete_agent_refuse_if_in_a_playbook(db: Session, workspace_id: Any, agent_id: int) -> None:
    """409 while a Playbook's steps name the agent."""
    # Block delete if any Playbook references this agent in its steps JSON.
    # Playbook steps store agent_id in opaque JSONB (no FK) — without this check,
    # the Playbook will crash with FK violation next time it runs.
    agent_ref = f'[{{"agent_id": {agent_id}}}]'
    playbooks_using_agent = db.execute(
        text(
            "SELECT id, name FROM workflow_recipes "
            "WHERE workspace_id = :workspace_id "
            "AND steps @> CAST(:agent_ref AS jsonb)"
        ),
        {"workspace_id": workspace_id, "agent_ref": agent_ref},
    ).fetchall()
    if playbooks_using_agent:
        names = [r.name for r in playbooks_using_agent]
        raise HTTPException(
            status_code=409,
            detail={
                "message": f"Agent is used by {len(names)} Playbook(s). Reassign or remove the Playbook step(s) first.",
                "playbooks": [{"id": r.id, "name": r.name} for r in playbooks_using_agent],
            },
        )


def _delete_agent_related_rows(db: Session, agent_id: int) -> None:
    """Delete the agent's rows in the tables without CASCADE, each in its own savepoint."""
    # Delete related records first (tables without CASCADE) - use savepoints to handle errors
    # Order matters: delete in correct order to avoid FK violations

    deletions = [
        ("agent_skills", "DELETE FROM agent_skills WHERE agent_id = :agent_id", True),
        ("workflow_agents", "DELETE FROM workflow_agents WHERE agent_id = :agent_id", True),
        # memory_items was dropped by prd187_s5_drop_memory_relics (a 0-row relic);
        # keeping it here as `required` made every agent deletion 500 on a
        # nonexistent table (PRD-209 live-test finding, 2026-08-29).
        ("workflow_executions", "DELETE FROM workflow_executions WHERE agent_id = :agent_id", False),
        # F135 (B66): routing rows name the agent with no ON DELETE; left in place,
        # db.delete(agent) raised IntegrityError and the delete answered 500.
        ("tool_routing_edges", "DELETE FROM tool_routing_edges WHERE agent_id = :agent_id", False),
        ("tool_routing_affinities", "DELETE FROM tool_routing_affinities WHERE agent_id = :agent_id", False),
    ]
    
    for table_name, sql_stmt, required in deletions:
        savepoint = db.begin_nested()  # Create savepoint for this deletion
        try:
            db.execute(text(sql_stmt), {"agent_id": agent_id})
            savepoint.commit()  # Commit savepoint
        except Exception as e:
            savepoint.rollback()  # Rollback savepoint, but keep main transaction
            if required:
                logger.exception(f"Error deleting {table_name} for agent {agent_id}: {e}")
                raise HTTPException(status_code=500, detail="Internal server error") from e
            else:
                logger.warning(f"Error deleting {table_name} for agent {agent_id}: {e}")
                # Continue for optional tables


def _delete_agent_return_tickets(db: Session, agent_id: int, workspace_id: Any) -> list:
    """Send the agent's unfinished tickets back to the inbox; the tickets sent."""
    # The agent's live tickets. board_tasks.assigned_agent_id is ON DELETE
    # SET NULL, so deleting an agent used to leave its work sitting on the
    # board with no owner and nothing said about it (night 1, 2026-09-18 —
    # the rescue was a PATCH the operator had to know to make). Send them
    # back to the inbox, where an unowned ticket belongs, and NAME them in
    # the response so the deletion is not silent.
    orphaned = db.execute(
        text(
            "SELECT id, title, status FROM board_tasks "
            "WHERE assigned_agent_id = :agent_id AND workspace_id = :workspace_id "
            "  AND status NOT IN ('done', 'failed', 'cancelled', 'closed')"
        ),
        {"agent_id": agent_id, "workspace_id": workspace_id},
    ).fetchall()
    if orphaned:
        ids = [r.id for r in orphaned]
        with changes_to(db, "board_tasks", id=ids):
            db.execute(
                text(
                    "UPDATE board_tasks "
                    "SET status = 'inbox', assigned_agent_id = NULL, lease_until = NULL "
                    "WHERE id = ANY(:ids)"
                ),
                {"ids": ids},
            )
    return orphaned


@router.delete("/{agent_id}", dependencies=[Depends(require_workspace_permission("agents:delete"))])
def delete_agent(agent_id: int, ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)):
    """Delete an agent and all related records"""
    try:
        agent = db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == ctx.workspace_id).first()
        if not agent:
            raise HTTPException(status_code=404, detail="Agent not found")

        _delete_agent_refuse_if_in_a_playbook(db, ctx.workspace_id, agent_id)
        _delete_agent_related_rows(db, agent_id)
        orphaned = _delete_agent_return_tickets(db, agent_id, ctx.workspace_id)

        # F049 (night 1): the agent's spend outlives it. llm_usage.agent_id has no
        # foreign key, so its rows would keep an id that names nothing — Analytics
        # showed "Agent #273" for CELLAR. Stamp the name first.
        db.execute(
            text(
                "UPDATE llm_usage SET agent_name = :name "
                "WHERE agent_id = :agent_id AND workspace_id = :workspace_id AND agent_name IS NULL"
            ),
            {"name": agent.name, "agent_id": agent_id, "workspace_id": ctx.workspace_id},
        )

        # Now delete the agent (other relationships have CASCADE)
        db.delete(agent)
        db.commit()

        message = f"Agent {agent_id} deleted successfully"
        if orphaned:
            message += (
                f" — {len(orphaned)} unfinished ticket(s) went back to the inbox "
                "and need a new owner"
            )
        return {
            "message": message,
            "returned_to_inbox": [
                {"id": r.id, "title": r.title, "was": r.status} for r in orphaned
            ],
        }
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Error deleting agent: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


# ------------------------------------------------------------------
# PRD-64: Bulk re-index semantic embeddings
# ------------------------------------------------------------------

@router.post("/reindex-embeddings", dependencies=[Depends(require_workspace_permission("agents:update"))])
async def reindex_embeddings(
    force: bool = Query(False, description="Force re-embed even if text unchanged"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Re-embed all active agents in the workspace for semantic routing.

    Use ``force=true`` to regenerate even when the semantic text hash has not changed.
    """
    try:
        from core.routing.semantic_indexer import embed_workspace_agents

        count = await embed_workspace_agents(ctx.workspace_id, db, force=force)
        total = db.query(Agent).filter(
            Agent.workspace_id == ctx.workspace_id, Agent.status == "active"
        ).count()

        return {
            "embedded": count,
            "total_active": total,
            "force": force,
            "workspace_id": str(ctx.workspace_id),
        }
    except Exception as e:
        logger.error(f"Error reindexing embeddings: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to reindex embeddings")
