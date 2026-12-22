"""Agent CRUD handlers for PlatformActionExecutor."""

import logging
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Session

from modules.tools.discovery.actions_agent_create import AGENT_TYPES, DEFAULT_AGENT_TYPE
from modules.tools.discovery.agent_listing import assigned_skills, assigned_tools, runs_on, runtime_of as _runtime_of, tool_and_skill_counts
from modules.tools.discovery.agent_key_writes import CREATE, DELETE, UNASSIGN_SKILL, UPDATE, a_keys_agent_write
from modules.tools.discovery.agent_made_by import describes_the_agent, lists_the_team
from modules.tools.discovery.agent_model_checks import model_change_refusal, model_not_offered, validate_update_model
from modules.tools.discovery.agent_profiles import profiles_of
from modules.tools.discovery.agent_runtime import sets_the_runtime_on_create, sets_the_runtime_on_update
from modules.tools.discovery.agent_thinking_level import sets_the_thinking_level_on_update
from services.session_capability_gaps import agent_session_view

logger = logging.getLogger(__name__)


def _visitor_view(agent: Any) -> Dict[str, Any]:
    """F155: what a public widget turn sees of an agent — who it is, never how
    it is built (no prompt, model, tools, skills, paths or configuration)."""
    return {"name": agent.name, "description": (agent.description or "")[:200], "status": agent.status}


def _seen_as_a_visitor() -> bool:
    """A key's turn reads an agent as a visitor, unless its server key holds agents:read (PRD-299 US-103)."""
    from core.auth.scopes import AGENTS_READ
    from core.security.surface import visitor_view

    return visitor_view(AGENTS_READ)


@lists_the_team  # F244: whether each can run now; FX-012: who made it, and when
async def list_agents(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    from core.models import Agent

    query = db.query(Agent).filter(Agent.workspace_id == workspace_id)

    status_filter = params.get("status_filter", "all")
    if status_filter != "all":
        query = query.filter(Agent.status == status_filter)

    agents = query.order_by(Agent.id).all()
    if _seen_as_a_visitor():
        return {"success": True, "agents": [_visitor_view(a) for a in agents], "count": len(agents)}
    return _owners_rows(db, agents)


def _owners_rows(db: Session, agents: List[Any]) -> Dict[str, Any]:
    """platform_list_agents's answer as the owner reads it: each agent's row."""
    tool_counts, skill_counts = tool_and_skill_counts(db, [a.id for a in agents])

    agent_list = []
    for a in agents:
        mc = a.model_config or {}
        cfg = a.configuration or {}
        hb = (cfg.get("heartbeat") or {}) if isinstance(cfg, dict) else {}
        agent_list.append({
            "id": a.id,
            "name": a.name,
            "type": a.agent_type,
            "status": a.status,
            "description": (a.description or "")[:200],
            # N17-8: a session agent names its CLI and the CLI's model, never its model route.
            **runs_on(cfg, mc.get("model_id") or cfg.get("model") or cfg.get("llm_model"),
                      mc.get("provider") or cfg.get("provider")),
            # PRD-234: which lane runs this agent — 'cli' = the user's own Claude Code
            # session on their machine, 'api' = a platform-run model.
            "runtime": _runtime_of(cfg),
            **_where_it_works(cfg),
            "temperature": mc.get("temperature"),
            "tools_count": tool_counts.get(a.id, 0),
            "skills_count": skill_counts.get(a.id, 0),
            "heartbeat_enabled": bool(hb.get("enabled")),
            "has_persona": bool(a.custom_persona_prompt),
            "tags": a.tags or [],
            "team": getattr(a, "team", None),
            "job_title": getattr(a, "job_title", None),
            "created_at": a.created_at.isoformat() if a.created_at else None,
        })

    return {
        "success": True,
        "agents": agent_list,
        "count": len(agent_list),
    }


def _where_it_works(cfg: Any) -> Dict[str, Any]:
    """A session agent's working directory, a folder on the computer its CLI host runs on. PRD-299: never
    on a server key's turn: the path is that computer's, and names its person's account there."""
    from core.security.surface import server_key_turn

    if server_key_turn():
        return {}
    return {"working_directory": cfg.get("working_directory") if isinstance(cfg, dict) else None}


@describes_the_agent  # FX-012: who made it and how it runs; N15-6: whether it can run now
async def get_agent(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    from core.models import Agent
    from modules.tools.discovery.agent_binding import the_agent_named

    agent_id = params.get("agent_id")
    agent_name = params.get("agent_name")
    same_name: List[str] = []

    query = db.query(Agent).filter(Agent.workspace_id == workspace_id)
    if agent_id:
        query = query.filter(Agent.id == agent_id)
    elif agent_name:
        # N17-8: the agent the board gives work to (an active one), and every namesake.
        chosen, same_name = the_agent_named(db, workspace_id, str(agent_name))
        if chosen is None:
            return {"success": False, "error": "Agent not found"}
        query = query.filter(Agent.id == chosen)
    else:
        return {"success": False, "error": "Provide agent_name or agent_id"}

    agent = query.first()
    if not agent:
        return {"success": False, "error": "Agent not found"}
    if _seen_as_a_visitor():
        return {"success": True, "agent": _visitor_view(agent)}
    described = {"success": True, "agent": _described(db, agent)}
    return {**described, "same_name": same_name} if same_name else described


def _described(db: Session, agent: Any) -> Dict[str, Any]:
    """One agent as platform_get_agent describes it, with its full tool and skill lists."""
    tool_list = assigned_tools(db, agent.id)
    skill_list = assigned_skills(db, agent.id)
    mc = agent.model_config or {}
    config = agent.configuration or {}
    heartbeat = config.get("heartbeat") if isinstance(config, dict) else None

    return {
        "id": agent.id,
        "name": agent.name,
        "type": agent.agent_type,
        "status": agent.status,
        "description": agent.description,
        # N17-8: a session agent names its CLI and the CLI's model, never its model route.
        **runs_on(config, mc.get("model_id") or config.get("model") or config.get("llm_model"),
                  mc.get("provider") or config.get("provider") or config.get("llm_provider")),
        "runtime": _runtime_of(config),
        **profiles_of(agent),  # #371: public_id, runtime_profile, memory_profile (PRD-274)
        **agent_session_view(agent),  # F430: a CLI agent's session tools and its skills' gaps
        "temperature": mc.get("temperature"),
        "max_tokens": mc.get("max_tokens"),
        "has_system_prompt": bool(agent.custom_persona_prompt),
        "system_prompt_preview": (agent.custom_persona_prompt or "")[:200] or None,
        # Full lists (callers that just want counts can read len()):
        "assigned_tools": tool_list,
        "assigned_tools_count": len(tool_list),
        "active_tools_count": sum(1 for t in tool_list if t["is_active"]),
        "assigned_skills": skill_list,
        "assigned_skills_count": len(skill_list),
        "heartbeat": heartbeat,
        "tags": agent.tags or [],
        "team": getattr(agent, "team", None),
        "job_title": getattr(agent, "job_title", None),
        "reports_to_id": getattr(agent, "reports_to_id", None),
        "created_at": agent.created_at.isoformat() if agent.created_at else None,
        "updated_at": agent.updated_at.isoformat() if agent.updated_at else None,
    }


def _namesakes_refusal(namesakes: List[Any]) -> str:
    """Every active agent already carrying the name, by id, with its team and job
    title when set, so Auto can pick the right one instead of making another."""
    def who(agent: Any) -> str:
        role = ", ".join(part for part in (getattr(agent, "team", None), getattr(agent, "job_title", None)) if part)
        return f"id {agent.id}" + (f", {role}" if role else "")

    name = namesakes[0].name
    if len(namesakes) == 1:
        return (f"An active agent is already called '{name}' ({who(namesakes[0])}). "
                "Use that agent, or give the new one a different name.")
    listed = "; ".join(who(agent) for agent in namesakes)
    return (f"{len(namesakes)} active agents are already called '{name}' ({listed}). "
            "Use one of them, or give the new one a different name.")


def _refuse_if_namesake(db: Session, workspace_id: UUID, name: str) -> Optional[Dict[str, Any]]:
    """F134 (night 4, B55): asked to use an existing agent, Auto created a namesake,
    whose dead model then answered nothing (B56). One active agent per name.
    F144: a workspace may already hold several (WRITER 58/306/309): name them all."""
    from core.models import Agent

    namesakes = (
        db.query(Agent.id, Agent.name, Agent.team, Agent.job_title)
        .filter(
            Agent.workspace_id == workspace_id,
            Agent.status == "active",
            func.lower(func.trim(Agent.name)) == str(name).strip().lower(),
        )
        .order_by(Agent.id)
        .all()
    )
    if not namesakes:
        return None
    return {
        "success": False,
        "existing_agent_id": namesakes[0].id,
        "existing_agent_ids": [agent.id for agent in namesakes],
        "error": _namesakes_refusal(namesakes),
    }


def _resolve_create_model_config(db: Session, workspace_id: UUID, params: Dict[str, Any]):
    """Build a new agent's ``model_config``. PRD-223 W1: the catalog is the sole
    authority on an explicit ``model_id``; an unknown or retired one falls back
    to the workspace default instead of failing the create (F141 told in the
    result, not silently). A named model then passes the policy gate and the save's
    own rule (PRD-287 US-501: inside the owner's limit, on a provider this workspace
    can call). Returns ``(model_config, model_note, error)``: ``error`` is a
    ready-to-return failure dict, or ``None``."""
    from services.workspace_default_model import workspace_new_agent_model_config

    model_config: Dict[str, Any] = workspace_new_agent_model_config(db, workspace_id)  # PRD-287 D23: Auto's model
    model_id = params.get("model_id") or params.get("model")  # back-compat
    model_note, named = None, False
    if model_id:
        from api.llm_marketplace import route_for_workspace

        # PRD-285: a model on your own model server only through the row for the server serving this workspace
        resolved = route_for_workspace(db, model_id, params.get("provider"), workspace_id)
        not_offered = model_not_offered(resolved, model_id)
        if not_offered:
            default_id = model_config.get("model_id")
            logger.warning(
                "[create_agent] %s model %r — using the workspace default %r",
                "unknown" if resolved is None else "retired", model_id, default_id,
            )
            model_note = f"{not_offered} — the agent uses the workspace default ({default_id}) instead."
        else:
            error = _named_model_refusal(db, workspace_id, model_id, resolved, params.get("provider"))
            if error:
                return None, None, error
            model_config.update(model_id=model_id, provider=resolved.serving_provider)  # PRD-236 W1: the route
            named = True
    if not named:
        from services.model_limit import refusal as outside_the_limit  # PRD-287 US-401: the default too
        outside = outside_the_limit(db, workspace_id, model_config.get("provider"), model_config.get("model_id"))
        if outside:
            return None, None, {"success": False, "error": outside}
    temperature = params.get("temperature")
    if temperature is not None:
        model_config["temperature"] = max(0.0, min(2.0, float(temperature)))
    return model_config, model_note, None


def _named_model_refusal(db: Session, workspace_id: UUID, model_id: str, route: Any,
                         requested_provider: Optional[str]) -> Optional[Dict[str, Any]]:
    """Why a new agent may not be made on the model it names: the policy gate (PRD-223), then the save's
    own rule for a new model (``agent_model_checks.model_change_refusal``), which may offer the key card."""
    from core.llm.model_policy import check_model_for_agent

    allowed, reason = check_model_for_agent(db, workspace_id, model_id, orchestrator_seat=False,
                                            provider=route.serving_provider)
    if not allowed:
        return {"success": False, "error": f"Model rejected: {reason}"}
    return model_change_refusal(db, workspace_id, route, current=(None, None), requested_provider=requested_provider)


def _create_agent_success_response(agent: Any, name: str, model_config: Dict[str, Any],
                                    system_prompt: Optional[str], model_note: Optional[str]) -> Dict[str, Any]:
    """The success payload for a newly created agent."""
    return {
        "success": True,
        "agent": {
            "id": agent.id,
            "name": agent.name,
            "type": agent.agent_type,
            "status": agent.status,
            "description": agent.description,
            "model_id": model_config["model_id"],
            "provider": model_config["provider"],
            "temperature": model_config["temperature"],
            "has_system_prompt": bool(system_prompt),
            "tags": agent.tags or [],
        },
        "message": f"Agent '{name}' created successfully with ID {agent.id}."
        + (f" {model_note}" if model_note else ""),
        "model_note": model_note,
    }


def _apply_create_org_fields(db: Session, workspace_id: UUID, agent: Any, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """#831: team/manager validated the way the REST API validates them
    (``services.agent_org_fields`` — one rule, both callers)."""
    from services.agent_org_fields import AgentOrgFieldError, normalized_team_or_none, validate_manager

    if params.get("team"):
        agent.team = normalized_team_or_none(params["team"])
    if params.get("job_title"):
        agent.job_title = params["job_title"]
    if params.get("reports_to_id") is not None:
        try:
            agent.reports_to_id = validate_manager(
                db, workspace_id, agent_id=None, reports_to_id=params["reports_to_id"],
            )
        except AgentOrgFieldError as exc:
            return {"success": False, "error": str(exc)}
    return None


AGENT_TYPE_NOT_ONE = "agent_type must be one of {types}; {given!r} is not one. No agent was created."
GIVEN_CHARS = 100  # how much of a refused agent_type the refusal repeats


def _agent_type_of(params: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]]]:
    """(the new agent's type, or the refusal): the default when none, or null, is given;
    refused when it is not one of the declared types."""
    given = params.get("agent_type")
    if given is None:
        return DEFAULT_AGENT_TYPE, None
    if given not in AGENT_TYPES:
        said = given[:GIVEN_CHARS] if isinstance(given, str) else given
        return DEFAULT_AGENT_TYPE, {"success": False, "error": AGENT_TYPE_NOT_ONE.format(
            types=", ".join(AGENT_TYPES), given=said)}
    return given, None


@a_keys_agent_write(CREATE)  # PRD-299 Wave 2: a server key's create, by the key's rules
@sets_the_runtime_on_create  # FX-016: runtime api | cli (a Claude Code session), else DEFAULT_AGENT_RUNTIME
async def create_agent(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    from core.models import Agent

    name = params.get("name")
    if not name:
        return {"success": False, "error": "Missing required parameter: name"}

    refusal = _refuse_if_namesake(db, workspace_id, name)
    if refusal:
        return refusal

    agent_type, refusal = _agent_type_of(params)
    if refusal:
        return refusal
    description = params.get("description", "")
    system_prompt = params.get("system_prompt")
    tags = params.get("tags")

    model_config, model_note, error = _resolve_create_model_config(db, workspace_id, params)
    if error:
        return error

    # F200: the plan's agent limit, told before it is crossed; nothing is created.
    from services.agent_quota import agent_limit_refusal

    refusal = agent_limit_refusal(db, workspace_id)
    if refusal:
        return refusal

    agent = Agent(
        name=name,
        agent_type=agent_type,
        description=description,
        status="active",
        configuration={},
        model_config=model_config,
        workspace_id=workspace_id,
        created_by="platform",
        owner_type="workspace",
        owner_id=str(workspace_id),
    )

    if system_prompt:  # -> custom_persona_prompt
        agent.custom_persona_prompt = system_prompt
        agent.use_custom_persona = True
    if tags:
        agent.tags = tags

    org_error = _apply_create_org_fields(db, workspace_id, agent, params)  # #831
    if org_error:
        return org_error

    db.add(agent)
    db.flush()  # Get the ID without committing (caller commits)

    logger.info(f"[PlatformExecutor] Created agent '{name}' (id={agent.id}) in workspace {workspace_id}")

    return _create_agent_success_response(agent, name, model_config, system_prompt, model_note)


def _validate_update_manager(db: Session, workspace_id: UUID, agent: Any, params: Dict[str, Any]):
    """#831: a bad manager (cross-workspace, self, or a cycle) is also checked
    before anything changes — same rule the REST API uses, for the same
    reason. Returns ``(provided, manager_id, error)``."""
    reports_to_id = params.get("reports_to_id")
    if reports_to_id is None:
        return False, None, None
    from services.agent_org_fields import AgentOrgFieldError, validate_manager

    try:
        manager_id = validate_manager(db, workspace_id, agent_id=agent.id, reports_to_id=reports_to_id)
    except AgentOrgFieldError as exc:
        return True, None, {"success": False, "error": str(exc)}
    return True, manager_id, None


def _apply_basic_and_model_fields(agent: Any, params: Dict[str, Any], model_id: Optional[str], route: Any) -> List[str]:
    """Name/description and the model/temperature edit; return the change log (the status is ``_set_status``)."""
    changes: List[str] = []
    if params.get("new_name"):
        agent.name = params["new_name"]
        changes.append(f"name -> '{params['new_name']}'")
    if params.get("description") is not None:
        agent.description = params["description"]
        changes.append("description updated")
    temperature = params.get("temperature")
    if model_id or temperature is not None:
        mc = dict(agent.model_config or {})
        if model_id:
            from core.llm.model_refusals import without_refusal

            mc = without_refusal(mc)  # F141: the catalog just vouched for this model
            mc["model_id"] = model_id
            mc["provider"] = route.serving_provider  # PRD-236 W1: the route, never the vendor
            changes.append(f"model -> '{model_id}'")
        if temperature is not None:
            mc["temperature"] = max(0.0, min(2.0, float(temperature)))
            changes.append(f"temperature -> {mc['temperature']}")
        agent.model_config = mc
    return changes


def _apply_persona_org_and_tag_fields(agent: Any, params: Dict[str, Any],
                                       reports_to_provided: bool, manager_id: Optional[int]) -> List[str]:
    """System prompt, team/job_title/reports_to_id (#831) and tags; return the change log."""
    from services.agent_org_fields import normalized_team_or_none
    from services.orchestrator_auto_agent import mark_soul_custom

    changes: List[str] = []
    system_prompt = params.get("system_prompt")
    if system_prompt is not None:
        agent.custom_persona_prompt = system_prompt
        agent.use_custom_persona = True
        mark_soul_custom(agent)  # Auto's own row: Settings shows the soul the chat now speaks with
        changes.append("system prompt updated")

    team = params.get("team")
    if team is not None:
        agent.team = normalized_team_or_none(team)
        changes.append(f"team -> '{agent.team}'")
    job_title = params.get("job_title")
    if job_title is not None:
        agent.job_title = job_title
        changes.append(f"job_title -> '{job_title}'")
    if reports_to_provided:
        agent.reports_to_id = manager_id
        changes.append(f"reports_to_id -> {manager_id}")

    tags = params.get("tags")
    if tags is not None:
        agent.tags = tags
        changes.append(f"tags -> {tags}")

    return changes


def _apply_update_fields(agent: Any, params: Dict[str, Any], model_id: Optional[str], route: Any,
                          reports_to_provided: bool, manager_id: Optional[int]) -> List[str]:
    """Apply every already-validated field edit to ``agent`` in place; return the change log."""
    return (
        _apply_basic_and_model_fields(agent, params, model_id, route)
        + _apply_persona_org_and_tag_fields(agent, params, reports_to_provided, manager_id)
    )


def _set_status(db: Session, agent: Any, params: Dict[str, Any]) -> Tuple[List[str], Optional[Dict[str, Any]]]:
    """The status edit, through the one setter the update route uses (PRD-290 US-103): its change log, or the
    refusal, when the status belongs to the agent's module."""
    from services.agent_status import StatusRefused, set_agent_status

    status = params.get("status")
    if not status:
        return [], None
    try:
        set_agent_status(db, agent, status)
    except StatusRefused as refused:
        return [], {"success": False, "error": refused.message, "agent_id": agent.id}
    return [f"status -> '{status}'"], None


@a_keys_agent_write(UPDATE)  # PRD-299 Wave 2
@sets_the_runtime_on_update  # FX-016: runtime api → cli, a session's CLI and model
@sets_the_thinking_level_on_update  # PRD-293 D26 as amended 18 Dec 2026: every agent's own level
async def update_agent(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    agent, err = _resolve_agent(db, workspace_id, params)
    if err:
        return err

    model_id = params.get("model_id")
    route, model_error = validate_update_model(db, workspace_id, agent, params)
    if model_error:
        return model_error

    reports_to_provided, manager_id, org_error = _validate_update_manager(db, workspace_id, agent, params)  # #831
    if org_error:
        return org_error

    status_changes, status_error = _set_status(db, agent, params)  # before any other field: a refusal changes nothing
    if status_error:
        return status_error
    changes = status_changes + _apply_update_fields(agent, params, model_id, route, reports_to_provided, manager_id)

    if not changes:
        from modules.tools.discovery.action_registry import nothing_changed

        return {"success": False, "error": nothing_changed("platform_update_agent", "agent_id", "agent_name"),
                "agent_id": agent.id}

    db.flush()
    logger.info(f"[PlatformExecutor] Updated agent {agent.id}: {', '.join(changes)}")

    return {
        "success": True,
        "agent_id": agent.id,
        "changes": changes,
        "message": f"Agent '{agent.name}' updated: {', '.join(changes)}",
    }


@a_keys_agent_write(DELETE)  # PRD-299 Wave 2: never a protected agent
async def delete_agent(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Delete an agent. Requires confirmation (handled by execute()). A name is read as
    one agent's (agent_binding: the whole name, else the one name containing it); a name
    two agents carry, or none, deletes nothing (P256-FIX-RVW-9)."""
    from core.models import Agent
    from modules.tools.discovery.agent_binding import bound_to_the_agent

    params, refused = bound_to_the_agent(db, workspace_id, "platform_delete_agent", params)
    if refused:
        return refused
    agent_id = params.get("agent_id")
    if not agent_id:
        return {"success": False, "error": "Provide agent_name or agent_id"}

    agent = db.query(Agent).filter(Agent.workspace_id == workspace_id, Agent.id == agent_id).first()
    if not agent:
        return {"success": False, "error": "Agent not found"}

    agent_info = {"id": agent.id, "name": agent.name}
    db.delete(agent)
    db.flush()

    logger.info(f"[PlatformExecutor] Deleted agent {agent_info}")

    return {
        "success": True,
        "deleted_agent": agent_info,
        "message": f"Agent '{agent_info['name']}' (ID {agent_info['id']}) has been deleted.",
    }


# ---------------------------------------------------------------------------
# Focused agent visibility handlers — heartbeat read, unassign tool, unassign skill
# ---------------------------------------------------------------------------


def _resolve_agent(db, workspace_id, params):
    """Resolve an agent by id or name within the workspace. Returns (agent, error_dict). A name
    is read by agent_binding.one_named (N17-8): a name several agents carry is refused naming them."""
    from core.models import Agent
    from modules.tools.discovery.agent_binding import one_named

    agent_id = params.get("agent_id")
    agent_name = params.get("agent_name")

    query = db.query(Agent).filter(Agent.workspace_id == workspace_id)
    if agent_id:
        query = query.filter(Agent.id == agent_id)
    elif agent_name:
        named_id, refusal = one_named(db, workspace_id, str(agent_name))
        if refusal or named_id is None:
            return None, refusal or {"success": False, "error": "Agent not found"}
        query = query.filter(Agent.id == named_id)
    else:
        return None, {"success": False, "error": "Provide agent_name or agent_id"}

    agent = query.first()
    if not agent:
        return None, {"success": False, "error": "Agent not found"}
    return agent, None


async def get_agent_heartbeat(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Read the heartbeat configuration for an agent.

    Heartbeat config lives in agent.configuration['heartbeat']. Surfaces every
    field the configure handler accepts so an editing agent can read current
    state, decide what to change, and submit the diff via
    platform_configure_agent_heartbeat.
    """
    agent, err = _resolve_agent(db, workspace_id, params)
    if err:
        return err

    config = agent.configuration if isinstance(agent.configuration, dict) else {}
    hb = config.get("heartbeat") if isinstance(config.get("heartbeat"), dict) else {}

    return {
        "success": True,
        "agent": {"id": agent.id, "name": agent.name},
        "heartbeat": {
            "enabled": bool(hb.get("enabled", False)),
            "interval_minutes": hb.get("interval_minutes"),
            "prompt": hb.get("prompt"),
            "checklist": hb.get("checklist"),
            "auto_act": hb.get("auto_act"),
            "active_hours_start": hb.get("active_hours_start"),
            "active_hours_end": hb.get("active_hours_end"),
            "proactive_level": hb.get("proactive_level"),
            "notification_channel": hb.get("notification_channel"),
        },
        "is_configured": bool(hb),
    }


@a_keys_agent_write(UNASSIGN_SKILL)  # PRD-299 Wave 2
async def unassign_skill_from_agent(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Remove a skill assignment from an agent. Idempotent — no-op if not assigned."""
    from sqlalchemy import and_
    from core.models import Skill, agent_skills

    agent, err = _resolve_agent(db, workspace_id, params)
    if err:
        return err

    skill_id = params.get("skill_id")
    skill_name = params.get("skill_name")
    if not skill_id and not skill_name:
        return {"success": False, "error": "Provide skill_id or skill_name"}

    if skill_name and not skill_id:
        skill = (
            db.query(Skill)
            .filter(
                Skill.name.ilike(f"%{skill_name}%"),
                (Skill.workspace_id.is_(None)) | (Skill.workspace_id == workspace_id),
            )
            .first()
        )
        if not skill:
            return {"success": False, "error": f"Skill '{skill_name}' not found in this workspace"}
        skill_id = skill.id

    result = db.execute(
        agent_skills.delete().where(
            and_(
                agent_skills.c.agent_id == agent.id,
                agent_skills.c.skill_id == skill_id,
            )
        )
    )
    removed = result.rowcount or 0
    db.flush()

    logger.info(
        "[unassign_skill_from_agent] agent=%s skill_id=%s removed=%d",
        agent.name, skill_id, removed,
    )

    return {
        "success": True,
        "agent": {"id": agent.id, "name": agent.name},
        "skill_id": skill_id,
        "removed": removed,
        "message": (
            f"Removed skill {skill_id} from agent '{agent.name}'."
            if removed else
            f"Skill {skill_id} was not assigned to agent '{agent.name}' (no-op)."
        ),
    }


async def unassign_tool_from_agent(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Remove a tool/app assignment from an agent.

    Default behaviour deactivates (sets is_active=False) so the audit trail
    is preserved. Pass hard_delete=true to drop the row entirely.
    """
    from core.models.composio_cache import AgentAppAssignment

    agent, err = _resolve_agent(db, workspace_id, params)
    if err:
        return err

    app_name = params.get("app_name") or params.get("tool_name")
    assignment_id = params.get("assignment_id")
    hard_delete = bool(params.get("hard_delete", False))

    if not app_name and not assignment_id:
        return {"success": False, "error": "Provide app_name or assignment_id"}

    query = db.query(AgentAppAssignment).filter(AgentAppAssignment.agent_id == agent.id)
    if assignment_id:
        query = query.filter(AgentAppAssignment.id == assignment_id)
    else:
        query = query.filter(AgentAppAssignment.app_name == str(app_name).upper())

    assignment = query.first()
    if not assignment:
        return {
            "success": False,
            "error": f"No assignment found on agent '{agent.name}' for {app_name or assignment_id}",
        }

    target_label = assignment.app_name
    if hard_delete:
        db.delete(assignment)
        action = "deleted"
    else:
        assignment.is_active = False
        action = "deactivated"
    db.flush()

    logger.info(
        "[unassign_tool_from_agent] agent=%s app=%s action=%s",
        agent.name, target_label, action,
    )

    return {
        "success": True,
        "agent": {"id": agent.id, "name": agent.name},
        "tool": target_label,
        "action": action,
        "message": f"Tool '{target_label}' {action} on agent '{agent.name}'.",
    }

async def recommend_agent(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_recommend_agent — PRD-234 S3.

    Ranks the active roster for an objective with the coordination matcher
    (skills, tools, model fit, availability, history) blended with semantic
    similarity to each agent's capability card when embeddings are available.
    Advice only: the caller proposes, the human confirms (PRD-224 grounding).
    """
    from types import SimpleNamespace
    from core.models import Agent

    objective = str(params.get("objective") or "").strip()
    if not objective:
        return {"success": False, "error": "objective is required"}
    prefer = str(params.get("prefer_runtime") or "any").lower()
    try:
        limit = max(1, min(int(params.get("limit") or 3), 10))
    except (TypeError, ValueError):
        limit = 3

    agents = (
        db.query(Agent)
        .filter(Agent.workspace_id == workspace_id, Agent.status == "active")
        .order_by(Agent.id)
        .all()
    )
    agents = [a for a in agents if not getattr(a, "is_system_agent", False) and getattr(a, "agent_type", "") != "ephemeral"]
    if prefer in ("cli", "api"):
        agents = [a for a in agents if _runtime_of(a.configuration or {}) == prefer]
    if not agents:
        return {"success": True, "objective": objective, "candidates": [],
                "note": "no active agents match" + (f" runtime={prefer}" if prefer != "any" else "")}

    # Semantic similarity to each agent's capability card (fail-soft: no embeddings → skipped).
    semantic: Dict[int, float] = {}
    try:
        from core.routing.semantic_indexer import find_similar_agents
        for agent, score in await find_similar_agents(objective, workspace_id, db, min_score=0.0):
            semantic[agent.id] = float(score)
    except Exception:  # noqa: BLE001
        semantic = {}

    # The coordination matcher, driven by a duck-typed task (it reads agent_role and input_context only).
    ranked: Dict[int, Any] = {}
    try:
        from modules.coordination.agent_matcher import AgentMatcher
        task_like = SimpleNamespace(id=0, agent_role=None, input_context={"objective": objective})
        for r in AgentMatcher.rank(db, task_like, agents, task_spec={"required_tools": [], "agent_role": None}):
            ranked[r.agent_id] = r
    except Exception:  # noqa: BLE001
        ranked = {}

    rows = []
    for a in agents:
        r = ranked.get(a.id)
        matcher_score = float(getattr(r, "total_score", 0.0) or 0.0) if r else 0.0
        sem = semantic.get(a.id)
        score = round(0.6 * matcher_score + 0.4 * sem, 3) if sem is not None else round(matcher_score, 3)
        cfg = a.configuration or {}
        mc = a.model_config or {}
        rows.append({
            "agent_id": a.id,
            "name": a.name,
            "runtime": _runtime_of(cfg),
            "model": (cfg.get("model") if _runtime_of(cfg) == "cli" else (mc.get("model_id") or cfg.get("model"))),
            "score": score,
            "matcher_score": round(matcher_score, 3),
            "semantic_score": round(sem, 3) if sem is not None else None,
            "busy": bool(getattr(r, "availability", 1.0) is not None and getattr(r, "availability", 1.0) < 0.5) if r else False,
            "reason": getattr(r, "reason", None) or ("similar capabilities" if sem is not None else "no signal — roster order"),
        })
    rows.sort(key=lambda x: (-x["score"], x["agent_id"]))
    return {
        "success": True,
        "objective": objective,
        "candidates": rows[:limit],
        "considered": len(rows),
        "note": "Advice only — propose the top candidate with its reason and let the user confirm before filing a ticket.",
    }

