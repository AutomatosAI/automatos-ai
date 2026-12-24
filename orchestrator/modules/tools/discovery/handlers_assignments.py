"""Agent assignment handlers for PlatformActionExecutor (PRD-71) — assign tool/skill/plugin, configure heartbeat."""

import logging
from typing import Any, Dict, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.agent_key_writes import (
    ASSIGN_PLUGIN, ASSIGN_SKILL, HEARTBEAT, a_keys_agent_write, as_configured,
)
from core.workspaces.audit_capture import changes_to

logger = logging.getLogger(__name__)


# How many agents an error message names before it stops being helpful.
ROSTER_IN_ERROR = 20
# How often a heartbeat may run, in minutes: every interval written is clamped to these.
HEARTBEAT_MIN_MINUTES = 5
HEARTBEAT_MAX_MINUTES = 1440


def resolve_agent(db: Session, workspace_id: UUID, params: Dict[str, Any]):
    """Resolve agent by ID or name within a workspace. Returns (agent, error_dict). A name is
    read by agent_binding.one_named (N17-8): a name several agents carry is refused naming them."""
    from core.models import Agent
    from modules.tools.discovery.agent_binding import one_named

    agent_id = params.get("agent_id")
    agent_name = params.get("agent_name")

    if not agent_id and not agent_name:
        return None, {"success": False, "error": "Provide agent_id or agent_name"}

    query = db.query(Agent).filter(Agent.workspace_id == workspace_id)
    asked = f"agent_id={agent_id!r}" if agent_id else f"agent_name={agent_name!r}"
    if agent_id:
        query = query.filter(Agent.id == agent_id)
    else:
        named_id, refusal = one_named(db, workspace_id, str(agent_name))
        if refusal or named_id is None:
            return None, refusal or _no_agent_matches(db, workspace_id, asked)
        query = query.filter(Agent.id == named_id)

    agent = query.first()
    if not agent:
        return None, _no_agent_matches(db, workspace_id, asked)
    return agent, None


def _no_agent_matches(db: Session, workspace_id: UUID, asked: str) -> Dict[str, Any]:
    """The refusal of a call that names no agent here, with the roster. Night 1: Auto passed a
    TICKET number as an agent id and got a bare "Agent not found" eight times in a row on T64:
    with nothing in the message to tell it what a valid agent looks like, it simply tried
    again (F032)."""
    from core.models import Agent

    roster = [
        f"{a.id}:{a.name}"
        for a in db.query(Agent)
        .filter(Agent.workspace_id == workspace_id, Agent.status == "active")
        .order_by(Agent.id)
        .limit(ROSTER_IN_ERROR)
        .all()
    ]
    hint = (
        f"No agent matches {asked} in this workspace. "
        "Agent ids and TICKET ids are different numbering — if that number came "
        "from a task, it is not an agent id. "
    )
    hint += f"This workspace's agents are: {', '.join(roster)}." if roster else (
        "This workspace has no active agents."
    )
    return {"success": False, "error": hint}


# PRD-286 Wave 4 (§4.6): an app that is not connected may be assigned; the answer says so and names
# the action that connects it (``next_step``), so Auto offers the connection in the same reply. The
# message stays in plain words: a blank reply's account shows it (turn_account._line).
NOT_CONNECTED_SAID = (
    "{said}, but {app} is NOT connected for this workspace, so the agent cannot use it yet. Tell the owner it is "
    "assigned but not connected — never that it is ready — and in this same reply offer to connect it for them. "
    "They can also connect it on Tools & Integrations → {shown} → Connect.")
NEXT_STEP = "Offer {connect} with app_name {app} in this same reply: it connects the app or gives a sign-in link."


def _connection(db: Session, workspace_id: UUID, app_name: str, said: str,
                shown: Optional[str] = None) -> Dict[str, Any]:
    """F188 (night 6): whether the assigned app is connected, and a message that
    says so. At 02:03:19 GMAIL was assigned with no app connected, the result
    said nothing of it, and Auto told the owner Gmail was ready. An app that is not
    connected is still assigned (PRD-286 §4.6), and the answer names ``platform_connect_app``.
    ``shown`` is the catalogue's display name for the app, None when the catalogue does not hold
    it. Only then does the answer carry ``display_name``, which web chat draws the connect card
    from: an app the catalogue does not hold cannot be connected, so it gets no card."""
    from core.composio.entity_manager import EntityManager
    from modules.tools.execution.call_effects import CONNECT_APP  # read here, as the other handlers do

    try:
        connected = app_name in {a.upper().strip() for a in EntityManager(db).get_connected_apps(workspace_id)}
    except Exception:  # noqa: BLE001 -- unknown is not connected: never "ready"
        logger.warning("[F188] could not read the connected apps for %s", workspace_id, exc_info=True)
        connected = False
    if connected:
        return {"connected": True, "message": f"{said}."}
    words = shown or app_name.replace("_", " ").title()
    answer = {"connected": False, "message": NOT_CONNECTED_SAID.format(said=said, app=app_name, shown=words),
              "next_step": NEXT_STEP.format(connect=CONNECT_APP, app=app_name)}
    return {**answer, "display_name": shown} if shown else answer


def _closest_catalogue_names(db: Session, raw_app: str, limit: int = 5) -> list[str]:
    """PRD-318 US-302.6: closest app names in the catalogue cache for a typo/unknown app refusal."""
    import difflib
    from core.models.composio_cache import ComposioAppCache

    rows = db.query(ComposioAppCache.app_name, ComposioAppCache.display_name).all()
    if not rows:
        return []
    needle = raw_app.strip().upper()
    by_key: Dict[str, str] = {}
    for app_name, display_name in rows:
        canonical = str(app_name or "").upper().strip()
        if not canonical:
            continue
        label = f"{display_name} ({canonical})" if display_name and display_name.upper() != canonical else canonical
        by_key[canonical] = label
        if display_name:
            by_key[str(display_name).upper().strip()] = label
    matches = difflib.get_close_matches(needle, list(by_key.keys()), n=limit, cutoff=0.45)
    # Also include substring matches when fuzzy matching finds fewer than limit.
    if len(matches) < limit:
        for key in sorted(by_key.keys()):
            if needle in key and key not in matches:
                matches.append(key)
                if len(matches) >= limit:
                    break
    return list(dict.fromkeys(by_key[m] for m in matches))[:limit]


async def assign_tool_to_agent(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Assign a Composio tool/app to an agent."""
    from core.models.composio_cache import AgentAppAssignment

    agent, err = resolve_agent(db, workspace_id, params)
    if err:
        return err

    raw_app = params.get("app_name")
    if not raw_app or not str(raw_app).strip():
        return {"success": False, "error": "Missing required parameter: app_name"}

    # The app as the catalogue names it ('google drive' is GOOGLEDRIVE), as platform_connect_app and
    # the connection rows name it. Read before anything is written: if it fails, nothing was assigned.
    from modules.tools.discovery.handlers_connections import _catalogue_synced, named_in_catalogue

    requested = str(raw_app).strip()
    app_name, shown = named_in_catalogue(db, requested.upper())
    if shown is None:
        if not _catalogue_synced(db):
            return {
                "success": False,
                "error": (
                    f"{requested.upper()} cannot be assigned right now because the app catalogue "
                    "has not finished syncing. Sync the catalogue on Tools & Integrations and try again."
                ),
            }
        suggestions = _closest_catalogue_names(db, requested)
        hint = f" Closest catalogue names: {', '.join(suggestions)}." if suggestions else ""
        return {
            "success": False,
            "error": (
                f"'{requested}' is not in the app catalogue, so nothing was assigned "
                f"(and '{agent.name}' keeps its current app access).{hint}"
            ),
            "closest_matches": suggestions,
        }

    # Idempotency: check existing assignment
    existing = (
        db.query(AgentAppAssignment)
        .filter(
            AgentAppAssignment.agent_id == agent.id,
            AgentAppAssignment.app_name == app_name,
        )
        .first()
    )

    if existing:
        if existing.is_active:
            return {
                "success": True,
                "already_assigned": True,
                "agent": {"id": agent.id, "name": agent.name},
                "app_name": app_name,
                **_connection(db, workspace_id, app_name, f"Tool '{app_name}' is already assigned to agent '{agent.name}'", shown),
            }
        # Re-activate
        existing.is_active = True
        db.flush()
        logger.info("[PlatformExecutor] Re-activated tool '%s' for agent %d", app_name, agent.id)
        return {
            "success": True,
            "reactivated": True,
            "agent": {"id": agent.id, "name": agent.name},
            "app_name": app_name,
            **_connection(db, workspace_id, app_name, f"Tool '{app_name}' re-activated for agent '{agent.name}'", shown),
        }

    # Create assignment
    assignment = AgentAppAssignment(
        agent_id=agent.id,
        app_name=app_name,
        app_type="EXTERNAL",
        is_active=True,
    )
    db.add(assignment)
    db.flush()

    logger.info("[PlatformExecutor] Assigned tool '%s' to agent '%s' (id=%d)", app_name, agent.name, agent.id)

    return {
        "success": True,
        "agent": {"id": agent.id, "name": agent.name},
        "app_name": app_name,
        **_connection(db, workspace_id, app_name, f"Tool '{app_name}' assigned to agent '{agent.name}'", shown),
    }


INSTALLED_SKILLS_NAMED = 12


def _installed_skills(db: Session, workspace_id: UUID) -> list:
    """The active skills this workspace may assign: its own and the marketplace
    skills enabled for it, by name."""
    from sqlalchemy import and_, or_

    from core.models.core import Skill
    from core.models.marketplace_plugins import WorkspaceEnabledSkill

    enabled = db.query(WorkspaceEnabledSkill.skill_id).filter(WorkspaceEnabledSkill.workspace_id == workspace_id)
    return (
        db.query(Skill)
        .filter(
            Skill.is_active.is_(True),
            or_(Skill.workspace_id == workspace_id,
                and_(Skill.workspace_id.is_(None), Skill.id.in_(enabled.subquery()))),
        )
        .order_by(Skill.name)
        .all()
    )


def _pick_installed_skill(installed: list, skill_id: Any, skill_name: Any) -> Tuple[Any, Optional[Dict[str, Any]]]:
    """(skill, refusal): by id, by whole name, or by the one installed name containing it."""
    if skill_id:
        try:
            wanted_id = int(skill_id)
        except (TypeError, ValueError):
            return None, {"success": False, "error": f"skill_id must be a number, got {skill_id!r}"}
        return next((s for s in installed if s.id == wanted_id), None), None
    wanted = str(skill_name).strip().lower()
    exact = next((s for s in installed if (s.name or "").strip().lower() == wanted), None)
    if exact is not None:
        return exact, None
    partial = [s for s in installed if wanted and wanted in (s.name or "").lower()]
    if len(partial) > 1:
        named = ", ".join(f"'{s.name}'" for s in partial[:INSTALLED_SKILLS_NAMED])
        return None, {"success": False, "error": f"{len(partial)} installed skills match '{skill_name}': {named}. Use one exactly."}
    return (partial[0] if partial else None), None


async def _skill_not_installed(db: Session, workspace_id: UUID, requested: str, installed: list) -> Dict[str, Any]:
    from modules.tools.discovery.handlers_marketplace import browse_marketplace_skills
    from modules.tools.discovery.not_found_candidates import find_candidates

    here = ", ".join(f"'{s.name}'" for s in installed[:INSTALLED_SKILLS_NAMED]) or "none yet"
    candidates = await find_candidates(browse_marketplace_skills, db, workspace_id, requested, list_key="skills")
    market = ", ".join(f"'{c.get('slug') or c.get('name')}'" for c in candidates)
    error = (
        f"No skill '{requested}' is installed in this workspace. Installed here: {here}."
        + (f" In the marketplace: {market} (install one with platform_install_skill, then assign it)." if market else "")
        + " Search with platform_browse_marketplace_skills — never guess a skill's name."
    )
    return {"success": False, "error": error, "requested": requested,
            "installed": [s.name for s in installed], "candidates": candidates}


@a_keys_agent_write(ASSIGN_SKILL)  # PRD-299 Wave 2: a key gives only a skill that is instructions alone
async def assign_skill_to_agent(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Assign a skill to an agent via the agent_skills M2M table."""
    from core.models.core import agent_skills

    agent, err = resolve_agent(db, workspace_id, params)
    if err:
        return err

    skill_id = params.get("skill_id")
    skill_name = params.get("skill_name")

    if not skill_id and not skill_name:
        return {"success": False, "error": "Provide skill_id or skill_name"}

    # F184 (night 6): asked for 'data-analysis', Auto got a bare "Skill not found"
    # and offered to install a name it made up while 'spreadsheet-qa' was
    # installed. A skill is assigned from this workspace's own: its skills and the
    # marketplace skills enabled for it (the lookup read every workspace's). A miss
    # names what is installed and what the marketplace has.
    installed = _installed_skills(db, workspace_id)
    skill, refusal = _pick_installed_skill(installed, skill_id, skill_name)
    if refusal:
        return refusal
    if not skill:
        return await _skill_not_installed(db, workspace_id, str(skill_name or skill_id), installed)

    # Idempotency: check if already assigned
    from sqlalchemy import select as sa_select
    existing = db.execute(
        sa_select(agent_skills).where(
            agent_skills.c.agent_id == agent.id,
            agent_skills.c.skill_id == skill.id,
        )
    ).first()

    if existing:
        return {
            "success": True,
            "already_assigned": True,
            "agent": {"id": agent.id, "name": agent.name},
            "skill": {"id": skill.id, "name": skill.name},
            "message": f"Skill '{skill.name}' is already assigned to agent '{agent.name}'.",
        }

    # Insert into M2M table
    with changes_to(db, "agent_skills", agent_id=agent.id):
        db.execute(
            agent_skills.insert().values(agent_id=agent.id, skill_id=skill.id)
        )
    db.flush()

    logger.info("[PlatformExecutor] Assigned skill '%s' (id=%d) to agent '%s' (id=%d)",
                 skill.name, skill.id, agent.name, agent.id)

    return {
        "success": True,
        "agent": {"id": agent.id, "name": agent.name},
        "skill": {"id": skill.id, "name": skill.name},
        "message": f"Skill '{skill.name}' assigned to agent '{agent.name}'.",
    }


@a_keys_agent_write(ASSIGN_PLUGIN)  # PRD-299 Wave 3: a key's plugin for an agent, after a person's yes
async def assign_plugin_to_agent(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Assign a marketplace plugin to an agent."""
    from core.models.marketplace_plugins import (
        MarketplacePlugin, WorkspaceEnabledPlugin, AgentAssignedPlugin,
    )

    agent, err = resolve_agent(db, workspace_id, params)
    if err:
        return err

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
        return {"success": False, "error": "Plugin not found"}

    # Verify plugin is enabled for this workspace
    ws_enabled = (
        db.query(WorkspaceEnabledPlugin)
        .filter(
            WorkspaceEnabledPlugin.workspace_id == workspace_id,
            WorkspaceEnabledPlugin.plugin_id == plugin.id,
        )
        .first()
    )
    if not ws_enabled:
        return {
            "success": False,
            "error": f"Plugin '{plugin.name}' is not enabled for this workspace. Install it first with platform_install_plugin.",
        }

    # Idempotency check
    existing = (
        db.query(AgentAssignedPlugin)
        .filter(
            AgentAssignedPlugin.agent_id == agent.id,
            AgentAssignedPlugin.plugin_id == plugin.id,
        )
        .first()
    )
    if existing:
        return {
            "success": True,
            "already_assigned": True,
            "agent": {"id": agent.id, "name": agent.name},
            "plugin": {"id": str(plugin.id), "slug": plugin.slug, "name": plugin.name},
            "message": f"Plugin '{plugin.name}' is already assigned to agent '{agent.name}'.",
        }

    # Create assignment
    assignment = AgentAssignedPlugin(
        agent_id=agent.id,
        plugin_id=plugin.id,
    )
    db.add(assignment)
    db.flush()

    logger.info("[PlatformExecutor] Assigned plugin '%s' to agent '%s' (id=%d)",
                 plugin.name, agent.name, agent.id)

    return {
        "success": True,
        "agent": {"id": agent.id, "name": agent.name},
        "plugin": {"id": str(plugin.id), "slug": plugin.slug, "name": plugin.name},
        "message": f"Plugin '{plugin.name}' assigned to agent '{agent.name}'.",
    }


@a_keys_agent_write(HEARTBEAT)  # PRD-299 Wave 2: a key sets the timer and the prompt only
async def configure_agent_heartbeat(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Configure or update the heartbeat schedule for an agent."""
    from sqlalchemy.orm.attributes import flag_modified

    agent, err = resolve_agent(db, workspace_id, params)
    if err:
        return err

    # Read current configuration (immutable pattern -- build new dict)
    config = dict(agent.configuration or {})
    hb = dict(config.get("heartbeat", {}))

    changes = []
    sent = {key: value for key, value in params.items() if value is not None}  # a field sent as null is not sent

    # Apply each provided field
    if "enabled" in sent:
        hb["enabled"] = bool(params["enabled"])
        changes.append(f"enabled -> {hb['enabled']}")

    if "interval_minutes" in sent:
        minutes = max(HEARTBEAT_MIN_MINUTES, min(HEARTBEAT_MAX_MINUTES, int(params["interval_minutes"])))
        hb["interval_minutes"] = minutes
        changes.append(f"interval -> {minutes}m")

    if "prompt" in sent:
        hb["prompt"] = str(params["prompt"])[:2000]
        changes.append("prompt updated")

    if "auto_act" in sent:
        hb["auto_act"] = bool(params["auto_act"])
        changes.append(f"auto_act -> {hb['auto_act']}")

    if "active_hours_start" in sent:
        hb["active_hours_start"] = str(params["active_hours_start"])
        changes.append(f"active_hours_start -> {hb['active_hours_start']}")

    if "active_hours_end" in sent:
        hb["active_hours_end"] = str(params["active_hours_end"])
        changes.append(f"active_hours_end -> {hb['active_hours_end']}")

    if "proactive_level" in sent:
        level = str(params["proactive_level"])
        if level in ("silent", "notify", "act_notify", "autonomous"):
            hb["proactive_level"] = level
            changes.append(f"proactive_level -> {level}")

    if "notification_channel" in sent:
        hb["notification_channel"] = str(params["notification_channel"])
        changes.append(f"notification_channel -> {hb['notification_channel']}")

    if "checklist" in sent:
        hb["checklist"] = str(params["checklist"])[:5000]
        changes.append("checklist updated")

    if not changes:
        from modules.tools.discovery.action_registry import nothing_changed

        return {
            "success": False,
            "error": nothing_changed("platform_configure_agent_heartbeat", "agent_id", "agent_name"),
            "current_heartbeat": hb,
            "agent_id": agent.id,
        }

    # Write back (immutable: new dict, not mutation); PRD-299: who configured it, a key or no key
    hb = as_configured(hb)
    config["heartbeat"] = hb
    agent.configuration = config
    flag_modified(agent, "configuration")
    db.flush()

    logger.info(
        "[PlatformExecutor] Configured heartbeat for agent '%s' (id=%d): %s",
        agent.name, agent.id, ", ".join(changes),
    )

    # Note: heartbeat schedule will be picked up on next service reload.
    # Live rescheduling requires the HeartbeatService singleton (future enhancement).

    return {
        "success": True,
        "agent": {"id": agent.id, "name": agent.name},
        "heartbeat": hb,
        "changes": changes,
        "message": f"Heartbeat for agent '{agent.name}' configured: {', '.join(changes)}",
    }
