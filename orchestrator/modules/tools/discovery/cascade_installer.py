"""
Cascading Marketplace Installs
==============================

When a marketplace agent or recipe is installed, this module auto-installs
all child dependencies: skills, tools, and (for recipes) referenced agents.
An agent's model is chosen for the new copy (``services.agent_install_model``)
and reported; no model is installed into the workspace (PRD-287 US-404).

The only manual step left is connecting apps that need a sign-in (PRD-286 §4.2, D2).
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
from uuid import UUID

from sqlalchemy import func, text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# An installed app that needs a sign-in: where the person connects it (PRD-286: apps live on Tools & Integrations).
OAUTH_WARNING = "{tool} requires an OAuth connection. Connect it on Tools & Integrations."
# The model outcome a new copy carries until its cascade reports it (``agent_install_model.ModelOutcome``).
MODEL_OUTCOME_ATTR = "_install_model_outcome"


@dataclass
class CascadeResult:
    """Collects everything that was auto-installed during a cascading install."""
    cloned_items: List[Dict[str, Any]] = field(default_factory=list)
    installed_dependencies: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def merge(self, other: "CascadeResult") -> None:
        self.cloned_items.extend(other.cloned_items)
        self.installed_dependencies.extend(other.installed_dependencies)
        self.warnings.extend(other.warnings)


# ---------------------------------------------------------------------------
# OAuth check helper
# ---------------------------------------------------------------------------

def check_oauth_requirements(db: Session, app_names: List[str]) -> Dict[str, bool]:
    """
    For each Composio app name, check whether it requires OAuth.
    Returns {app_name: True/False} where True means OAuth is required.
    """
    if not app_names:
        return {}

    from core.models.composio_cache import ComposioAppCache

    results: Dict[str, bool] = {}
    for name in app_names:
        upper_name = name.upper()
        cache_entry = (
            db.query(ComposioAppCache)
            .filter(
                (ComposioAppCache.app_name == upper_name)
                | (ComposioAppCache.app_slug == name.lower())
            )
            .first()
        )
        if cache_entry and cache_entry.auth_schemes:
            schemes = cache_entry.auth_schemes
            needs_oauth = any(
                s.upper() in ("OAUTH2", "OAUTH1", "OAUTH")
                for s in (schemes if isinstance(schemes, list) else [])
            )
            results[upper_name] = needs_oauth
        else:
            # Unknown app — assume it may need auth, warn to be safe
            results[upper_name] = True
    return results


# ---------------------------------------------------------------------------
# Clone helper (extracted from marketplace.py agent install)
# ---------------------------------------------------------------------------

def _configuration_with_runtime(configuration) -> dict:
    """The marketplace agent's configuration, with its runtime named explicitly.

    Night 1 (2026-09-18): marketplace agents installed with ``configuration: {}``
    — no runtime at all — and the roster, the agent form and the dispatcher each
    had to assume one. The assumption is ``api`` either way; writing it down is
    what makes the card able to say so, and the owner able to change it. It keeps
    the fields a Marketplace listing keeps (``marketplace_configuration``): no
    module grants, folder, partner packs or MCP servers of another workspace.
    """
    from api.marketplace_submitted_config import marketplace_configuration
    from core.cli_runtime import CONFIG_RUNTIME_KEY, RUNTIME_API, RUNTIME_KINDS

    config = dict(marketplace_configuration(configuration) or {})
    raw = config.get(CONFIG_RUNTIME_KEY)
    kind = raw.strip().lower() if isinstance(raw, str) else ""
    config[CONFIG_RUNTIME_KEY] = kind if kind in RUNTIME_KINDS else RUNTIME_API
    return config


def _shared_persona_id(db: Session, persona_id):
    """``persona_id`` when it names a shared (global) persona, else None.

    A workspace's own persona never crosses into another workspace: a marketplace row
    that carries one, however it got there, is cloned without it (PRD-251
    P251W1-RVW-1). A persona id that names no persona is dropped too.
    """
    if persona_id is None:
        return None
    from core.models.personas import Persona

    shared = (
        db.query(Persona.id)
        .filter(
            Persona.id == persona_id,
            Persona.workspace_id.is_(None),
            func.coalesce(Persona.scope, "global") != "workspace",
        )
        .first()
    )
    return persona_id if shared is not None else None


def clone_agent_to_workspace(
    db: Session,
    workspace_id: UUID,
    marketplace_agent,  # Agent model instance
    user_id_int: Optional[int] = None,
):
    """
    Clone a marketplace agent into a workspace.
    Returns the cloned Agent instance (already flushed, has an id).
    Raises AgentLimitReached when the plan has no room for it (F200).
    """
    from core.models.core import Agent
    from services.agent_install_model import installed_agent
    from services.agent_quota import require_agent_room
    from services.dashboards.telemetry.agent_datasources import without_workspace_telemetry_datasources
    from services.module_host.agent_modules import without_workspace_modules

    require_agent_room(db, workspace_id)
    # The copy's model: the template's where this workspace can choose it, else its fallback or the
    # workspace's default; a session template becomes ordinary where session mode is off (US-404).
    # Strip workspace-specific module & telemetry grants so an installed agent starts without unchecked grants (PRD-297 §5.1, PRD-311 D1).
    given = installed_agent(
        db,
        workspace_id,
        marketplace_agent,
        _configuration_with_runtime(
            without_workspace_telemetry_datasources(without_workspace_modules(marketplace_agent.configuration))
        ),
    )

    # Name collision check
    name_exists = db.query(Agent).filter(
        Agent.name == marketplace_agent.name,
        Agent.workspace_id == workspace_id,
        Agent.owner_type == 'workspace',
    ).first() is not None

    agent_name = f"{marketplace_agent.name}-copy" if name_exists else marketplace_agent.name

    from uuid import uuid4 as _uuid4

    cloned = Agent(
        public_id=_uuid4(),
        name=agent_name,
        description=marketplace_agent.description,
        agent_type=marketplace_agent.agent_type,
        configuration=given.configuration,
        model_config=given.model_config,
        tags=marketplace_agent.tags,
        status=marketplace_agent.status,
        owner_type='workspace',
        owner_id=str(workspace_id),
        workspace_id=workspace_id,
        created_by_user_id=user_id_int,
        cloned_from_id=marketplace_agent.id,
        original_creator_id=marketplace_agent.original_creator_id,
        is_approved=True,
        is_featured=False,
        install_count=0,
        version=marketplace_agent.version,
        # The persona is the agent's voice: its clone keeps it (PRD-251 US-120),
        # unless it is another workspace's own persona (P251W1-RVW-1).
        persona_id=_shared_persona_id(db, marketplace_agent.persona_id),
        custom_persona_prompt=marketplace_agent.custom_persona_prompt,
        use_custom_persona=bool(marketplace_agent.use_custom_persona),
    )
    db.add(cloned)
    db.flush()
    # Kept on the new copy only (not a column): the cascade reports it as the install's model answer.
    setattr(cloned, MODEL_OUTCOME_ATTR, given.outcome)

    # Copy skills M2M relationship
    if marketplace_agent.skills:
        cloned.skills = list(marketplace_agent.skills)

    return cloned, agent_name


def install_message(agent_name: str, cascade: CascadeResult) -> str:
    """The answer an agent install gives: that it installed, then the sentence its model outcome gives."""
    said = [dep["message"] for dep in cascade.installed_dependencies
            if dep.get("type") == "model" and dep.get("message")]
    return " ".join([f"{agent_name} installed successfully.", *said])


def workspace_clone_of(db: Session, workspace_id: UUID, marketplace_agent):
    """The workspace's own copy of ``marketplace_agent``, or None: an install reuses it."""
    from core.models.core import Agent

    return (
        db.query(Agent)
        .filter(
            Agent.cloned_from_id == marketplace_agent.id,
            Agent.workspace_id == workspace_id,
            Agent.owner_type == 'workspace',
        )
        .first()
    )


# ---------------------------------------------------------------------------
# Agent dependency cascade
# ---------------------------------------------------------------------------

async def cascade_agent_dependencies(
    db: Session,
    workspace_id: UUID,
    marketplace_agent,
    cloned_agent,
) -> CascadeResult:
    """
    After cloning a marketplace agent, report its model and install its dependencies:
      1. The model the new copy was given (``services.agent_install_model``): nothing is installed for it,
         no ``workspace_models`` row (PRD-287 US-404); a reused copy keeps the model it has
      2. Skills → workspace
      3. Plugins → workspace + assigned to cloned agent
      4. Tools → assigned to cloned agent (both runtime + display tables)
      5. OAuth warnings for tools that need connection
    """
    from .handlers_marketplace import install_plugin, install_skill

    result = CascadeResult()

    # --- 1. The model the new copy was given ---
    outcome = getattr(cloned_agent, MODEL_OUTCOME_ATTR, None)
    if outcome is not None:
        result.installed_dependencies.append(outcome.as_dependency(cloned_agent.id))

    # --- 2. Install skills to workspace ---
    if marketplace_agent.skills:
        for skill in marketplace_agent.skills:
            try:
                skill_result = await install_skill(db, workspace_id, {"skill_id": skill.id})
                status = "already_installed" if skill_result.get("already_enabled") else "installed"
                if not skill_result.get("success"):
                    status = "failed"
                result.installed_dependencies.append({
                    "type": "skill",
                    "name": skill.name,
                    "status": status,
                })
            except Exception as e:
                logger.warning("Cascade: failed to install skill %s: %s", skill.name, e)
                result.installed_dependencies.append({"type": "skill", "name": skill.name, "status": "failed"})

    # --- 3. Install plugins to workspace + assign to cloned agent ---
    await _cascade_plugins(db, workspace_id, marketplace_agent, cloned_agent, result, install_plugin)

    # --- 4. Copy tool assignments; an app that needs no sign-in is connected at once (D2) ---
    tool_names = _copy_tool_assignments(db, marketplace_agent.id, cloned_agent.id, workspace_id)
    _connect_no_sign_in_apps(db, workspace_id, tool_names)

    for tool_name in tool_names:
        result.installed_dependencies.append({
            "type": "tool",
            "name": tool_name,
            "status": "assigned",
        })

    # --- 5. OAuth warnings ---
    if tool_names:
        oauth_map = check_oauth_requirements(db, tool_names)
        for tool_name, needs_oauth in oauth_map.items():
            if needs_oauth:
                # Update the dependency entry with oauth info
                for dep in result.installed_dependencies:
                    if dep.get("type") == "tool" and dep.get("name") == tool_name:
                        dep["oauth_required"] = True
                result.warnings.append(OAUTH_WARNING.format(tool=tool_name))

    logger.info(
        "[CascadeInstaller] Agent '%s' (id=%d) → %d deps installed, %d warnings",
        cloned_agent.name, cloned_agent.id,
        len(result.installed_dependencies), len(result.warnings),
    )
    return result


async def _cascade_plugins(
    db: Session,
    workspace_id: UUID,
    marketplace_agent,
    cloned_agent,
    result: CascadeResult,
    install_plugin_fn,
) -> None:
    """
    Copy plugin assignments from marketplace agent to cloned agent.
    Also enables each plugin at the workspace level (idempotent).
    """
    from core.models.marketplace_plugins import AgentAssignedPlugin

    assigned = getattr(marketplace_agent, 'assigned_plugins', None)
    if not assigned:
        assigned = (
            db.query(AgentAssignedPlugin)
            .filter(AgentAssignedPlugin.agent_id == marketplace_agent.id)
            .all()
        )
    if not assigned:
        return

    for ap in assigned:
        plugin = getattr(ap, 'plugin', None)
        plugin_id = ap.plugin_id
        plugin_name = plugin.name if plugin else str(plugin_id)

        try:
            plugin_result = await install_plugin_fn(db, workspace_id, {"plugin_id": str(plugin_id)})
        except Exception as e:
            logger.warning("Cascade: failed to install plugin %s: %s", plugin_name, e)
            result.installed_dependencies.append({"type": "plugin", "name": plugin_name, "status": "failed"})
            continue

        if not plugin_result.get("success"):
            # A withdrawn or unapproved plugin: the agent is installed without it, and the answer says so.
            logger.warning("Cascade: plugin install returned failure for %s: %s", plugin_name, plugin_result.get("error"))
            result.installed_dependencies.append({"type": "plugin", "name": plugin_name, "status": "failed"})
            result.warnings.append(f"The plugin '{plugin_name}' could not be installed, so the agent does not have it.")
            continue

        # Assign plugin to cloned agent
        existing = (
            db.query(AgentAssignedPlugin)
            .filter(
                AgentAssignedPlugin.agent_id == cloned_agent.id,
                AgentAssignedPlugin.plugin_id == plugin_id,
            )
            .first()
        )
        if not existing:
            db.add(AgentAssignedPlugin(
                agent_id=cloned_agent.id,
                plugin_id=plugin_id,
                priority=getattr(ap, 'priority', 0) or 0,
            ))

        result.installed_dependencies.append({"type": "plugin", "name": plugin_name, "status": "installed"})

    db.flush()


def _copy_tool_assignments(
    db: Session,
    source_agent_id: int,
    target_agent_id: int,
    workspace_id: UUID,
) -> List[str]:
    """
    Copy tool assignments from a marketplace agent to a cloned workspace agent.
    Writes to TWO tables, and no connection row (PRD-286 §4.2):
      - agent_app_assignments (runtime — used by get_tools_for_agent)
      - agent_tool_assignments (display — used by marketplace browse)
    Returns list of tool_id strings that were copied.
    """
    from core.models.composio_cache import AgentAppAssignment

    # Read from legacy display table (what marketplace agents use)
    rows = db.execute(text("""
        SELECT tool_id FROM agent_tool_assignments
        WHERE agent_id = :agent_id AND enabled = true
    """), {"agent_id": source_agent_id}).fetchall()

    tool_names = [row[0] for row in rows if row[0]]
    if not tool_names:
        return []

    for tool_name in tool_names:
        upper_name = tool_name.upper()

        # --- Runtime table (AgentAppAssignment) ---
        existing = (
            db.query(AgentAppAssignment)
            .filter(
                AgentAppAssignment.agent_id == target_agent_id,
                AgentAppAssignment.app_name == upper_name,
            )
            .first()
        )
        if not existing:
            db.add(AgentAppAssignment(
                agent_id=target_agent_id,
                app_name=upper_name,
                app_type="EXTERNAL",
                is_active=True,
            ))

        # --- Legacy display table (agent_tool_assignments) ---
        legacy_exists = db.execute(text("""
            SELECT 1 FROM agent_tool_assignments
            WHERE agent_id = :agent_id AND tool_id = :tool_id
        """), {"agent_id": target_agent_id, "tool_id": tool_name}).first()

        if not legacy_exists:
            db.execute(text("""
                INSERT INTO agent_tool_assignments (agent_id, tool_id, enabled, created_at, updated_at)
                VALUES (:agent_id, :tool_id, true, NOW(), NOW())
            """), {"agent_id": target_agent_id, "tool_id": tool_name})

    db.flush()
    return [t.upper() for t in tool_names]


def _connect_no_sign_in_apps(db: Session, workspace_id: UUID, app_names: List[str]) -> List[str]:
    """PRD-286 D2: the apps that need no sign-in (cached ``NO_AUTH`` alone) are connected at once,
    through Connect's no-sign-in activation; nothing when Composio is not configured. Flushed,
    never committed: the cascade runs in its caller's transaction. Answers the apps connected."""
    from core.composio.client import composio_available
    from core.composio.entity_manager import EntityManager
    from core.composio.pending_connections import activate_no_sign_in, needs_no_sign_in
    from core.models.composio_cache import ComposioAppCache

    if not app_names or not composio_available():
        return []
    rows = (
        db.query(ComposioAppCache.app_name, ComposioAppCache.auth_schemes)
        .filter(func.upper(ComposioAppCache.app_name).in_([name.upper() for name in app_names]))
        .all()
    )
    apps = sorted({row.app_name.upper() for row in rows if needs_no_sign_in(row.auth_schemes)})
    if not apps:
        return []
    entity_manager = EntityManager(db)
    entity = entity_manager.get_or_create_entity(workspace_id, commit=False)
    for app in apps:
        activate_no_sign_in(entity_manager, entity["id"], app, commit=False)
    logger.info("[CascadeInstaller] Connected %s at once: no sign-in needed", ", ".join(apps))
    return apps


# ---------------------------------------------------------------------------
# Recipe dependency cascade
# ---------------------------------------------------------------------------

# F223 (night 6): a step whose helper was not installed (the plan's agent limit
# refused the clone) kept the marketplace agent, so the installed playbook showed
# a helper the workspace does not have, as if it were there.
HELPER_NOT_INSTALLED = (
    "Step {number} has no helper: '{helper}' was not installed in this workspace. "
    "Put one of your helpers on it before the playbook runs."
)
A_HELPER = "a helper"


@dataclass
class _Clones:
    """The workspace's agents a recipe's install cloned or reused, by the marketplace
    agent's name and id; the tools their cascades installed; the helpers refused."""
    by_name: Dict[str, int] = field(default_factory=dict)
    by_marketplace_id: Dict[int, int] = field(default_factory=dict)
    tools: List[str] = field(default_factory=list)
    refused: Dict[int, str] = field(default_factory=dict)

    def workspace_ids(self) -> set:
        return set(self.by_name.values()) | set(self.by_marketplace_id.values())


def _recommended_agent_names(marketplace_recipe) -> List[str]:
    """The agents a marketplace recipe asks for: ``recommended_agents``, else its
    template definition's suggested or recommended agents (seed data), else its metadata's."""
    recommended = marketplace_recipe.recommended_agents or []
    if not recommended and hasattr(marketplace_recipe, 'template_definition'):
        tmpl_def = marketplace_recipe.template_definition
        if isinstance(tmpl_def, dict):
            recommended = tmpl_def.get("suggested_agents", []) or tmpl_def.get("recommended_agents", [])
    if not recommended:
        metadata = getattr(marketplace_recipe, 'metadata', None)
        if isinstance(metadata, dict):
            recommended = metadata.get("suggested_agents", []) or metadata.get("recommended_agents", [])
    return [name for name in recommended if name and isinstance(name, str)]


def _marketplace_agent_named(db: Session, agent_name: str):
    """The approved marketplace agent called ``agent_name`` (case-insensitive), if any."""
    from core.models.core import Agent

    return (
        db.query(Agent)
        .filter(
            func.lower(Agent.name) == agent_name.lower(),
            Agent.owner_type == 'marketplace',
            Agent.is_approved == True,  # noqa: E712 -- SQL comparison
        )
        .first()
    )


async def _install_recommended_agent(
    db: Session, workspace_id: UUID, agent_name: str, user_id_int: Optional[int],
    result: CascadeResult, clones: _Clones, helper_named: Optional[Callable[[Session, str], Any]] = None,
) -> None:
    """Clone one recommended agent (or reuse the workspace's clone of it, as a package
    installs its agents first) and cascade its own dependencies. A refusal (the plan's
    agent limit) is a warning, and the helper is remembered as refused. ``helper_named``
    finds the agent by name: the Marketplace's by default, a module's own for a module's
    Playbook (PRD-290 §5.2)."""
    marketplace_agent = (helper_named or _marketplace_agent_named)(db, agent_name)
    if not marketplace_agent:
        result.warnings.append(f"Recommended agent '{agent_name}' not found in marketplace — skipped.")
        return
    try:
        cloned_agent = workspace_clone_of(db, workspace_id, marketplace_agent)
        if cloned_agent is None:
            cloned_agent, final_name = clone_agent_to_workspace(db, workspace_id, marketplace_agent, user_id_int)
            result.cloned_items.append({"type": "agent", "name": final_name, "id": cloned_agent.id})
            # Increment install count on marketplace agent
            marketplace_agent.install_count = (marketplace_agent.install_count or 0) + 1
        clones.by_name[marketplace_agent.name] = cloned_agent.id
        clones.by_marketplace_id[marketplace_agent.id] = cloned_agent.id
        agent_cascade = await cascade_agent_dependencies(db, workspace_id, marketplace_agent, cloned_agent)
        result.merge(agent_cascade)
        clones.tools.extend(dep["name"] for dep in agent_cascade.installed_dependencies if dep.get("type") == "tool")
    except Exception as e:
        logger.exception("Cascade: failed to clone agent '%s'", agent_name)
        clones.refused[marketplace_agent.id] = marketplace_agent.name
        result.warnings.append(f"Failed to install agent '{agent_name}': {e}")


def _step_agent_id(step: Any) -> Optional[int]:
    if not isinstance(step, dict) or step.get("agent_id") in (None, ""):
        return None
    try:
        return int(step["agent_id"])
    except (TypeError, ValueError):
        return None


def _unpin_foreign_helpers(db: Session, cloned_recipe, clones: _Clones) -> List[str]:
    """F223: after the clones and the remap, a fresh install's steps may only name
    this workspace's agents: the ones its install cloned or reused. A step still
    naming another (the marketplace agent whose clone was refused) is left with no
    helper, saying which one it needs, and the install warns which step needs one."""
    from sqlalchemy.orm.attributes import flag_modified

    steps = cloned_recipe.steps if isinstance(cloned_recipe.steps, list) else []
    ours = clones.workspace_ids()
    new_steps, warnings = [], []
    for number, step in enumerate(steps, start=1):
        agent_id = _step_agent_id(step)
        if agent_id is None or agent_id in ours:
            new_steps.append(step)
            continue
        helper = clones.refused.get(agent_id) or step.get("agent_name") or A_HELPER
        new_steps.append({**step, "agent_id": None, "needs_helper": helper})
        warnings.append(HELPER_NOT_INSTALLED.format(number=number, helper=helper))
    if warnings:
        cloned_recipe.steps = new_steps
        flag_modified(cloned_recipe, "steps")
        db.flush()
    return warnings


def _recipe_oauth_warnings(db: Session, marketplace_recipe, cascaded_tools: List[str], result: CascadeResult) -> None:
    """Warn about OAuth connections the recipe's required tools need and its agents' cascades did not cover."""
    recipe_tools = marketplace_recipe.required_tools or []
    if not recipe_tools:
        metadata = getattr(marketplace_recipe, 'metadata', None)
        if isinstance(metadata, dict):
            recipe_tools = metadata.get("required_tools", [])

    uncovered_tools = [t.upper() for t in recipe_tools if t.upper() not in cascaded_tools]
    if not uncovered_tools:
        return
    oauth_map = check_oauth_requirements(db, uncovered_tools)
    for tool_name, needs_oauth in oauth_map.items():
        # Only warn if not already warned by agent cascade
        existing_warnings = {w.split(" requires")[0] for w in result.warnings if "requires" in w}
        if needs_oauth and tool_name not in existing_warnings:
            result.warnings.append(OAUTH_WARNING.format(tool=tool_name))


async def cascade_recipe_dependencies(
    db: Session,
    workspace_id: UUID,
    marketplace_recipe,
    cloned_recipe,
    user_id_int: Optional[int] = None,
    remap_steps: bool = True,
    helper_named: Optional[Callable[[Session, str], Any]] = None,
) -> CascadeResult:
    """
    After cloning a marketplace recipe, auto-install its dependencies:
      1. Clone each recommended agent from the marketplace, or reuse the
         workspace's clone of it (a package installs its agents first)
      2. Cascade each agent's dependencies (model, skills, tools)
      3. Remap recipe steps to point to the workspace's agent IDs; a re-install
         passes remap_steps=False, so the workspace's own copy is left as it is.
         A step still naming an agent the workspace does not have (its clone was
         refused) is left with no helper (F223)
      4. Warn about OAuth connections for required_tools
    ``helper_named`` finds a recommended agent by name (the Marketplace's by default).
    """
    result = CascadeResult()
    clones = _Clones()
    for agent_name in _recommended_agent_names(marketplace_recipe):
        await _install_recommended_agent(db, workspace_id, agent_name, user_id_int, result, clones, helper_named)

    if remap_steps and (clones.by_name or clones.by_marketplace_id) and cloned_recipe.steps:
        _remap_recipe_steps(db, cloned_recipe, clones.by_name, clones.by_marketplace_id)
    if remap_steps:
        result.warnings.extend(_unpin_foreign_helpers(db, cloned_recipe, clones))

    _recipe_oauth_warnings(db, marketplace_recipe, clones.tools, result)
    logger.info(
        "[CascadeInstaller] Recipe '%s' → %d agents cloned, %d deps, %d warnings",
        cloned_recipe.name, len(clones.by_name), len(result.installed_dependencies), len(result.warnings),
    )
    return result


def _remap_recipe_steps(
    db: Session,
    cloned_recipe,
    agent_name_to_id: Dict[str, int],
    marketplace_id_to_cloned_id: Optional[Dict[int, int]] = None,
) -> None:
    """
    Walk the recipe's steps and remap agent references to newly cloned IDs.

    Steps may reference agents by:
      - agent_name (string) — matched by name (case-insensitive)
      - agent_id (int) — matched by marketplace agent ID → cloned ID map
      - prompt_template text — fuzzy match agent name in prompt text
      - (none) — round-robin assign from cloned agents list

    A fixed generate_document step renders a template and has no agent: it is
    never given one (PRD-251 US-120). The steps are new dicts: the clone never
    shares its steps with the marketplace row it was copied from.
    """
    from sqlalchemy.orm.attributes import flag_modified

    from core.models.core import PLAYBOOK_DOCUMENT_STEP

    if not isinstance(cloned_recipe.steps, list):
        return
    steps = [dict(step) if isinstance(step, dict) else step for step in cloned_recipe.steps]

    id_map = marketplace_id_to_cloned_id or {}
    cloned_ids = list(agent_name_to_id.values())
    changed = False

    for idx, step in enumerate(steps):
        if not isinstance(step, dict) or step.get("type") == PLAYBOOK_DOCUMENT_STEP:
            continue

        matched = False

        # 1. Match by agent_name (exact, case-insensitive)
        step_agent_name = step.get("agent_name")
        if step_agent_name:
            for original_name, cloned_id in agent_name_to_id.items():
                if step_agent_name.lower() == original_name.lower():
                    step["agent_id"] = cloned_id
                    changed = True
                    matched = True
                    break

        # 2. Fallback: match by agent_id (marketplace ID → cloned ID)
        if not matched and id_map:
            step_agent_id = step.get("agent_id")
            if step_agent_id and step_agent_id in id_map:
                step["agent_id"] = id_map[step_agent_id]
                changed = True
                matched = True

        # 3. Fallback: fuzzy-match agent name in prompt_template text
        if not matched and not step.get("agent_id") and agent_name_to_id:
            prompt = (step.get("prompt_template") or "").lower()
            if prompt:
                for original_name, cloned_id in agent_name_to_id.items():
                    if original_name.lower() in prompt:
                        step["agent_id"] = cloned_id
                        changed = True
                        matched = True
                        break

        # 4. Last resort: round-robin assign from cloned agents
        if not matched and not step.get("agent_id") and cloned_ids:
            step["agent_id"] = cloned_ids[idx % len(cloned_ids)]
            changed = True

    if changed:
        cloned_recipe.steps = steps
        flag_modified(cloned_recipe, "steps")
        db.flush()
