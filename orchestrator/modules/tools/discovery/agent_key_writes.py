"""PRD-299 Wave 2 (US-201): the agents category's writes on a server key's turn (scope ``agents:write``).

A key holding ``agents:write`` changes its workspace's agents and the instructions they carry (rule W1):
an agent's name, description, persona (``system_prompt``), job title, tags, its model and temperature by
the checks each handler already makes (``agent_model_checks``, the model limit, the catalogue), its thinking
level (off, low, medium or high, checked by ``agent_thinking_level``: the owner's word, 18 Dec 2026), the
skills that are instructions alone, and a heartbeat's timer and prompt. It never sets an owner's dial or
anything that widens what an agent may use, run or read (rule W2). Each such field in a key's call is
refused with a sentence naming it, every time, and nothing is changed:

- ``team``: an agent's team decides which team's documents it reads (``core.team_access``);
- ``reports_to_id``: the org chart decides which agents may change which (PRD-140);
- a session agent: ``runtime`` other than ``api``, and a session agent's runtime, CLI or model. A session
  runs on a person's paired machine;
- ``status`` other than ``inactive``: a key may stop an agent; setting one active again is a person's;
- ``agent_type`` other than the four the tool offers (never ``system``), and a new name another agent of
  the workspace carries (Auto's among them: a new agent's is refused by the create's own namesake check);
- a heartbeat's ``auto_act``, ``proactive_level`` and ``notification_channel``: whether and how far it
  acts on its own, and a channel that can reach outside the workspace, are the owner's;
- any other field the action takes that is not on the key's list (``KEY_FIELDS``).

``platform_assign_plugin_to_agent`` waits for a person (PRD-299 Wave 3): a plugin brings commands, hooks,
agents and skills with scripts, which widen what the agent may run. Before anybody is asked, the call is
refused when the agent is not one a key may change, or when the plugin (named by ``plugin_slug`` or a
well-formed ``plugin_id``) is not an approved, active plugin the workspace has switched on. A skill is a
key's to give only when it brings no tools (``tools_schema``) and no script files (``skill_files``) of its
own; taking one away is always a key's.

A field a key's call sends as null is not sent: the rules judge, and the handler is given, the call without
it (``as_sent``). So a null never stores or clears what the rules did not judge, such as a heartbeat's
``auto_act`` or a session agent's model.

Each action that targets an agent refuses a protected one (Auto, the platform's own agents:
``core.security.server_key_agents``), whatever names it. A key's call names nobody, so what it makes is
recorded as the key's: an agent it creates carries ``created_by`` = the key (``sdk:<key id>``), and a
heartbeat it configures carries ``configured_by`` the same way. Its row in the tool log names the key for
every call (PRD-299 section 5.4). A key's call runs on a session of its own that nothing else commits, so
a key's write commits on success, as the other write handlers do. None of these writes starts any work:
an agent does nothing until something runs it, and a heartbeat's later runs are the scheduler's, the
workspace's own.

Any other turn runs each handler as before.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, FrozenSet, Mapping, Optional

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

CREATE = "platform_create_agent"
UPDATE = "platform_update_agent"
DELETE = "platform_delete_agent"
ASSIGN_SKILL = "platform_assign_skill_to_agent"
UNASSIGN_SKILL = "platform_unassign_skill_from_agent"
ASSIGN_PLUGIN = "platform_assign_plugin_to_agent"
HEARTBEAT = "platform_configure_agent_heartbeat"

NAMES = frozenset({"agent_id", "agent_name"})
SKILL = frozenset({"skill_id", "skill_name"})
MADE = frozenset({"description", "system_prompt", "tags", "job_title", "model_id", "model", "provider",
                  "temperature", "runtime"})
KEY_FIELDS: Mapping[str, FrozenSet[str]] = {
    CREATE: MADE | {"name", "agent_type"},
    UPDATE: MADE | NAMES | {"new_name", "status", "thinking_level"},  # thinking_level: the owner's word, 18 Dec 2026
    DELETE: NAMES,
    ASSIGN_SKILL: NAMES | SKILL,
    ASSIGN_PLUGIN: NAMES | {"plugin_id", "plugin_slug"},
    UNASSIGN_SKILL: NAMES | SKILL,
    HEARTBEAT: NAMES | {"enabled", "interval_minutes", "prompt", "checklist", "active_hours_start",
                        "active_hours_end"},
}
REFUSED_FIELDS: Mapping[str, str] = {
    "team": ("A key does not set an agent's team: the team decides which team's documents the agent reads. "
             "A person sets it in Studio."),
    "reports_to_id": ("A key does not set who an agent reports to: the org chart decides which agents may "
                      "change which. A person sets it in Studio."),
    "auto_act": "A key does not set whether a heartbeat acts on what it finds: that is the owner's setting.",
    "proactive_level": "A key does not set how far a heartbeat acts on its own: that is the owner's setting.",
    "notification_channel": ("A key does not set where a heartbeat reports: a channel can reach outside the "
                             "workspace, and it is the owner's setting."),
}
NOT_A_KEYS_FIELD = "A key does not set '{field}' on an agent: a person sets it in Studio."
SESSION_REFUSAL = ("A key does not make an agent a session agent, or change a session agent's runtime, CLI or "
                   "model: a session runs on a person's paired machine.")
STATUS_REFUSAL = "A key may stop an agent (status 'inactive'); setting one active is a person's choice."
NAME_TAKEN = ("A key does not give an agent another agent's name: '{name}' is already an agent's in this "
              "workspace.")
TYPE_REFUSAL = "A key makes an agent of type chatbot, worker, researcher or coder."
PLUGIN_NOT_ON = ("A key gives an agent only a plugin the workspace has switched on: no approved plugin by that "
                 "plugin_id or plugin_slug is. A person switches plugins on in Studio.")
SKILL_BRINGS_MORE = ("A key gives an agent only a skill that is instructions alone: '{name}' brings tools or "
                     "scripts of its own. A person gives it in Studio.")
KEY_AGENT_TYPES = frozenset({"chatbot", "worker", "researcher", "coder"})
KEY_STATUS = "inactive"
API_RUNTIME = "api"
RUNTIME_KEYS = frozenset({"runtime", "provider", "model"})
SCRIPT_FILE = "script"
CONFIGURED_BY = "configured_by"
AGENT_TARGETS = frozenset({UPDATE, DELETE, ASSIGN_SKILL, UNASSIGN_SKILL, ASSIGN_PLUGIN, HEARTBEAT})


def a_keys_agent_write(action: str) -> Callable[[Handler], Handler]:
    """Wrap the handler of ``action``: on a server key's turn it runs by the key's rules (module
    docstring); on any other turn as before."""
    def wrap(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            from core.security.surface import server_key_turn

            if not server_key_turn():
                return await handler(db, workspace_id, params)
            return await _as_a_key(action, handler, db, workspace_id, params)
        return wrapped
    return wrap


async def _as_a_key(action: str, handler: Handler, db: Any, workspace_id: Any,
                    params: Dict[str, Any]) -> Dict[str, Any]:
    """The key's call: refused by the key's rules (``refusal_on_a_keys_turn``), else run, recorded and
    committed. The rules and the handler read the same call: the one ``as_sent`` gives."""
    sent = as_sent(params)
    refusal = await refusal_on_a_keys_turn(db, workspace_id, action, sent)
    if refusal is not None:
        logger.info("[agents] a server key's %s refused: %s", action, refusal["error"])
        return refusal
    result = await handler(db, workspace_id, _as_the_key_sends_it(action, sent))
    if isinstance(result, dict) and result.get("success"):
        from core.security.surface import server_key_principal

        await run_in_threadpool(_recorded, db, workspace_id, action, result, server_key_principal())
    return result


async def refusal_on_a_keys_turn(db: Any, workspace_id: Any, action: str,
                                 params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Why a key's call of ``action`` does not run: refused before anything is read when it sets what no key
    sets, then for a protected agent, a skill that brings more than instructions or a plugin the workspace
    has not switched on; None when it may run. The handler's wrapper asks it, and so does the check made
    before a person is asked (``modules.tools.execution.key_pre_ask``), so nobody is asked about a call these
    rules refuse. Both judge the call as the handler is given it (``as_sent``): a field sent as null is not
    sent."""
    sent = as_sent(params)
    refusal = field_refusal(action, sent) or _value_refusal(action, sent)
    if refusal is None:
        refusal = await run_in_threadpool(_target_refusal, db, workspace_id, action, sent)
    return refusal


def as_sent(params: Mapping[str, Any]) -> Dict[str, Any]:
    """A key's call as its rules judge it and its handler is given it: a copy without any field sent as
    null. A null is not a value a key sets, and a handler that reads a field by its presence (the
    heartbeat's ``auto_act``, a session agent's ``model``) would otherwise store or clear something the
    rules never judged."""
    return {field: value for field, value in params.items() if value is not None}


def field_refusal(action: str, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The refusal of the first field the action takes (``declared_fields``) that the key's call sets and
    that is not on the key's list, naming it; None when every such field is the key's. ``params`` is the
    call as sent (``as_sent``), so every field in it is one the call sets. A key the action does not take
    is the dispatcher's to refuse (F182); one it keeps under another name is not a field."""
    allowed = KEY_FIELDS.get(action, frozenset())
    taken = declared_fields(action) | frozenset(REFUSED_FIELDS)
    for field in sorted(params):
        if field in allowed or field not in taken:
            continue
        sentence = REFUSED_FIELDS.get(field) or NOT_A_KEYS_FIELD.format(field=field)
        return {**_refused(sentence), "refused_field": field}
    return None


def declared_fields(action: str) -> FrozenSet[str]:
    """The fields ``action`` takes: its schema's properties and the ones its handler reads (``accepts``)."""
    from modules.tools.discovery.action_registry import get_action_registry

    definition = get_action_registry().get(action)
    if definition is None:
        return frozenset()
    properties = (definition.parameters or {}).get("properties") or {}
    return frozenset(properties) | frozenset(getattr(definition, "accepts", ()) or ())


def _value_refusal(action: str, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """A field the key may set, set to a value only a person may give it."""
    runtime = params.get("runtime")
    if runtime is not None and str(runtime).strip().lower() != API_RUNTIME:
        return {**_refused(SESSION_REFUSAL), "refused_field": "runtime"}
    status = params.get("status")
    if action == UPDATE and status is not None and str(status).strip().lower() != KEY_STATUS:
        return {**_refused(STATUS_REFUSAL), "refused_field": "status"}
    agent_type = params.get("agent_type")
    if action == CREATE and agent_type is not None and str(agent_type) not in KEY_AGENT_TYPES:
        return {**_refused(TYPE_REFUSAL), "refused_field": "agent_type"}
    return None


def _target_refusal(db: Any, workspace_id: Any, action: str, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The refusal of the agent the call names (protected, or a session agent's runtime), or of the skill it
    gives; None when the handler may run (an agent or skill it cannot find, it answers itself)."""
    if action not in AGENT_TARGETS:
        return None
    from core.security.server_key_agents import PROTECTED_REFUSAL, is_protected_agent
    from modules.tools.discovery.handlers_assignments import resolve_agent

    agent = resolve_agent(db, workspace_id, dict(params))[0]
    if agent is None:
        return None
    if is_protected_agent(agent):
        return _refused(PROTECTED_REFUSAL)
    if action == UPDATE:
        return _update_refusal(db, workspace_id, agent, params)
    if action == ASSIGN_SKILL:
        return _skill_refusal(db, workspace_id, params)
    if action == ASSIGN_PLUGIN:
        return _plugin_refusal(db, workspace_id, params)
    return None


def _plugin_refusal(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The refusal of a plugin the workspace has not switched on (or one not approved and active, or named in
    no well-formed way); None for one it has."""
    from modules.tools.discovery.catalogue_key_lookups import plugin_switched_on

    return None if plugin_switched_on(db, workspace_id, params) is not None else _refused(PLUGIN_NOT_ON)


def _update_refusal(db: Any, workspace_id: Any, agent: Any, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The refusal of an update that changes a session agent's runtime, or gives the agent a name another
    agent of the workspace carries (Auto's among them); None otherwise."""
    if _touches_a_session(agent, params):
        return {**_refused(SESSION_REFUSAL), "refused_field": "runtime"}
    said = str(params.get("new_name") or "").strip()
    if not said:
        return None
    from sqlalchemy import func

    from core.models import Agent

    taken = (db.query(Agent.id)
             .filter(Agent.workspace_id == workspace_id, Agent.id != agent.id,
                     func.lower(func.trim(Agent.name)) == said.lower())
             .first())
    return {**_refused(NAME_TAKEN.format(name=said)), "refused_field": "new_name"} if taken else None


def _touches_a_session(agent: Any, params: Mapping[str, Any]) -> bool:
    """Whether the call changes a session agent's runtime, CLI or model."""
    from core.cli_runtime import RUNTIME_CLI, runtime_kind_of

    return runtime_kind_of(agent.configuration) == RUNTIME_CLI and any(
        params.get(key) is not None for key in RUNTIME_KEYS)


def _skill_refusal(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The refusal of a skill that brings tools or scripts of its own; None for one that is instructions
    alone, or one the handler will not find (it answers itself)."""
    from modules.tools.discovery.handlers_assignments import _installed_skills, _pick_installed_skill

    skill, refusal = _pick_installed_skill(_installed_skills(db, workspace_id), params.get("skill_id"),
                                           params.get("skill_name"))
    if refusal is not None or skill is None:
        return None
    if brings_more_than_instructions(db, skill):
        return _refused(SKILL_BRINGS_MORE.format(name=skill.name))
    return None


def brings_more_than_instructions(db: Any, skill: Any) -> bool:
    """Whether ``skill`` brings tools (its ``tools_schema``) or a script file of its own."""
    from core.models.core import SkillFile

    schema = skill.tools_schema
    if (bool(schema.get("tools")) if isinstance(schema, dict) else bool(schema)):
        return True
    script = (db.query(SkillFile.id)
              .filter(SkillFile.skill_id == skill.id, SkillFile.file_type == SCRIPT_FILE).first())
    return script is not None


def _as_the_key_sends_it(action: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """The call as the handler gets it: a key's new agent runs on the platform's models, whatever runtime
    the install gives new agents by default."""
    if action == CREATE and params.get("runtime") is None:
        return {**params, "runtime": API_RUNTIME}
    return params


def _recorded(db: Any, workspace_id: Any, action: str, result: Mapping[str, Any], principal: Optional[str]) -> None:
    """The key's change, recorded as the key's (a new agent's ``created_by`` is ``principal``, the key) and
    committed: nothing else commits a key's session."""
    if action == CREATE:
        from core.models import Agent

        made = (result.get("agent") or {}).get("id")
        (db.query(Agent).filter(Agent.workspace_id == workspace_id, Agent.id == made)
         .update({Agent.created_by: principal}, synchronize_session=False))
    db.commit()


def as_configured(heartbeat: Mapping[str, Any]) -> Dict[str, Any]:
    """A heartbeat about to be written, saying who configured it: on a server key's turn the key
    (``configured_by``); on any other turn no key, so a mark a key left goes with the change."""
    from core.security.surface import server_key_principal

    kept = {key: value for key, value in heartbeat.items() if key != CONFIGURED_BY}
    principal = server_key_principal()
    return {**kept, CONFIGURED_BY: principal} if principal else kept


def _refused(sentence: str) -> Dict[str, Any]:
    return {"success": False, "error": sentence}


__all__ = ["ASSIGN_PLUGIN", "ASSIGN_SKILL", "CONFIGURED_BY", "CREATE", "DELETE", "HEARTBEAT", "KEY_FIELDS",
           "NAME_TAKEN", "NOT_A_KEYS_FIELD", "PLUGIN_NOT_ON", "REFUSED_FIELDS", "SESSION_REFUSAL", "SKILL_BRINGS_MORE",
           "STATUS_REFUSAL", "TYPE_REFUSAL", "UNASSIGN_SKILL", "UPDATE", "a_keys_agent_write", "as_configured",
           "as_sent", "brings_more_than_instructions", "field_refusal", "refusal_on_a_keys_turn"]
