"""PRD-299 wave 4 (agents): what a server key holding ``agents:write`` may set of an agent with the three
agent-setting actions, on a server key's turn.

Each action names its agent by ``agent_id``. The agent is one of the key's workspace that is not protected
(``core.security.server_key_agents``): Auto, the platform's own agents, an agent only a role sees and a row
another owner holds are refused with ``PROTECTED_REFUSAL``, and another workspace's agent answers as one that is
not there. So a key never changes Auto's soul through a persona. Besides:

- ``platform_set_agent_persona``: the persona is an active global one or one of the key's workspace (the
  handler's own check, on every turn);
- ``platform_set_agent_model_config``: never a session agent (``agent_key_writes.SESSION_REFUSAL``: a session
  runs on a person's paired machine). The model passes the route's own checks (``checked_model_config``: the
  catalogue, the policy, the owner's limit) and ``max_tokens`` the model's output limit, in the handler;
- ``platform_set_agent_plugins``: each plugin the agent does not hold now is approved, active and switched on for
  the workspace (``catalogue_key_lookups.plugin_switched_on``, as ``platform_assign_plugin_to_agent``'s key rule
  reads it); one that is not refuses the whole call. A plugin the agent holds already may be kept, reordered or
  taken away though it was withdrawn since. The call waits for a person when it gives the agent a plugin it does not
  hold now (``key_waits``): a plugin widens what the agent may run and switches its skills on for the workspace.
  A call that only removes or reorders runs on the call. Before anybody is asked the call is put to ``key_rule``
  (``modules.tools.execution.key_pre_ask``), and the handler holds the same rule again on the run after the yes.
  The card (``plugins_card``) names each plugin added and removed by name and slug, and the skills switched on.

A field sent as null is not sent (``agent_key_writes.as_sent``). None of these rows has a maker column: the tool
log's row names the key. Every other turn is the handler's.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Set, Tuple

from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.agent_config_fields import MODEL_CONFIG, SET_PLUGINS

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]
Targets = Tuple[List[Any], List[Any]]

COULD_NOT_CHECK = "This call could not be checked, so nothing was asked or changed. Try again."
PLUGIN, SKILLS = "plugin", "skills"
ADDED, REMOVED = "added", "taken away"
KEPT_OFF = "kept, though withdrawn or switched off since"
SKILLS_ON = "switches on and gives the skills: {names}"
NO_SKILLS = "switches on no skill"
SHOWN = 80  # characters of a name on a card (subject_targets.NAME_CHARS)
SKILLS_SHOWN = 10


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _agent(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Any:
    from core.models import Agent
    from modules.tools.discovery.agent_config_fields import AGENT_ID, agent_number

    number = agent_number(params.get(AGENT_ID))
    if number is None:
        return None
    return db.query(Agent).filter(Agent.id == number, Agent.workspace_id == workspace_id).first()


def _plugins_refusal(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Optional[str]:
    """Why a plugin the call gives the agent is not one a key may give: not approved, active and switched on.
    Only a plugin the agent does not hold now is judged, so a call that keeps or reorders a plugin withdrawn
    since is not refused for it: it waits for a person (``key_waits``)."""
    from modules.tools.discovery.agent_config_fields import plugin_ids
    from modules.tools.discovery.agent_key_writes import PLUGIN_NOT_ON
    from modules.tools.discovery.catalogue_key_lookups import PLUGIN_ID, plugin_switched_on

    agent = _agent(db, workspace_id, params)
    now = held_now(db, agent.id) if agent is not None else set()
    for wanted in plugin_ids(params):
        if str(wanted) not in now and plugin_switched_on(db, workspace_id, {PLUGIN_ID: str(wanted)}) is None:
            return PLUGIN_NOT_ON
    return None


def key_refusal(db: Any, workspace_id: Any, action: str, params: Mapping[str, Any]) -> Optional[str]:
    """Why a server key's call of ``action`` is refused (see the module); None when it may go on."""
    from core.security.server_key_agents import key_agent_refusal
    from modules.tools.discovery.agent_config_fields import AGENT_ID, call_problem

    problem = call_problem(action, params)
    if problem:
        return problem
    refused = key_agent_refusal(db, workspace_id, params.get(AGENT_ID))
    if refused is not None:
        return refused[1]
    if action == MODEL_CONFIG:
        from core.cli_runtime import RUNTIME_CLI, runtime_kind_of
        from modules.tools.discovery.agent_key_writes import SESSION_REFUSAL

        agent = _agent(db, workspace_id, params)
        return SESSION_REFUSAL if runtime_kind_of(agent.configuration) == RUNTIME_CLI else None
    return _plugins_refusal(db, workspace_id, params) if action == SET_PLUGINS else None


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule a key's call is put to before anybody is asked (``key_pre_ask``) and by the handler's wrapper:
    None when it may go on, else the refusal that is the call's answer. Fails closed."""
    from modules.tools.discovery.agent_key_writes import as_sent

    try:
        said = await run_in_threadpool(key_refusal, db, workspace_id, action, as_sent(params or {}))
    except Exception:  # noqa: BLE001 — logged; a call that cannot be checked changes nothing
        logger.exception("[agent-config] could not check a key's %s", action)
        return _failed(COULD_NOT_CHECK)
    return _failed(said) if said else None


def a_keys_config_write(action: str) -> Callable[[Handler], Handler]:
    """Wrap ``action``'s handler: on a server key's turn the call (nulls not sent) is put to ``key_rule`` first,
    then given to the handler; every other turn is the handler's."""
    def wrap(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            if not _server_key_turn():
                return await handler(db, workspace_id, params)
            refusal = await key_rule(db, workspace_id, action, params)
            if refusal is not None:
                return refusal
            from modules.tools.discovery.agent_key_writes import as_sent

            return await handler(db, workspace_id, as_sent(params or {}))
        return wrapped
    return wrap


def held_now(db: Any, agent_id: int) -> Set[str]:
    """The plugin ids agent ``agent_id`` holds now, as text."""
    from core.models.marketplace_plugins import AgentAssignedPlugin

    rows = db.query(AgentAssignedPlugin.plugin_id).filter(AgentAssignedPlugin.agent_id == agent_id).all()
    return {str(row.plugin_id) for row in rows}


def key_waits(db: Any, workspace_id: Any, action: str, params: Mapping[str, Any]) -> bool:
    """Whether a key's ``platform_set_agent_plugins`` call waits for a person: when it gives the agent a plugin it
    does not hold now, when it keeps one that has been withdrawn or switched off since (the new set gives the
    agent that plugin's skills again), and when the call cannot be judged (no such agent, a list that is not
    one). A call that only takes plugins away, or reorders ones still on, runs on the call."""
    from modules.tools.discovery.agent_config_fields import plugin_ids, plugins_problem

    if action != SET_PLUGINS:
        return False
    agent = _agent(db, workspace_id, params)
    if agent is None or plugins_problem(params):
        return True
    now, wanted = held_now(db, agent.id), [str(one) for one in plugin_ids(params)]
    return any(one not in now for one in wanted) or bool(_kept_though_off(db, workspace_id, wanted, now))


def _kept_though_off(db: Any, workspace_id: Any, wanted: List[str], now: Set[str]) -> List[str]:
    """The plugins of ``wanted`` the agent holds now that are no longer approved, active and switched on."""
    from modules.tools.discovery.catalogue_key_lookups import PLUGIN_ID, plugin_switched_on

    return [one for one in wanted if one in now and plugin_switched_on(db, workspace_id, {PLUGIN_ID: one}) is None]


def _plugin_target(plugin: Any, how: str) -> Any:
    from modules.tools.execution.subject_targets import Target

    slug = str(plugin.slug)[:SHOWN]
    return Target(PLUGIN, slug, PLUGIN, str(plugin.name)[:SHOWN], f"Marketplace plugin {slug}, {how}")


def _skills_target(db: Any, wanted: List[Any]) -> Any:
    """The skills the new set switches on and gives the agent, by name."""
    from core.models.core import Skill
    from modules.tools.execution.subject_targets import Target
    from services.agent_plugin_set import materialised_skills

    valid = materialised_skills(db, wanted)[1]
    names = sorted(row.name for row in db.query(Skill.name).filter(Skill.id.in_(valid)).all()) if valid else []
    shown = ", ".join(str(name)[:SHOWN] for name in names[:SKILLS_SHOWN])
    more = f" and {len(names) - SKILLS_SHOWN} more" if len(names) > SKILLS_SHOWN else ""
    return Target(SKILLS, len(names), SKILLS, label=SKILLS_ON.format(names=shown + more) if names else NO_SKILLS)


def plugins_card(db: Any, workspace_id: Any, params: Mapping[str, Any], found: List[Any],
                 missing: List[Any]) -> Targets:
    """``(found, missing)`` for a key's ``platform_set_agent_plugins`` card: each plugin added, taken away, or
    kept though withdrawn since, by name and slug, and the skills switched on (the card already names the agent).
    A plugin the key may not give is missing, in ``PLUGIN_NOT_ON``."""
    from core.models.marketplace_plugins import MarketplacePlugin
    from modules.tools.discovery.agent_config_fields import plugin_ids
    from modules.tools.discovery.agent_key_writes import PLUGIN_NOT_ON
    from modules.tools.execution.subject_targets import Target

    agent = _agent(db, workspace_id, params)
    if agent is None or _plugins_refusal(db, workspace_id, params):
        return found, [*missing, Target(PLUGIN, None, PLUGIN, why=PLUGIN_NOT_ON)]
    wanted, now = plugin_ids(params), held_now(db, agent.id)
    named = {str(row.id): row for row in db.query(MarketplacePlugin).filter(
        MarketplacePlugin.id.in_([*wanted, *now])).all()}
    added = [_plugin_target(named[str(one)], ADDED) for one in wanted if str(one) not in now and str(one) in named]
    gone = [_plugin_target(named[one], REMOVED) for one in sorted(now - {str(w) for w in wanted}) if one in named]
    off = [_plugin_target(named[one], KEPT_OFF)
           for one in _kept_though_off(db, workspace_id, [str(w) for w in wanted], now) if one in named]
    return [*found, *added, *gone, *off, _skills_target(db, wanted)], missing


__all__ = ["COULD_NOT_CHECK", "a_keys_config_write", "held_now", "key_refusal", "key_rule", "key_waits",
           "plugins_card"]
