"""PRD-299 Wave 3 (marketplace, skills): what a server key's approval card names, for the catalogue's waits.

A card a key's call raises names what the call acts on (F091), from the ids it carries
(``modules.tools.execution.subject_targets.resolve_targets``). The catalogue's waiting actions name things
those ids do not reach, so on a server key's turn their card is given its names here:

- ``platform_install_plugin``: the plugin, by its name and slug;
- ``platform_install_marketplace_agent``: the Marketplace listing, by its name and id. Its ``agent_id`` is a
  listing the Marketplace owns, not an agent of the workspace, so it is not looked up as one;
- ``platform_install_skill``: the Marketplace skill, by its stored name and id;
- ``platform_assign_plugin_to_agent``: the plugin, beside the agent the card already names;
- ``platform_delete_workspace_skill``: the skill, by its name and id, and how many of the workspace's agents
  hold it (each loses it);
- ``platform_run_skill_script``: the skill, the script and its arguments;
- ``platform_install_marketplace_playbook`` and ``platform_submit_marketplace_playbook`` (PRD-299 Wave 4): the
  Marketplace Playbook or the workspace's Playbook, as ``playbook_marketplace_key_writes`` names it;
- ``platform_uninstall_skill``: the Marketplace skill, by its name and id, and how many of the workspace's
  agents hold it (``skill_uninstall_key_writes``, PRD-299 wave 4);
- ``platform_run_agent_heartbeat``: beside the agent the card already names, how often its heartbeat runs and
  whether it acts on what it finds (``heartbeat_key_writes``, PRD-299 wave 4).

Each is read the way its key rule reads it (``catalogue_key_lookups``, ``skill_key_writes``), so a card
names only what the rule passed; one the call does not name is refused, and nobody is asked. A lookup that
fails refuses too: no card asks about what it cannot name. Any other turn and action keeps its card as it
was.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from modules.tools.discovery import catalogue_key_lookups as lookups
from modules.tools.discovery import mission_key_deletes, scheduled_task_status_key_writes

logger = logging.getLogger(__name__)

Targets = Tuple[List[Any], List[Any]]

INSTALL_PLUGIN = "platform_install_plugin"
INSTALL_AGENT = "platform_install_marketplace_agent"
INSTALL_SKILL = "platform_install_skill"
ASSIGN_PLUGIN = "platform_assign_plugin_to_agent"
DELETE_SKILL = "platform_delete_workspace_skill"
RUN_SCRIPT = "platform_run_skill_script"
UNINSTALL_SKILL = "platform_uninstall_skill"
RUN_HEARTBEAT = "platform_run_agent_heartbeat"
AGENT_ID, SKILL_ID = "agent_id", "skill_id"
PLUGIN, LISTING, SKILL, CATALOGUE_SKILL = "plugin", "Marketplace listing", "skill", "Marketplace skill"
HOLDERS = "holders"
NO_HOLDER = "no agent holds it"
ONE_HOLDER = "1 agent holds it and loses it"
HOLDERS_LOSE_IT = "{count} agents hold it and lose it"
COULD_NOT_NAME = "What this call acts on could not be read, so nothing was asked or done. Try again."
SHOWN = 80  # characters of a name, a script or its arguments on the card (subject_targets.NAME_CHARS)


def _target(param: str, ident: Any, noun: str, name: Optional[str] = None, label: Optional[str] = None,
            why: Optional[str] = None) -> Any:
    from modules.tools.execution.subject_targets import Target

    return Target(param, ident, noun, str(name)[:SHOWN] if name is not None else None, label, why)


def _plugin(db: Any, params: Mapping[str, Any], found: List[Any], missing: List[Any], why: str) -> Targets:
    plugin = lookups.plugin_named(db, params)
    if plugin is None:
        return found, [*missing, _target(PLUGIN, None, PLUGIN, why=why)]
    called = f"Marketplace plugin {str(plugin.slug)[:SHOWN]}"
    return [*found, _target(PLUGIN, plugin.slug, PLUGIN, plugin.name, called)], missing


def _install_plugin(db: Any, ws: Any, params: Mapping[str, Any], found: List[Any], missing: List[Any]) -> Targets:
    from modules.tools.discovery.marketplace_key_writes import PLUGIN_NOT_FOUND

    return _plugin(db, params, found, missing, PLUGIN_NOT_FOUND)


def _assign_plugin(db: Any, ws: Any, params: Mapping[str, Any], found: List[Any], missing: List[Any]) -> Targets:
    from modules.tools.discovery.agent_key_writes import PLUGIN_NOT_ON

    if lookups.plugin_switched_on(db, ws, params) is None:
        return found, [*missing, _target(PLUGIN, None, PLUGIN, why=PLUGIN_NOT_ON)]
    return _plugin(db, params, found, missing, PLUGIN_NOT_ON)


def _install_agent(db: Any, ws: Any, params: Mapping[str, Any], found: List[Any], missing: List[Any]) -> Targets:
    """The listing in place of the workspace agent its ``agent_id`` would otherwise be looked up as."""
    from modules.tools.discovery.marketplace_key_writes import LISTING_NOT_FOUND

    found = [target for target in found if target.param != AGENT_ID]
    missing = [target for target in missing if target.param != AGENT_ID]
    listing = lookups.listing_named(db, params.get(AGENT_ID))
    if listing is None:
        return found, [*missing, _target(AGENT_ID, params.get(AGENT_ID), LISTING, why=LISTING_NOT_FOUND)]
    return [*found, _target(AGENT_ID, listing.id, LISTING, listing.name)], missing


def _install_skill(db: Any, ws: Any, params: Mapping[str, Any], found: List[Any], missing: List[Any]) -> Targets:
    """The Marketplace skill by its stored name, never the call's words for it."""
    from modules.tools.discovery.marketplace_key_writes import SKILL_NOT_FOUND

    said = params.get(SKILL_ID)
    skill = lookups.catalogue_skill_named(db, said)
    if skill is None:
        return found, [*missing, _target(SKILL_ID, said, CATALOGUE_SKILL, why=SKILL_NOT_FOUND)]
    return [*found, _target(SKILL_ID, skill.id, CATALOGUE_SKILL, skill.name)], missing


def _delete_skill(db: Any, ws: Any, params: Mapping[str, Any], found: List[Any], missing: List[Any]) -> Targets:
    """The skill, and how many of the workspace's agents hold it: each loses it when it is deleted."""
    from modules.tools.discovery.skill_key_writes import NOT_FOUND

    said = params.get(SKILL_ID)
    skill = lookups.own_skill_named(db, ws, said)
    if skill is None:
        return found, [*missing, _target(SKILL_ID, said, SKILL, why=NOT_FOUND.format(skill_id=said))]
    held = holders(db, ws, skill.id)
    return [*found, _target(SKILL_ID, skill.id, SKILL, skill.name),
            _target(HOLDERS, held, "agents", label=who_loses_it(held))], missing


def holders(db: Any, ws: Any, skill_id: int) -> int:
    """How many of ``ws``'s agents hold the skill ``skill_id`` (one query)."""
    from sqlalchemy import func

    from core.models.core import Agent, agent_skills

    held = (db.query(func.count(func.distinct(agent_skills.c.agent_id)))
            .select_from(agent_skills).join(Agent, Agent.id == agent_skills.c.agent_id)
            .filter(Agent.workspace_id == ws, agent_skills.c.skill_id == skill_id)
            .scalar())
    return int(held or 0)


def who_loses_it(held: int) -> str:
    if held == 0:
        return NO_HOLDER
    return ONE_HOLDER if held == 1 else HOLDERS_LOSE_IT.format(count=held)


def _run_script(db: Any, ws: Any, params: Mapping[str, Any], found: List[Any], missing: List[Any]) -> Targets:
    """The skill, the script and its arguments, as the key's rule passed them."""
    from modules.tools.discovery.handlers_skill_runtime import NOT_AVAILABLE
    from modules.tools.discovery.skill_key_writes import ARGS, SCRIPT, SKILL_KEYS, runnable_skill

    said = str(next((params[key] for key in SKILL_KEYS if params.get(key)), "")).strip()
    skill = runnable_skill(db, ws, said) if said else None
    if skill is None:
        return found, [*missing, _target(SKILL, said, SKILL, why=NOT_AVAILABLE.format(name=said[:SHOWN]))]
    script = str(params.get(SCRIPT) or "").strip()[:SHOWN]
    named = [_target(SKILL, skill.id, SKILL, skill.name), _target(SCRIPT, script, SCRIPT, label=f"script {script}")]
    args = str(params.get(ARGS) or "").strip()[:SHOWN]
    if args:
        named.append(_target(ARGS, args, "arguments", label=f"arguments '{args}'"))
    return [*found, *named], missing


def _install_playbook(db: Any, ws: Any, params: Mapping[str, Any], found: List[Any], missing: List[Any]) -> Targets:
    from modules.tools.discovery.playbook_marketplace_key_writes import install_card

    return install_card(db, ws, params, found, missing)


def _submit_playbook(db: Any, ws: Any, params: Mapping[str, Any], found: List[Any], missing: List[Any]) -> Targets:
    from modules.tools.discovery.playbook_marketplace_key_writes import submit_card

    return submit_card(db, ws, params, found, missing)


def _uninstall_skill(db: Any, ws: Any, params: Mapping[str, Any], found: List[Any], missing: List[Any]) -> Targets:
    from modules.tools.discovery.skill_uninstall_key_writes import card_targets

    return card_targets(db, ws, params, found, missing)


def _run_heartbeat(db: Any, ws: Any, params: Mapping[str, Any], found: List[Any], missing: List[Any]) -> Targets:
    from modules.tools.discovery.heartbeat_key_writes import card_targets

    return card_targets(db, ws, params, found, missing)


NAMERS: Dict[str, Callable[..., Targets]] = {
    INSTALL_PLUGIN: _install_plugin,
    INSTALL_AGENT: _install_agent,
    INSTALL_SKILL: _install_skill,
    ASSIGN_PLUGIN: _assign_plugin,
    DELETE_SKILL: _delete_skill,
    RUN_SCRIPT: _run_script,
    # PRD-299 wave 4: a key's delete of a Mission, and its resume of a scheduled task
    mission_key_deletes.DELETE: mission_key_deletes.card_targets,
    scheduled_task_status_key_writes.STATUS_SET: scheduled_task_status_key_writes.card_targets,
    "platform_install_marketplace_playbook": _install_playbook,
    "platform_submit_marketplace_playbook": _submit_playbook,
    UNINSTALL_SKILL: _uninstall_skill,
    RUN_HEARTBEAT: _run_heartbeat,
}


def named_on_a_keys_card(db: Any, workspace_id: Any, params: Any, action: Optional[str], found: List[Any],
                         missing: List[Any]) -> Targets:
    """``(found, missing)`` for the card of ``action``'s call: on a server key's turn, for the catalogue's
    waiting actions, with what the call names given its names (module docstring); otherwise as they came."""
    from core.security.surface import server_key_turn

    namer = NAMERS.get(action or "")
    if namer is None or not server_key_turn() or not isinstance(params, Mapping):
        return found, missing
    try:
        return namer(db, workspace_id, params, list(found), list(missing))
    except Exception:  # noqa: BLE001 — logged; a card that cannot name what it asks about is not raised
        logger.exception("[catalogue-cards] could not name what a server key's %s acts on; nothing asked", action)
        return found, [*missing, _target("", None, "item", why=COULD_NOT_NAME)]


__all__ = ["COULD_NOT_NAME", "HOLDERS", "NAMERS", "SHOWN", "holders", "named_on_a_keys_card", "who_loses_it"]
