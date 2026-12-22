"""PRD-299 Wave 3 (marketplace): what a server key holding ``marketplace:write`` installs, and how.

- ``platform_install_skill`` waits for a person, as every Marketplace install does: the skill becomes
  instructions every agent of the workspace may be given. Its rule for a key (``key_rule``): the call names
  one Marketplace skill by its integer ``skill_id``, global, active and approved
  (``catalogue_key_lookups.catalogue_skill_named``); one the workspace has already switched on is answered
  so, and nobody is asked. ``skill_name`` is refused by name: the handler reads a name as the skill of that
  exact name, else the first (by name, then id) whose name contains it. The card names the stored skill
  (``catalogue_key_cards``).
- ``platform_install_plugin`` waits for a person (a key cannot switch a plugin off again). Its rule for a key
  (``key_rule``, asked before anybody is: ``modules.tools.execution.key_pre_ask``): the call names the plugin
  by ``plugin_slug`` or a well-formed ``plugin_id``, and it is approved and active; one the workspace has
  already switched on is answered so, and nobody is asked.
- ``platform_install_marketplace_agent`` waits for a person too: it makes an agent with the listing's model,
  skills, plugins and apps. The listing is named by its integer ``agent_id`` (``agent_name`` is refused by
  name), and it is a Marketplace row that is approved and active. On the granted run the agent it makes is
  recorded as the key's (``created_by`` = ``sdk:<key id>``), as ``platform_create_agent`` records one.

An Automatos Cloud item is refused to a key before anything is asked, with a sentence saying a person
installs it from the Marketplace in Studio: that install shows a disclosure card of its own
(``cloud_install_asks``), which a key's card does not show. The rule runs again before the granted run
(``key_pre_ask`` asks it on every call of a key's, a resumed one too) and the handler's wrapper asks it once
more, so a key's call never runs a Cloud item's install.

Each handler, on a server key's turn, keeps its rule for the run after the yes (the catalogue may have
changed). An install that runs inside another (the skills and plugins an agent's install brings with it) is
part of the install a person approved, and runs as it would for anyone. Switching a plugin or a skill on has
no column for who did it other than a person's id: the tool log names the key. Every other turn runs each
handler as before.
"""
from __future__ import annotations

import functools
import logging
from contextvars import ContextVar
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional

from starlette.concurrency import run_in_threadpool

from modules.tools.discovery import catalogue_key_lookups as lookups

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

INSTALL_PLUGIN = "platform_install_plugin"
INSTALL_AGENT = "platform_install_marketplace_agent"
INSTALL_SKILL = "platform_install_skill"
AGENT_ID, SKILL_ID = "agent_id", "skill_id"

NAME_THE_LISTING = ("A key names the Marketplace listing it installs by agent_id: "
                    "platform_browse_marketplace_agents gives each listing's id.")
NAME_THE_SKILL = ("A key names the Marketplace skill it switches on by skill_id, a whole number: "
                  "platform_browse_marketplace_skills gives each skill's id.")
REFUSED_FIELDS: Mapping[str, Mapping[str, str]] = {
    INSTALL_AGENT: {"agent_name": NAME_THE_LISTING},
    INSTALL_SKILL: {"skill_name": NAME_THE_SKILL},
}
PLUGIN_NOT_FOUND = ("No approved Marketplace plugin has that plugin_id or plugin_slug. "
                    "platform_browse_marketplace_plugins lists the plugins a key may install.")
LISTING_NOT_FOUND = ("No approved Marketplace listing has that agent_id. "
                     "platform_browse_marketplace_agents lists the listings a key may install.")
SKILL_NOT_FOUND = ("No approved Marketplace skill has that skill_id. "
                   "platform_browse_marketplace_skills lists the skills a key may switch on.")
FROM_THE_CLOUD = ("This item comes from Automatos Cloud: a person installs it from the Marketplace in Studio, "
                  "where its card shows what it will use. A key does not install it.")
COULD_NOT_CHECK = "This install could not be checked, so nothing was asked or installed. Try again."
ALREADY_ON = "Plugin '{name}' is already enabled for this workspace."
SKILL_ALREADY_ON = "Skill '{name}' is already enabled for this workspace."  # install_skill's own words
CLONED = "cloned"

# Set while a key's install runs, so an install inside it (an agent's skills and plugins) runs as it would
# for anyone: it is part of the install a person approved.
_INSIDE_AN_INSTALL: ContextVar[bool] = ContextVar("prd299_inside_a_keys_install", default=False)


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule a key's call of a waiting install meets before anybody is asked: None when it may go on to be
    asked about; the refusal (or, for a plugin already switched on, the answer that says so) otherwise. Fails
    closed: an error is logged and refuses."""
    try:
        return await run_in_threadpool(_before_the_ask, db, workspace_id, action, params)
    except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
        logger.exception("[marketplace] could not check a server key's %s; refused", action)
        return _refused(COULD_NOT_CHECK)


def _before_the_ask(db: Any, workspace_id: Any, action: str, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """``rule`` for a call about to be asked about, and a plugin or a skill already switched on answered so."""
    refusal = rule(db, action, params)
    if refusal is not None:
        return refusal
    if action == INSTALL_PLUGIN:
        return _plugin_already_on(db, workspace_id, as_sent(params))
    if action == INSTALL_SKILL:
        return _skill_already_on(db, workspace_id, as_sent(params))
    return None


def _plugin_already_on(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    plugin = lookups.plugin_named(db, params)
    if plugin is not None and lookups.is_switched_on(db, workspace_id, plugin):
        return {"success": True, "already_enabled": True,
                "plugin": {"id": str(plugin.id), "slug": plugin.slug, "name": plugin.name},
                "message": ALREADY_ON.format(name=plugin.name)}
    return None


def _skill_already_on(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The handler's own answer for a Marketplace skill the workspace has already switched on; None otherwise."""
    from core.models.marketplace_plugins import WorkspaceEnabledSkill

    skill = lookups.catalogue_skill_named(db, params.get(SKILL_ID))
    if skill is None:
        return None
    on = (db.query(WorkspaceEnabledSkill.skill_id)
          .filter(WorkspaceEnabledSkill.workspace_id == workspace_id, WorkspaceEnabledSkill.skill_id == skill.id)
          .first())
    if on is None:
        return None
    return {"success": True, "already_enabled": True, "skill": {"id": skill.id, "name": skill.name},
            "message": SKILL_ALREADY_ON.format(name=skill.name)}


def rule(db: Any, action: str, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Why a key's call of an install does not run (a field no key sends, a row a key may not name, an
    Automatos Cloud item); None when it may. Any other action is refused: this rule judges only these."""
    sent = as_sent(params)
    for field, sentence in REFUSED_FIELDS.get(action, {}).items():
        if field in sent:
            return {**_refused(sentence), "refused_field": field}
    if action == INSTALL_SKILL:
        return None if lookups.catalogue_skill_named(db, sent.get(SKILL_ID)) is not None else _refused(SKILL_NOT_FOUND)
    if action == INSTALL_PLUGIN:
        found = lookups.plugin_named(db, sent) is not None
        return _cloud_refusal(db, action, sent) if found else _refused(PLUGIN_NOT_FOUND)
    if action == INSTALL_AGENT:
        found = lookups.listing_named(db, sent.get(AGENT_ID)) is not None
        return _cloud_refusal(db, action, sent) if found else _refused(LISTING_NOT_FOUND)
    return _refused(COULD_NOT_CHECK)


def _cloud_refusal(db: Any, action: str, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    return _refused(FROM_THE_CLOUD) if lookups.from_the_cloud(db, action, params) else None


def a_keys_install(action: str) -> Callable[[Handler], Handler]:
    """Wrap the install handler of ``action``: on a server key's turn it runs by the key's rule (module
    docstring), and an agent it makes is recorded as the key's; on any other turn, and for an install
    inside a key's install, as before."""
    def wrap(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            from core.security.surface import server_key_turn

            if not server_key_turn() or _INSIDE_AN_INSTALL.get():
                return await handler(db, workspace_id, params)
            return await _as_a_key(action, handler, db, workspace_id, params)
        return wrapped
    return wrap


async def _as_a_key(action: str, handler: Handler, db: Any, workspace_id: Any,
                    params: Dict[str, Any]) -> Dict[str, Any]:
    """The key's install: refused by ``rule``, else run (an install inside it as anyone's), and an agent it
    made recorded as the key's."""
    sent = as_sent(params)
    try:
        refusal = await run_in_threadpool(rule, db, action, sent)
    except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
        logger.exception("[marketplace] could not check a server key's %s; refused", action)
        refusal = _refused(COULD_NOT_CHECK)
    if refusal is not None:
        logger.info("[marketplace] a server key's %s refused: %s", action, refusal["error"])
        return refusal
    token = _INSIDE_AN_INSTALL.set(True)
    try:
        result = await handler(db, workspace_id, sent)
    finally:
        _INSIDE_AN_INSTALL.reset(token)
    if action == INSTALL_AGENT and isinstance(result, dict) and result.get("success"):
        from core.security.surface import server_key_principal

        await run_in_threadpool(_made_by_the_key, db, workspace_id, result, server_key_principal())
    return result


def _made_by_the_key(db: Any, workspace_id: Any, result: Mapping[str, Any], principal: Optional[str]) -> None:
    """The agent the install made (not one it reused) recorded as the key's: ``created_by`` is ``principal``.
    Committed, as the install's own rows are."""
    from core.models import Agent

    made = [entry.get("ref") for entry in result.get("registrations") or []
            if entry.get("type") == "agent" and entry.get("status") == CLONED]
    ids = [agent_id for agent_id in (_as_int(ref) for ref in made) if agent_id is not None]
    if not ids or not principal:
        return
    (db.query(Agent).filter(Agent.workspace_id == workspace_id, Agent.id.in_(ids))
     .update({Agent.created_by: principal}, synchronize_session=False))
    db.commit()


def _as_int(value: Any) -> Optional[int]:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def as_sent(params: Mapping[str, Any]) -> Dict[str, Any]:
    """The call as its rule judges it and its handler is given it: a copy without any field sent as null."""
    return {field: value for field, value in params.items() if value is not None}


def _refused(sentence: str) -> Dict[str, Any]:
    return {"success": False, "error": sentence}


__all__ = ["ALREADY_ON", "COULD_NOT_CHECK", "FROM_THE_CLOUD", "INSTALL_AGENT", "INSTALL_PLUGIN", "INSTALL_SKILL",
           "LISTING_NOT_FOUND", "NAME_THE_LISTING", "NAME_THE_SKILL", "PLUGIN_NOT_FOUND", "REFUSED_FIELDS",
           "SKILL_ALREADY_ON", "SKILL_NOT_FOUND", "a_keys_install", "as_sent", "key_rule", "rule"]
