"""PRD-299 wave 4 (agents): a server key's ``platform_uninstall_skill``, under ``marketplace:write``.

Switching a Marketplace skill off takes it from every agent of the workspace that held it: a delete (W3). The
registry asks a person on every turn (``requires_confirmation``). Before anybody is asked, a key's call is put to
``key_rule`` (``modules.tools.execution.key_pre_ask``), and the handler holds the same rule again on the run
after the yes (``uninstall_refusal``):

- ``skill_id`` is a whole number naming a Marketplace skill (a global one, whatever its state, so one the
  Marketplace has since withdrawn can still be switched off);
- the key's workspace has switched it on. Another workspace's switch answers exactly as none;
- a skill the workspace owns is refused: ``platform_delete_workspace_skill`` deletes one, and its own rule
  holds a key's call.

The card names the stored skill by its name and id, and how many of the workspace's agents hold it, in the
words the catalogue's delete card uses (``card_targets``). A key reads, once a person says yes, the skill id
and how many agents lost it.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Tuple

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

UNINSTALL = "platform_uninstall_skill"
SKILL_ID = "skill_id"
NAME_THE_SKILL = ("skill_id must be a whole number: platform_list_workspace_skills gives each skill the workspace "
                  "has switched on.")
NOT_ON = ("No Marketplace skill with that skill_id is switched on for this workspace. "
          "platform_list_workspace_skills lists the ones that are.")
OWNED = ("Skill {skill_id} is one of the workspace's own skills, not a Marketplace skill: "
         "platform_delete_workspace_skill deletes it.")
COULD_NOT_CHECK = "This call could not be checked, so nothing was asked or switched off. Try again."
CATALOGUE_SKILL = "Marketplace skill"


def switched_on_skill(db: Any, workspace_id: Any, said: Any) -> Tuple[Any, Optional[str]]:
    """(the Marketplace skill ``said`` names that ``workspace_id`` has switched on, None) or (None, why not)."""
    from modules.tools.discovery import catalogue_key_lookups as lookups
    from services.workspace_skill_switch import switch_of

    wanted = lookups.whole_number(said)
    if wanted is None or isinstance(said, bool) or wanted < 1:
        return None, NAME_THE_SKILL
    if lookups.own_skill_named(db, workspace_id, wanted) is not None:
        return None, OWNED.format(skill_id=wanted)
    skill = lookups.catalogue_skill_any_state(db, wanted)
    if skill is None or switch_of(db, workspace_id, wanted) is None:
        return None, NOT_ON
    return skill, None


def uninstall_refusal(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Optional[str]:
    """Why a key's call is refused, in a sentence; None when it may be asked about (see the module)."""
    _skill, refusal = switched_on_skill(db, workspace_id, params.get(SKILL_ID))
    return refusal


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule ``key_pre_ask`` puts a key's call to before anybody is asked: None when it may be asked about,
    else the refusal that is the call's answer. Fails closed."""
    if action != UNINSTALL:
        return {"success": False, "error": COULD_NOT_CHECK}
    try:
        said = await run_in_threadpool(uninstall_refusal, db, workspace_id, dict(params or {}))
    except Exception:  # noqa: BLE001 — logged; fails closed: nobody is asked about a call not checked
        logger.exception("[skill-uninstall] a key's call could not be checked")
        return {"success": False, "error": COULD_NOT_CHECK}
    return {"success": False, "error": said} if said else None


def card_targets(db: Any, workspace_id: Any, params: Mapping[str, Any], found: List[Any],
                 missing: List[Any]) -> Tuple[List[Any], List[Any]]:
    """``(found, missing)`` for a key's card: the skill by its stored name and id, and how many agents hold it."""
    from modules.tools.discovery.catalogue_key_cards import HOLDERS, SHOWN, holders, who_loses_it
    from modules.tools.execution.subject_targets import Target

    skill, refusal = switched_on_skill(db, workspace_id, params.get(SKILL_ID))
    if skill is None:
        return found, [*missing, Target(SKILL_ID, params.get(SKILL_ID), CATALOGUE_SKILL, why=refusal)]
    held = holders(db, workspace_id, skill.id)
    return [*found, Target(SKILL_ID, skill.id, CATALOGUE_SKILL, str(skill.name)[:SHOWN]),
            Target(HOLDERS, held, "agents", label=who_loses_it(held))], missing


__all__ = ["COULD_NOT_CHECK", "NAME_THE_SKILL", "NOT_ON", "OWNED", "UNINSTALL", "card_targets", "key_rule",
           "switched_on_skill", "uninstall_refusal"]
