"""PRD-299 Wave 3 (skills): what a server key holding ``skills:write`` does to its workspace's skills.

A skill a key writes is instructions alone: its text, description, category and tags. Nothing a key writes
brings tools or scripts.

- ``platform_create_workspace_skill`` and ``platform_update_skill`` run on the key's call. The content scan
  runs as it does for anyone (critical findings block, high ones are reported), and a scan that cannot run
  refuses a key's write. ``acknowledge_warnings`` is refused by name: saving over the scan's warnings is a
  person's call. A skill a key makes is recorded as the key's (``created_by`` = ``sdk:<key id>``), and its
  name is none an active skill the workspace can use already has (its own, the Marketplace's or the
  platform's), compared without case. A skill whose text a key writes records the key in its metadata
  (``CHANGED_BY_KEY``); one it changes keeps its ``created_by``, and the answer says a server key changed it.
  A person's later edit keeps that record. A key changes only an active skill the workspace owns, and not
  one that brings tools or scripts of its own (``agent_key_writes.brings_more_than_instructions``). A
  Marketplace skill is refused: changing one makes the workspace a copy and moves every agent holding it to
  that copy, and a key forks nothing and moves no agent.
- ``platform_delete_workspace_skill`` waits for a person. Its rule for a key (``key_rule``, asked before
  anybody is: ``modules.tools.execution.key_pre_ask``): ``skill_id`` names a skill the workspace owns, else
  it is not found and nobody is asked.
- ``platform_run_skill_script`` waits for a person. Its rule: the skill is the workspace's own or switched on
  for it, named by its whole name, and the owner has switched script running on for it (else the handler's
  own sentence, and nobody is asked). ``interpreter`` is refused by name, and the script and each of its
  arguments must be a plain word: letters, digits and ``. _ - / = :`` only (``PLAIN``), separated by single
  spaces. The script and its arguments are each at most as long as the card shows in full
  (``catalogue_key_cards.SHOWN``), so the person asked sees what would run.

Another workspace's skill answers exactly as one that is not there. Each handler keeps its rule for the run
after a person's yes. Every other turn runs each handler as before.
"""
from __future__ import annotations

import functools
import logging
import re
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional

from starlette.concurrency import run_in_threadpool

from modules.tools.discovery import catalogue_key_lookups as lookups
from modules.tools.discovery.catalogue_key_cards import SHOWN

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

CREATE = "platform_create_workspace_skill"
UPDATE = "platform_update_skill"
DELETE = "platform_delete_workspace_skill"
RUN = "platform_run_skill_script"
SKILL_ID, CONTENT, NAME, SCRIPT, ARGS = "skill_id", "content", "name", "script", "args"
SKILL_KEYS = ("skill", "skill_name", "name")  # how run_skill_script reads the skill it runs, first given wins

ACKNOWLEDGE = ("A key does not save a skill over the scan's warnings: a person reviews them and saves it in "
               "Studio.")
INTERPRETER = ("A key does not choose the interpreter a skill's script runs with: the script's own file type "
               "decides it.")
REFUSED_FIELDS: Mapping[str, Mapping[str, str]] = {
    CREATE: {"acknowledge_warnings": ACKNOWLEDGE},
    UPDATE: {"acknowledge_warnings": ACKNOWLEDGE},
    RUN: {"interpreter": INTERPRETER},
}
NOT_FOUND = "Skill {skill_id} not found"  # handlers_skills' own words for a skill that is not there
NO_SKILL_ID = "Missing required parameter: skill_id"
MARKETPLACE_SKILL = ("A key changes only a skill the workspace owns: '{name}' is a Marketplace skill, and "
                     "changing it would make a copy and move the workspace's agents to it. A person edits it "
                     "in Studio.")
BRINGS_MORE = ("A key changes only a skill that is instructions alone: '{name}' brings tools or scripts of its "
               "own. A person changes it in Studio.")
SCAN_DID_NOT_RUN = "The skill's content could not be checked, so nothing was saved. Try again later."
NOT_PLAIN = ("A key passes a script only plain words: letters, digits and . _ - / = : in each, separated by "
             "single spaces. Nothing was asked or run.")
TOO_LONG = (f"A key passes a script name and arguments of at most {SHOWN} characters each, so the person asked "
            "sees them in full. Nothing was asked or run.")
NAME_TAKEN = ("A key gives a new skill a name no active skill of this workspace, the Marketplace or the platform "
              "already has, in any case: choose another name.")
CHANGED_BY_KEY = "changed_by_server_key"  # in skill_metadata: the last key that wrote the skill's text
CHANGED_SAYS = "A server key changed this skill: the skill records it."
COULD_NOT_CHECK = "This call could not be checked, so nothing was asked or done. Try again."
PLAIN = re.compile(r"[A-Za-z0-9._\-/=:]+")
SPACE = " "
SCANNED_AS = "{name}.md"


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule a key's call of a waiting skills action meets before anybody is asked: None when it may go on
    to be asked about; the refusal otherwise. Fails closed: an error is logged and refuses."""
    try:
        return await run_in_threadpool(rule, db, workspace_id, action, params)
    except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
        logger.exception("[skills] could not check a server key's %s; refused", action)
        return _refused(COULD_NOT_CHECK)


def rule(db: Any, workspace_id: Any, action: str, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Why a key's call of a skills write does not run; None when it may (module docstring)."""
    sent = as_sent(params)
    for field, sentence in REFUSED_FIELDS.get(action, {}).items():
        if field in sent:
            return {**_refused(sentence), "refused_field": field}
    if action == CREATE:
        return _name_taken_refusal(db, workspace_id, sent.get(NAME)) or _scan_refusal(sent.get(CONTENT), sent.get(NAME))
    if action == UPDATE:
        return _update_refusal(db, workspace_id, sent)
    if action == DELETE:
        return _own_skill_refusal(db, workspace_id, sent)
    if action == RUN:
        return _run_refusal(db, workspace_id, sent)
    return _refused(COULD_NOT_CHECK)


def _own_skill_refusal(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """A delete's rule: ``skill_id`` names a skill the workspace owns."""
    said = params.get(SKILL_ID)
    if said is None or said == "":
        return _refused(NO_SKILL_ID)
    if lookups.own_skill_named(db, workspace_id, said) is None:
        return _refused(NOT_FOUND.format(skill_id=said))
    return None


def _update_refusal(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """An update's rule: an active skill the workspace owns that is instructions alone, and a scan that runs."""
    from modules.tools.discovery.agent_key_writes import brings_more_than_instructions

    said = params.get(SKILL_ID)
    if said is None or said == "":
        return _refused(NO_SKILL_ID)
    skill = lookups.own_skill_named(db, workspace_id, said, active_only=True)
    if skill is None:
        catalogue = lookups.catalogue_skill_any_state(db, said)
        if catalogue is not None and catalogue.is_active:
            return _refused(MARKETPLACE_SKILL.format(name=catalogue.name))
        return _refused(NOT_FOUND.format(skill_id=said))
    if brings_more_than_instructions(db, skill):
        return _refused(BRINGS_MORE.format(name=skill.name))
    return _scan_refusal(params.get(CONTENT), skill.name)


def _name_taken_refusal(db: Any, workspace_id: Any, name: Any) -> Optional[Dict[str, Any]]:
    """A new skill's rule: no active skill the workspace can use (its own, or one of no workspace) has its
    name, compared without case. A name that is not text, or is empty, is the handler's to refuse."""
    from sqlalchemy import func, or_

    from core.models.core import Skill

    said = name.strip() if isinstance(name, str) else ""
    if not said:
        return None
    taken = (db.query(Skill.id)
             .filter(func.lower(Skill.name) == said.lower(), Skill.is_active.is_(True),
                     or_(Skill.workspace_id.is_(None), Skill.workspace_id == workspace_id))
             .first())
    return {**_refused(NAME_TAKEN), "refused_field": NAME} if taken is not None else None


def _scan_refusal(content: Any, name: Any) -> Optional[Dict[str, Any]]:
    """None when the content scan runs on ``content``; the refusal when it cannot (a key's write is never
    saved unscanned). An empty content is the handler's to refuse. What the scan finds is the handler's."""
    if content is None or content == "":
        return None
    try:
        from core.services.plugin_security_scanner import quick_scan

        quick_scan(content, filename=SCANNED_AS.format(name=name or "skill"))
    except Exception:  # noqa: BLE001 — logged; a key's write is not saved unscanned
        logger.exception("[skills] the content scan could not run on a server key's write; refused")
        return _refused(SCAN_DID_NOT_RUN)
    return None


def _run_refusal(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """A script run's rule: plain words, a skill the workspace owns or switched on, named by its whole name,
    with script running switched on for it by the owner."""
    from modules.tools.discovery.handlers_skill_runtime import NO_SCRIPT, NO_SKILL

    said = next((params[key] for key in SKILL_KEYS if params.get(key)), "")
    script = params.get(SCRIPT)
    if not isinstance(said, str) or not said.strip():
        return _refused(NO_SKILL)
    if not isinstance(script, str) or not script.strip():
        return _refused(NO_SCRIPT)
    if not plain_words(script.strip()) or not plain_words(params.get(ARGS)):
        return _refused(NOT_PLAIN)
    if len(script.strip()) > SHOWN or len(str(params.get(ARGS) or "").strip()) > SHOWN:
        return _refused(TOO_LONG)
    return _runnable_refusal(db, workspace_id, said.strip())


def _runnable_refusal(db: Any, workspace_id: Any, said: str) -> Optional[Dict[str, Any]]:
    """The skill ``said`` names is the workspace's own or switched on for it, and may run its scripts."""
    from core.services.skill_l3_execution import is_l3_execution_enabled
    from modules.tools.discovery.handlers_skill_runtime import NOT_AVAILABLE, SCRIPTS_OFF

    skill = runnable_skill(db, workspace_id, said)
    if skill is None:
        return _refused(NOT_AVAILABLE.format(name=said))
    if not is_l3_execution_enabled(db, workspace_id, skill.id):
        return {**_refused(SCRIPTS_OFF.format(name=skill.name)), "enablement_required": True}
    return None


def runnable_skill(db: Any, workspace_id: Any, said: str) -> Any:
    """The skill a key's script run names, as the handler resolves it, when its whole name is ``said`` (any
    case) and it is the workspace's own or one the workspace switched on; None otherwise."""
    from core.models.marketplace_plugins import WorkspaceEnabledSkill
    from modules.tools.discovery.handlers_skill_runtime import _resolve_visible_skill

    skill = _resolve_visible_skill(db, workspace_id, name=said)
    if skill is None or str(skill.name).lower() != said.lower():
        return None
    if skill.workspace_id is not None:
        return skill
    on = (db.query(WorkspaceEnabledSkill.skill_id)
          .filter(WorkspaceEnabledSkill.workspace_id == workspace_id, WorkspaceEnabledSkill.skill_id == skill.id)
          .first())
    return skill if on is not None else None


def plain_words(value: Any) -> bool:
    """Whether ``value`` is nothing, or a string of plain words (``PLAIN``) separated by single spaces."""
    if value is None or value == "":
        return True
    if not isinstance(value, str):
        return False
    return all(PLAIN.fullmatch(word) for word in value.strip(SPACE).split(SPACE))


def a_keys_skill_write(action: str) -> Callable[[Handler], Handler]:
    """Wrap the skills handler of ``action``: on a server key's turn it runs by the key's rule (module
    docstring), and a skill it makes is recorded as the key's; on any other turn as before."""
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
    """The key's call: refused by ``rule``, else run; a skill it made or changed recorded as the key's."""
    sent = as_sent(params)
    refusal = await key_rule(db, workspace_id, action, sent)
    if refusal is not None:
        logger.info("[skills] a server key's %s refused: %s", action, refusal["error"])
        return refusal
    result = await handler(db, workspace_id, sent)
    if action not in (CREATE, UPDATE) or not isinstance(result, dict) or not result.get("success"):
        return result
    from core.security.surface import server_key_principal

    principal = server_key_principal()
    await run_in_threadpool(_written_by_the_key, db, workspace_id, result.get(SKILL_ID), principal, action == CREATE)
    if action == UPDATE and principal:
        return {**result, CHANGED_BY_KEY: principal, "message": f"{result.get('message', '')} {CHANGED_SAYS}".strip()}
    return result


def _written_by_the_key(db: Any, workspace_id: Any, skill_id: Any, principal: Optional[str], made: bool) -> None:
    """The skill whose text the key wrote, recorded as the key's and committed, as the handler committed the
    skill: its metadata names the key (``CHANGED_BY_KEY``, whatever the text's frontmatter said), and a skill
    the key made has ``created_by`` = ``principal`` too. A skill it changed keeps its ``created_by``."""
    from core.models.core import Skill

    wanted = lookups.whole_number(skill_id)
    if wanted is None or not principal:
        return
    skill = db.query(Skill).filter(Skill.workspace_id == workspace_id, Skill.id == wanted).first()
    if skill is None:
        return
    metadata = skill.skill_metadata if isinstance(skill.skill_metadata, dict) else {}
    skill.skill_metadata = {**metadata, CHANGED_BY_KEY: principal}
    if made:
        skill.created_by = principal
    db.commit()


def as_sent(params: Mapping[str, Any]) -> Dict[str, Any]:
    """The call as its rule judges it and its handler is given it: a copy without any field sent as null."""
    return {field: value for field, value in params.items() if value is not None}


def _refused(sentence: str) -> Dict[str, Any]:
    return {"success": False, "error": sentence}


__all__ = ["ACKNOWLEDGE", "BRINGS_MORE", "CHANGED_BY_KEY", "CHANGED_SAYS", "COULD_NOT_CHECK", "CREATE", "DELETE",
           "INTERPRETER", "MARKETPLACE_SKILL", "NAME_TAKEN", "NOT_FOUND", "NOT_PLAIN", "PLAIN", "REFUSED_FIELDS", "RUN",
           "SCAN_DID_NOT_RUN", "TOO_LONG", "UPDATE",
           "a_keys_skill_write", "as_sent", "key_rule", "plain_words", "rule", "runnable_skill"]
