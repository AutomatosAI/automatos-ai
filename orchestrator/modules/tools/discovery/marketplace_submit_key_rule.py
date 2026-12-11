"""PRD-299 wave 4 (marketplace): the rule ``platform_submit_marketplace_agent``'s calls meet, and a server key's.

The action sends a copy of one of the workspace's agents (its persona, configuration, model settings, skills and
app assignments) out of the workspace, into the install's shared Marketplace (``services.marketplace_submit``). The
registry asks a person to confirm every call, so a key's call raises its approval and runs only after a person's
yes. Before anybody is asked (``modules.tools.execution.key_pre_ask``, through ``key_rule``), and again on the run
after the yes (the handler puts every call to ``rule``), a key's call is refused when:

- ``agent_id`` is not a whole number of at least 1, or is above ``MAX_ROW_ID`` (no agent has that id);
- ``category`` is not text of at most ``MAX_CATEGORY`` characters, or ``icon`` of at most ``MAX_ICON``;
- the agent is not one of the key's workspace's own (another workspace's, the Marketplace's, a module's row), or is
  a protected one (Auto and the platform's own agents, ``core.security.server_key_agents``): each answers as an
  agent that is not there;
- the agent is a session agent (a CLI runtime): its configuration names a folder on a person's computer;
- the workspace already has ``MOST_WAITING`` listings waiting for review that were submitted for no person.

On every other turn the same rule holds, less the protected agents and the waiting count: a call made for a
person submits what REST lets that person submit, and a session agent is refused on every turn.

A key's submission is made for no person, so it is never trusted: it always waits for a platform admin's review,
and the listing names no creator (no person's id, and not the key's: every workspace would read it).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional

from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.catalogue_key_lookups import whole_number
from modules.tools.discovery.read_bounds import MAX_ROW_ID

logger = logging.getLogger(__name__)

SUBMIT = "platform_submit_marketplace_agent"
AGENT_ID, CATEGORY, ICON = "agent_id", "category", "icon"
MAX_CATEGORY, MAX_ICON = 100, 16
MOST_WAITING = 5  # listings submitted for no person that may wait for review at once, per workspace

NAME_THE_AGENT = ("A submission names the agent by agent_id, a whole number: platform_list_agents gives each "
                  "agent's id. Nothing was submitted.")
TOO_LONG = "{field} is text of at most {most} characters. Nothing was submitted."
AGENT_NOT_FOUND = "No agent with that id in this workspace. Nothing was submitted."
SESSION_AGENT = ("A session agent runs on a person's own computer and its set-up names a folder there, so it is "
                 "not sent to the Marketplace. Nothing was submitted.")
TOO_MANY_WAITING = ("This workspace already has {count} agents waiting for the Marketplace's review that no person "
                    "submitted, and at most {most} may wait at once. Nothing was submitted.")
COULD_NOT_CHECK = "This submission could not be checked, so nothing was asked or submitted. Try again."


def as_sent(params: Mapping[str, Any]) -> Dict[str, Any]:
    """The call as its rule judges it: a copy without any field sent as null."""
    return {field: value for field, value in params.items() if value is not None}


def _field_refusal(params: Mapping[str, Any]) -> Optional[str]:
    for field, most in ((CATEGORY, MAX_CATEGORY), (ICON, MAX_ICON)):
        value = params.get(field)
        if value is not None and (not isinstance(value, str) or len(value) > most):
            return TOO_LONG.format(field=field, most=most)
    return None


def waiting_without_a_person(db: Any, workspace_id: Any) -> int:
    """How many Marketplace listings copied from ``workspace_id``'s agents wait for review with no person as
    their creator."""
    from sqlalchemy import func
    from sqlalchemy.orm import aliased

    from core.models.core import Agent

    source = aliased(Agent)
    waiting = (db.query(func.count(Agent.id))
               .join(source, source.id == Agent.cloned_from_id)
               .filter(Agent.owner_type == "marketplace", Agent.is_approved.isnot(True),
                       Agent.original_creator_id.is_(None), source.workspace_id == workspace_id)
               .scalar())
    return int(waiting or 0)


def _agent_refusal(db: Any, workspace_id: Any, agent_id: int, a_keys: bool) -> Optional[str]:
    from core.cli_runtime import is_cli_agent
    from core.security.server_key_agents import is_protected_agent
    from services.marketplace_submit import workspace_agent

    agent = workspace_agent(db, workspace_id, agent_id)
    if agent is None or (a_keys and is_protected_agent(agent)):
        return AGENT_NOT_FOUND
    if is_cli_agent(agent.configuration):
        return SESSION_AGENT
    return None


def rule(db: Any, workspace_id: Any, params: Mapping[str, Any], *, a_keys: bool) -> Optional[str]:
    """Why the call may not submit (module docstring); None when it may. ``a_keys``: the call is a server key's."""
    agent_id = whole_number(params.get(AGENT_ID))
    if agent_id is None or agent_id < 1:
        return NAME_THE_AGENT
    if agent_id > MAX_ROW_ID:
        return AGENT_NOT_FOUND
    refusal = _field_refusal(params) or _agent_refusal(db, workspace_id, agent_id, a_keys)
    if refusal is not None or not a_keys:
        return refusal
    waiting = waiting_without_a_person(db, workspace_id)
    return TOO_MANY_WAITING.format(count=waiting, most=MOST_WAITING) if waiting >= MOST_WAITING else None


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule a key's call meets before anybody is asked: None when it may go on to be asked about, the refusal
    otherwise. Fails closed: an error is logged and refuses."""
    if action != SUBMIT:
        return {"success": False, "error": COULD_NOT_CHECK}
    try:
        said = await run_in_threadpool(lambda: rule(db, workspace_id, as_sent(params), a_keys=True))
    except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
        logger.exception("[marketplace-submit] could not check a server key's submission; refused")
        said = COULD_NOT_CHECK
    return None if said is None else {"success": False, "error": said}


__all__ = ["AGENT_NOT_FOUND", "COULD_NOT_CHECK", "MAX_CATEGORY", "MAX_ICON", "MOST_WAITING", "NAME_THE_AGENT",
           "SESSION_AGENT", "SUBMIT", "TOO_LONG", "TOO_MANY_WAITING", "as_sent", "key_rule", "rule",
           "waiting_without_a_person"]
