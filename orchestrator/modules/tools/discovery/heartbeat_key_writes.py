"""PRD-299 wave 4 (agents): a server key's ``platform_run_agent_heartbeat``, under ``agents:write``.

A heartbeat run now spends the workspace's model tokens with nobody asking for that run, outside the heartbeat's
active hours, and a heartbeat that acts on what it finds acts as the workspace's own. So on a key's turn the call
waits for a person (``WAITS_FOR_A_PERSON``). Before anybody is asked it is put to ``key_rule``
(``modules.tools.execution.key_pre_ask``), and the handler holds the same rule again on the run after the yes
(``run_refusal``), since the world may have changed:

- ``agent_id`` is a whole number naming an agent of the key's workspace that is not protected (Auto and the
  platform's own agents: ``core.security.server_key_agents``). Another workspace's agent answers exactly as one
  that does not exist;
- the agent has a heartbeat configured. The key runs what the owner set: it sends no setting (the action takes
  none).

The card names the agent (by its stored name, as every card naming an ``agent_id`` does) and says how often its
heartbeat runs and whether it acts on what it finds (``card_targets``). The Run now allowance is counted on the
run, not on the ask: an ask that is never granted spends none of it.

Once a person says yes the run is the workspace's own (``as_the_workspaces_own``, in the handler), and its
answer is read as a key reads a heartbeat run (``heartbeat_key_view``).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Tuple

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

RUN = "platform_run_agent_heartbeat"
NO_HEARTBEAT = ("Agent {id} has no heartbeat configured, so nothing was run. "
                "platform_configure_agent_heartbeat sets one.")
COULD_NOT_CHECK = "This run could not be checked, so nothing was asked or run. Try again."
HEARTBEAT = "heartbeat"
EVERY = "its heartbeat runs every {minutes} minutes and {acts}"
ACTS = "acts on what it finds"
REPORTS = "reports what it finds without acting on it"
DEFAULT_INTERVAL = 60


def heartbeat_of(agent: Any) -> Dict[str, Any]:
    """The agent's heartbeat as configured (``configuration['heartbeat']``); empty when it has none."""
    configuration = getattr(agent, "configuration", None)
    block = configuration.get(HEARTBEAT) if isinstance(configuration, Mapping) else None
    return dict(block) if isinstance(block, Mapping) else {}


def run_refusal(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Optional[str]:
    """Why a key's run is refused, in a sentence; None when it may be asked about (see the module)."""
    from core.security.server_key_agents import key_agent_refusal
    from modules.tools.discovery.agent_read_args import AGENT_ID, agent_number, agent_of

    agent_id, refusal = agent_number(params.get(AGENT_ID))
    if refusal:
        return refusal
    refused = key_agent_refusal(db, workspace_id, agent_id)
    if refused is not None:
        return refused[1]
    agent = agent_of(db, workspace_id, agent_id)
    return NO_HEARTBEAT.format(id=agent_id) if agent is None or not heartbeat_of(agent) else None


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule ``key_pre_ask`` puts a key's run to before anybody is asked: None when it may be asked about,
    else the refusal that is the call's answer. Fails closed."""
    if action != RUN:
        return {"success": False, "error": COULD_NOT_CHECK}
    try:
        said = await run_in_threadpool(run_refusal, db, workspace_id, dict(params or {}))
    except Exception:  # noqa: BLE001 — logged; fails closed: nobody is asked about a run not checked
        logger.exception("[heartbeat] a key's run could not be checked")
        return {"success": False, "error": COULD_NOT_CHECK}
    return {"success": False, "error": said} if said else None


def card_line(heartbeat: Mapping[str, Any]) -> str:
    """What the card says of the heartbeat: how often it runs and whether it acts on what it finds."""
    minutes = heartbeat.get("interval_minutes") or DEFAULT_INTERVAL
    return EVERY.format(minutes=minutes, acts=ACTS if heartbeat.get("auto_act") else REPORTS)


def card_targets(db: Any, workspace_id: Any, params: Mapping[str, Any], found: List[Any],
                 missing: List[Any]) -> Tuple[List[Any], List[Any]]:
    """``(found, missing)`` for a key's run card: the agent the card already names, and a line saying how often
    its heartbeat runs and whether it acts. A call the rule refuses is refused before any card is made."""
    from modules.tools.discovery.agent_read_args import AGENT_ID, agent_number, agent_of
    from modules.tools.execution.subject_targets import Target

    agent_id, _refusal = agent_number(params.get(AGENT_ID))
    agent = agent_of(db, workspace_id, agent_id) if agent_id is not None else None
    heartbeat = heartbeat_of(agent) if agent is not None else {}
    if not heartbeat:
        return found, [*missing, Target(AGENT_ID, params.get(AGENT_ID), "agent", why=NO_HEARTBEAT.format(
            id=params.get(AGENT_ID)))]
    return [*found, Target(HEARTBEAT, agent.id, HEARTBEAT, label=card_line(heartbeat))], missing


__all__ = ["COULD_NOT_CHECK", "NO_HEARTBEAT", "RUN", "card_line", "card_targets", "heartbeat_of", "key_rule",
           "run_refusal"]
