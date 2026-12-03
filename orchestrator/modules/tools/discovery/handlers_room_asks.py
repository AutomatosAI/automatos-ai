"""PRD-289 Wave 2 (§5.5, D7, US-202, US-203): agents ask agents, in a room.

Three platform actions, each working ONLY in a room's live turn (not a later run): the room, the calling agent
and the person the chain acts for come from the turn's mark and the server's ``_agent_id``, never from a model
parameter. Outside a room each answers one clear refusal (D7) and nothing runs. Their parts (where a call is
made from, its checks, its words) are in ``room_ask_parts``.

* ``platform_find_agent(query)``: the agents the caller may ask: the active agent members of THIS room that can
  answer, the caller left out, each with its name, job title, description and skills (bounded), ranked against
  ``query`` the way ``platform_recommend_agent`` ranks, restricted to the room's roster. Nothing about any agent
  outside the room.
* ``platform_ask_agent(to, body, wait_seconds?)``: an ask of an agent of the room, named by id or exact name and
  resolved against the room's roster only (``services.rooms.ask_store.record_ask``). Refused with a sentence and
  nothing saved: an empty or over-long body, a name the room does not hold, the caller itself. Refused OUT LOUD
  (a line in the room, a refused row, the asker told why): an agent that is no member or cannot answer, the
  person gone, the hop limit, the chain limit; once the chain holds ``AGENT_ASK_MAX_TURNS`` refused asks, a further
  refusal is told to the asker and written nowhere. With ``wait_seconds`` the call waits for the reply inside the
  caller's turn (``services.rooms.ask_wait``); without it, the reply arrives later as a new turn.
* ``platform_reply_to_ask(ask_id, body)``: answers an ask addressed to the caller in this room, from a turn other
  than the ask's own (``services.rooms.ask_replies``).
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from core.models.agent_asks import ASK_ANSWERED, ASK_REFUSED, ASK_TIMED_OUT, ASK_WAITING, AgentAsk
from modules.tools.discovery import room_ask_parts as parts
from modules.tools.execution.owner_reasons import SENT_WRONG, refused

logger = logging.getLogger(__name__)

QUERY_MAX_CHARS = 500
AGENTS_SHOWN = 10
NOBODY_TO_ASK = "No other agent of this room can answer now."
LATE_REPLY_LINE = " If it answers later, its reply shows in the room under the ask."


def _ask_fields(ask_id: Any, state: Any, reason: Any) -> Dict[str, Any]:
    return {"ask_id": str(ask_id) if ask_id is not None else None, "state": state, "reason": reason}


def _refused_ask(ask_id: Any, state: str, reason: str, agent: str) -> Dict[str, Any]:
    """The asker told why its ask was refused (or timed out), with the ask's id, state and reason. An ask refused
    and written nowhere (``ask_id`` None) is told so."""
    why = parts.REFUSED_WHY.get(reason, "")
    if state == ASK_TIMED_OUT:
        said = parts.TIMED_OUT.format(agent=agent) + LATE_REPLY_LINE
    else:
        said = (parts.REFUSED if ask_id is not None else parts.REFUSED_UNSHOWN).format(agent=agent, why=why)
    return {**refused(said, parts.REFUSED_REASON.format(why=why.rstrip("."))), **_ask_fields(ask_id, state, reason)}


async def find_agent(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The agents of this room the caller may ask, ranked against ``query`` (see the module docstring)."""
    spot = parts.here(db, workspace_id, params)
    if spot is None:
        return parts.not_in_a_room()
    query = str(params.get("query") or "").strip()[:QUERY_MAX_CHARS]
    agents = parts.askable(db, spot)
    fit = await parts.scores(db, spot.room.workspace_id, query, agents)
    cards = sorted((parts.card(db, agent, fit.get(agent.id)) for agent in agents),
                   key=lambda one: (-(one["score"] or 0.0), one["agent_id"]))[:AGENTS_SHOWN]
    found = {"success": True, "agents": cards, "count": len(cards)}
    return {**found, "message": NOBODY_TO_ASK} if not cards else found


def _recorded(db: Any, spot: parts.Here, entry: Any, body: str, waits: bool) -> Any:
    """The ask saved (accepted or refused out loud), or the refusal that left nothing behind."""
    from services.rooms.ask_store import AskNotMade, AskRefusedUnwritten, record_ask
    from services.rooms.audit import RoomNotSaved

    try:
        return record_ask(db, spot.room, spot.mark, to_agent_id=int(entry.id), body=body, waits=waits)
    except AskRefusedUnwritten as spent:
        return _refused_ask(None, ASK_REFUSED, spent.reason, entry.name)
    except AskNotMade as said:
        return refused(str(said), parts.NOT_SAVED_REASON)
    except RoomNotSaved:
        logger.exception("[rooms] an ask in room %s could not be saved", spot.room.id)
        return refused(parts.NOT_SAVED, parts.NOT_SAVED_REASON)


async def _waited(ask: AgentAsk, seconds: float, params: Dict[str, Any], agent: str) -> Dict[str, Any]:
    """The asker's wait for the reply, inside its turn, and what it is told."""
    from services.rooms.ask_wait import wait_for_reply

    outcome = await wait_for_reply(str(ask.id), seconds, turn_id=params.get("_turn_id"), agent_name=agent)
    if outcome.state != ASK_ANSWERED:
        return _refused_ask(ask.id, outcome.state or ASK_TIMED_OUT, outcome.reason or "", agent)
    return {"success": True, "message": parts.ANSWERED.format(agent=outcome.replied_by or agent),
            "reply": outcome.reply_text, "replied_by": outcome.replied_by,
            **_ask_fields(ask.id, outcome.state, outcome.reason)}


async def ask_agent(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """An ask of an agent of this room, waited for or not (see the module docstring)."""
    from services.rooms.ask_wait import wait_limit

    spot = parts.here(db, workspace_id, params)
    if spot is None:
        return parts.not_in_a_room()
    body = parts.checked_body(params)
    entry = parts.resolved(spot.roster.agents, params.get("to")) if isinstance(body, str) else body
    if isinstance(entry, dict):
        return entry
    if int(entry.id) == int(spot.mark.agent_id):
        return refused(parts.NOT_YOURSELF, SENT_WRONG)
    seconds = wait_limit(params.get("wait_seconds"))
    ask = _recorded(db, spot, entry, body, seconds > 0)
    if isinstance(ask, dict):
        return ask
    if ask.state == ASK_REFUSED:
        return _refused_ask(ask.id, ask.state, ask.reason, entry.name)
    if seconds <= 0:
        return {"success": True, "message": parts.SENT_LATER.format(agent=entry.name),
                **_ask_fields(ask.id, ASK_WAITING, None)}
    return await _waited(ask, seconds, params, entry.name)


async def reply_to_ask(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The caller's answer to an ask addressed to it in this room (see the module docstring)."""
    from services.rooms.ask_replies import answer_ask
    from services.rooms.ask_store import AskNotMade
    from services.rooms.audit import RoomNotSaved

    spot = parts.here(db, workspace_id, params)
    if spot is None:
        return parts.not_in_a_room()
    body = parts.checked_body(params)
    if not isinstance(body, str):
        return body
    try:
        reply = answer_ask(db, spot.room, spot.mark, params.get("ask_id"), body)
    except AskNotMade as said:
        return refused(str(said), SENT_WRONG)
    except RoomNotSaved:
        logger.exception("[rooms] an answer in room %s could not be saved", spot.room.id)
        return refused(parts.NOT_SAVED, parts.NOT_SAVED_REASON)
    return {"success": True, "message": parts.REPLIED, "ask_id": str(params.get("ask_id")),
            "message_id": str(reply.id), "state": ASK_ANSWERED}


__all__ = ["AGENTS_SHOWN", "ask_agent", "find_agent", "reply_to_ask"]
