"""The parts of the room's ask actions (PRD-289 Wave 2, §5.5, D7, US-202, US-203): where a call is made from,
its checks, its refusals and its words, and the cards ``platform_find_agent`` answers with. The actions
themselves are in ``handlers_room_asks``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from config import config
from core.security.room_turn import RoomTurn, current_room_turn
from modules.tools.execution.owner_reasons import SENT_WRONG, refused

logger = logging.getLogger(__name__)

NOT_IN_A_ROOM = ("Agents ask each other only in a room, from a turn answering in it. Nothing was asked. In a "
                 "personal chat, file a ticket for the other agent instead.")
NOT_IN_A_ROOM_REASON = "agents ask each other only in a room, so nothing was asked"
NO_BODY = "Say what you are asking or answering. Nothing was sent."
TOO_LONG = "An ask or an answer holds at most {cap} characters. Nothing was sent."
NO_SUCH_AGENT = ("No agent of this room is {to}. Use platform_find_agent to see who you can ask. Nothing was "
                 "asked.")
SAME_NAME = "More than one agent of this room is called {to}. Name it by its id. Nothing was asked."
NOT_YOURSELF = "You cannot ask yourself. Nothing was asked."
NOT_SAVED = "That ask could not be saved. Try again."
SENT_LATER = "Asked {agent}. Its reply will come to you in the room as a new turn."
ANSWERED = "{agent} answered."
TIMED_OUT = "{agent} did not answer in time. The ask shows in the room as timed out."
REFUSED = "The ask to {agent} was refused: {why} It shows in the room as refused."
REFUSED_UNSHOWN = ("The ask to {agent} was refused: {why} It is not shown in the room: this conversation has had "
                   "all the refused asks it may.")
REPLIED = "Your answer was sent to the room, under the ask."
REFUSED_WHY = {
    "hop_limit": "it would go deeper than this room's chain of asks may go.",
    "chain_limit": "the person's message has already caused all the agent turns it may.",
    "not_in_room": "that agent, or you, is not an active member of this room.",
    "agent_unavailable": "that agent cannot answer now.",
    "person_left": "the person this conversation acts for can no longer ask agents here.",
    "could_not_answer": "that agent's turn ended without an answer.",
    "no_reply": "no answer came in time.",
}
NOT_SAVED_REASON = "the ask could not be saved"
REFUSED_REASON = "the ask was refused: {why}"
SKILLS_SHOWN = 8
DESCRIPTION_CHARS = 200
NAME_SHOWN_CHARS = 80


@dataclass(frozen=True)
class Here:
    """The live room turn a call is made from: its mark, its room, and its roster."""

    mark: RoomTurn
    room: Any
    roster: Any


def here(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Optional[Here]:
    """The room's live turn this call is made from, with the server's calling agent; None anywhere else (no
    room, a later run, another workspace, an ``_agent_id`` that is not the mark's agent)."""
    from services.rooms.later_runs import the_room
    from services.rooms.roster import room_roster

    mark = current_room_turn()
    if (mark is None or mark.later or mark.agent_id is None or not mark.asker_id
            or str(mark.workspace_id) != str(workspace_id)):  # PRD-303: a turn no person asked for asks no agent
        return None
    caller = params.get("_agent_id")
    if caller is not None and str(caller) != str(mark.agent_id):
        return None
    room = the_room(db, mark.workspace_id, mark.room_id)
    return Here(mark, room, room_roster(db, room)) if room is not None else None


def not_in_a_room() -> Dict[str, Any]:
    return refused(NOT_IN_A_ROOM, NOT_IN_A_ROOM_REASON)


def checked_body(params: Dict[str, Any]) -> Any:
    """The body as text, or the refusal for one that is empty or too long."""
    body = params.get("body")
    words = body.strip() if isinstance(body, str) else ""
    if not words:
        return refused(NO_BODY, SENT_WRONG)
    cap = int(config.AGENT_ASK_BODY_MAX_CHARS)
    return refused(TOO_LONG.format(cap=cap), SENT_WRONG) if len(words) > cap else words


def resolved(entries: Sequence[Any], to: Any) -> Any:
    """The roster entry ``to`` names, by id or exact name, or the refusal for none or for a shared name. An id is
    ASCII digits only (``isdigit`` also takes digits ``int`` refuses, such as a superscript two)."""
    named = str(to).strip() if isinstance(to, (str, int)) and not isinstance(to, bool) else ""
    is_id = named.isascii() and named.isdecimal()
    by_id = [e for e in entries if is_id and e.id == int(named)]
    found = by_id or [e for e in entries if named and e.name == named]
    if len(found) == 1:
        return found[0]
    said = SAME_NAME if found else NO_SUCH_AGENT
    return refused(said.format(to=f'"{named[:NAME_SHOWN_CHARS]}"'), SENT_WRONG)


def _skills(db: Any, agent_id: int) -> List[str]:
    from modules.tools.discovery.agent_listing import assigned_skills

    return [skill["name"] for skill in assigned_skills(db, agent_id)][:SKILLS_SHOWN]


def askable(db: Any, spot: Here) -> List[Any]:
    """The room's agents the caller may ask: active members that can answer, the caller left out."""
    from core.models.core import Agent
    from services.rooms.eligibility import JoinRefused, check_agent

    ids = [e.id for e in spot.roster.agents if e.id != spot.mark.agent_id]
    agents = []
    for agent_id in ids:
        try:
            check_agent(db, spot.room.workspace_id, agent_id)
        except JoinRefused:
            continue
        agents.append(db.get(Agent, agent_id))
    return [agent for agent in agents if agent is not None]


async def _semantic(db: Any, workspace_id: Any, query: str, ids: set) -> Dict[int, float]:
    try:
        from core.routing.semantic_indexer import find_similar_agents

        found = await find_similar_agents(query, workspace_id, db, min_score=0.0)
    except Exception:  # noqa: BLE001 — ranked without it, as platform_recommend_agent is
        logger.exception("[rooms] no semantic scores for platform_find_agent")
        return {}
    return {agent.id: float(score) for agent, score in found if agent.id in ids}


def _matcher(db: Any, query: str, agents: List[Any]) -> Dict[int, float]:
    from types import SimpleNamespace

    try:
        from modules.coordination.agent_matcher import AgentMatcher

        task = SimpleNamespace(id=0, agent_role=None, input_context={"objective": query})
        ranked = AgentMatcher.rank(db, task, agents, task_spec={"required_tools": [], "agent_role": None})
    except Exception:  # noqa: BLE001 — ranked without it, as platform_recommend_agent is
        logger.exception("[rooms] no matcher scores for platform_find_agent")
        return {}
    return {r.agent_id: float(getattr(r, "total_score", 0.0) or 0.0) for r in ranked}


async def scores(db: Any, workspace_id: Any, query: str, agents: List[Any]) -> Dict[int, float]:
    """Each agent's fit for ``query``: ``platform_recommend_agent``'s blend (0.6 matcher, 0.4 semantic)."""
    if not query or not agents:
        return {}
    semantic = await _semantic(db, workspace_id, query, {a.id for a in agents})
    matcher = _matcher(db, query, agents)
    return {a.id: round(0.6 * matcher.get(a.id, 0.0) + 0.4 * semantic[a.id], 3) if a.id in semantic
            else round(matcher.get(a.id, 0.0), 3) for a in agents}


def card(db: Any, agent: Any, score: Optional[float]) -> Dict[str, Any]:
    """One agent the caller may ask, bounded."""
    return {"agent_id": agent.id, "name": agent.name, "job_title": getattr(agent, "job_title", None),
            "description": (agent.description or "")[:DESCRIPTION_CHARS], "skills": _skills(db, agent.id),
            "score": score}


__all__ = ["ANSWERED", "Here", "NOT_IN_A_ROOM", "NOT_SAVED", "NOT_SAVED_REASON", "NOT_YOURSELF", "NO_BODY",
           "NO_SUCH_AGENT", "REFUSED", "REFUSED_REASON", "REFUSED_UNSHOWN", "REFUSED_WHY", "REPLIED", "SAME_NAME",
           "SENT_LATER", "TIMED_OUT", "TOO_LONG", "askable", "card", "checked_body", "here", "not_in_a_room",
           "resolved", "scores"]
