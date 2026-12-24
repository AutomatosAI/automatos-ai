"""A board ticket as the board's API serves it (moved out of api/board_tasks.py).

Its columns, its agent's name and icon, (PRD-252 R3) why it waits in Review or
Blocked, as the codes ``core.services.ticket_reasons`` gives, and (R4) its
number, #0042 or a mission step's #0051.3. PRE-11 (7 Oct): whether the owner added
its answer to knowledge (``knowledge_document_id``, services/owner_knowledge.py).
PRD-268 US-C17b: where it stands, what happens next and what Try again does
(``display_state``, ``next_step``, ``retry``; services/proactive/display_state.py). Ticket PR fields:
the pull request its session reported (``pull_request``, re-checked by services/ticket_pull_request.py).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from core.models import Agent
from core.models.core import BoardTask
from core.services.ticket_reasons import blocked_code, review_reason
from core.utils.agent_resolver import public_id_text
from services.owner_knowledge import CARD_TAG, with_knowledge_ids
from services.proactive.display_state import ticket_status
from services.ticket_numbers import ticket_numbers
from services.ticket_pull_request import pull_request_of
from services.ticket_redo import kept_draft, times_sent_back


def board_dict(task: BoardTask, number: Optional[str] = None) -> Dict[str, Any]:
    """A ticket's columns, its number, why it waits in Review or Blocked, how
    often it was sent back (R2: the review panel suggests Discuss after three),
    (F243) the draft a failed redo keeps on the card's face, (PRD-268 §6.11.1)
    its status, next step and retry, and the pull request its session reported."""
    reason = review_reason(task)
    return {**task.to_dict(), "number": number, "review_reason": reason,
            "blocked_code": blocked_code(task), "times_sent_back": times_sent_back(task),
            "kept_draft": kept_draft(task), "pull_request": pull_request_of(getattr(task, "runtime_ref", None)),
            **ticket_status(task, reason)}


def _without_linked_room_id(served: Dict[str, Any], linked_room: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Never expose raw ``runtime_ref.linked_room_id`` unless the caller is an active room member."""
    if linked_room and linked_room.get("id"):
        return served
    ref = served.get("runtime_ref")
    if not isinstance(ref, dict) or "linked_room_id" not in ref:
        return served
    return {**served, "runtime_ref": {k: v for k, v in ref.items() if k != "linked_room_id"}}


def enrich_with_agents(
    tasks: List[BoardTask],
    db: Session,
    workspace_id: Any,
    *,
    viewer_user_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Join agent info, viewer-scoped linked room (PRD-297 W5), and (PRE-11) each card's
    ``knowledge_document_id``: the owner's copy of its answer, or None.

    Agents are resolved within ``workspace_id`` only; linked rooms are disclosed only to active
    members of the room (non-members see ``{exists: True, member: False}`` and SDK keys see None).
    """
    from services.rooms.ticket_rooms import linked_rooms_for_tasks

    numbers = ticket_numbers(db, workspace_id, tasks)
    agents = _workspace_agents(db, workspace_id, tasks)
    rooms = linked_rooms_for_tasks(db, workspace_id, tasks, viewer_user_id=viewer_user_id)
    shown = []
    for t in tasks:
        linked = rooms.get(t.id)
        item = _with_agent(board_dict(t, numbers.get(t.id)), agents.get(t.assigned_agent_id))
        item = _without_linked_room_id(item, linked)
        shown.append({**item, "linked_room": linked})
    return with_knowledge_ids(db, workspace_id, shown, CARD_TAG)


def _workspace_agents(db: Session, workspace_id: Any, tasks: List[BoardTask]) -> Dict[int, Any]:
    """The tickets' agents (id, name and public id only), by id, from this workspace only."""
    agent_ids = {t.assigned_agent_id for t in tasks if t.assigned_agent_id}
    if not agent_ids:
        return {}
    return {
        a.id: a
        for a in db.query(Agent.id, Agent.name, Agent.public_id)
        .filter(Agent.id.in_(agent_ids), Agent.workspace_id == workspace_id)
        .all()
    }


def _with_agent(served: Dict[str, Any], agent: Any) -> Dict[str, Any]:
    """The ticket with its agent: ``agent`` (integer id, name, icon) when the workspace has it, and always
    ``agent_public_id``, beside ``assigned_agent_id``: the agent's public id as text, or None when there is no
    agent of the workspace or it carries none. The run a product starts names its agent so in the execute
    answer and the callback too (PRD-274 decision 37). ``agent_icon`` is always None: an agent has no board icon
    of its own; the web app finds one by the agent's category, in the icon settings its agent lists use."""
    with_public_id = {**served, "agent_public_id": public_id_text(getattr(agent, "public_id", None))}
    if not agent:
        return with_public_id
    return {**with_public_id, "agent": {"id": agent.id, "name": agent.name, "agent_icon": None}}
