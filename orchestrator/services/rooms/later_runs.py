"""Work set from a room that runs later, under the room's rule (PRD-289 §5.3, §5.11).

An agent answering a mention in a room may set work that runs afterwards and posts back into the room: a
scheduled task (``services.rooms.schedules``). Nobody is in front of it when it runs, so each run is checked
again before anything is read or run, and runs under the room's mark with ``later`` set
(``core.security.room_turn``): every room rule reads that mark, and the room's door accepts the post it makes.

* **The re-check** (``why_it_does_not_run``, every run): the room still exists in the work's workspace; the
  person it was set for is still a shown member who may post in it (room role owner or member, and active in
  the workspace: ``roster.asker_may_post``) and still holds ``agents:execute`` in the workspace
  (``may_run_agents``, read from their own membership: no request exists here, and a super admin's status is
  never read); its agent is still a shown member of the room and able to answer (``agent_answers_here``). Work
  that names no person does not run. Each answer is a reason in plain words, or None.
* **The mark** (``LaterRun.mark``): the room, the recorded person, the agent, ``later``.
* **The note** (``note_in_the_room``): one short line in the room, as the agent, under the mark, when work does
  not run; nothing when the agent is no longer a member (the door would refuse it) or the room is gone.

Nothing here writes but the note.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any, Optional

from core import editions
from core.auth import person as people
from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM, MENTION_AGENT
from core.security.room_turn import RoomTurn, room_turn
from modules.policy.roles import WorkspaceRole, workspace_has_permission
from services.rooms.eligibility import JoinRefused, check_agent
from services.rooms.members import is_active_agent
from services.rooms.roster import asker_may_post, room_roster

logger = logging.getLogger(__name__)

RUN_AGENTS = "agents:execute"
NO_ASKER = "it does not say who set it"
ROOM_GONE = "its room no longer exists"
ASKER_LEFT = "the person who set it can no longer post in this room"
ASKER_MAY_NOT_RUN_AGENTS = "the person who set it can no longer run agents in this workspace"
AGENT_GONE = "its agent is no longer in this room or can't answer now"


@dataclass(frozen=True)
class LaterRun:
    """One run of work set from a room: its workspace, its room, the person it was set for (None when it names
    none) and its agent."""

    workspace_id: str
    room_id: Optional[str]
    asker_id: Optional[int]
    agent_id: Optional[int]

    def mark(self) -> RoomTurn:
        """The room's mark this run runs under: a later run. A run that names no person runs nothing; its note
        is posted under a mark that names no one (``asker_id`` 0, as ``services.rooms.approvals._mark``)."""
        return RoomTurn(room_id=str(self.room_id), workspace_id=str(self.workspace_id),
                        asker_id=int(self.asker_id or 0), agent_id=self.agent_id, later=True)


def _uuid(value: Any) -> Optional[uuid.UUID]:
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except (TypeError, ValueError):
        return None


def the_room(db: Any, workspace_id: Any, room_id: Any) -> Optional[Chat]:
    """The room ``room_id`` names in ``workspace_id``, or None (gone, not a room, another workspace's)."""
    room, workspace = _uuid(room_id), _uuid(workspace_id)
    if room is None or workspace is None:
        return None
    return db.query(Chat).filter(Chat.id == room, Chat.workspace_id == workspace, Chat.kind == CHAT_KIND_ROOM).first()


def is_a_room(db: Any, workspace_id: Any, chat_id: Any) -> bool:
    """Whether ``chat_id`` is a room of ``workspace_id`` (one read of its kind)."""
    chat, workspace = _uuid(chat_id), _uuid(workspace_id)
    if chat is None or workspace is None:
        return False
    row = db.query(Chat.kind).filter(Chat.id == chat, Chat.workspace_id == workspace).first()
    return row is not None and row.kind == CHAT_KIND_ROOM


def _workspace_role(db: Any, workspace_id: Any, person_id: int) -> Optional[str]:
    """The person's workspace role: their active member row's, else owner by ``workspaces.owner_id``, else None
    (``core.auth.workspace_permission``'s rule). On an edition with one person, that person is the workspace's
    owner, as the permission gate treats them."""
    if not editions.current().multi_person:
        return WorkspaceRole.OWNER.value
    person = people.by_user_pk(int(person_id))
    row = people.member_row(db, person, workspace_id)
    if row:
        return row[0]
    return WorkspaceRole.OWNER.value if people.owns_workspace(db, person, workspace_id) else None


def may_run_agents(db: Any, workspace_id: Any, person_id: int) -> bool:
    """Whether the person holds ``agents:execute`` in the workspace now."""
    return workspace_has_permission(_workspace_role(db, workspace_id, person_id), RUN_AGENTS)


def agent_answers_here(db: Any, room: Any, agent_id: Optional[int], roster: Any = None) -> bool:
    """Whether the agent is a shown member of ``room`` and able to answer (``eligibility.check_agent``)."""
    if agent_id is None or not (roster or room_roster(db, room)).holds(MENTION_AGENT, int(agent_id)):
        return False
    try:
        check_agent(db, room.workspace_id, int(agent_id))
    except JoinRefused:
        return False
    return True


def why_it_does_not_run(db: Any, run: LaterRun) -> Optional[str]:
    """Why ``run`` does not run now, in plain words; None when it runs. Read before anything of it runs."""
    if not run.asker_id:
        return NO_ASKER
    room = the_room(db, run.workspace_id, run.room_id)
    if room is None:
        return ROOM_GONE
    roster = room_roster(db, room)
    if not asker_may_post(roster, run.asker_id):
        return ASKER_LEFT
    if not may_run_agents(db, run.workspace_id, run.asker_id):
        return ASKER_MAY_NOT_RUN_AGENTS
    if not agent_answers_here(db, room, run.agent_id, roster):
        return AGENT_GONE
    return None


def note_in_the_room(db: Any, run: LaterRun, text: str, *, origin: str, link_type: str, link_id: str) -> None:
    """``text`` in the run's room, as its agent, under the run's mark; nothing when the room is gone or the agent
    is no longer an active member of it."""
    room = the_room(db, run.workspace_id, run.room_id)
    if room is None or run.agent_id is None or not is_active_agent(db, room.id, int(run.agent_id)):
        logger.info("[rooms] no note for later work in room %s: the room or its agent is gone", run.room_id)
        return
    from services.chat_messenger import deliver_background_message

    with room_turn(run.mark()):
        deliver_background_message(db, workspace_id=str(run.workspace_id), text=text, source={"origin": origin},
                                   chat_id=str(room.id), link_type=link_type, link_id=link_id,
                                   author_agent_id=int(run.agent_id))


__all__ = [
    "AGENT_GONE",
    "ASKER_LEFT",
    "ASKER_MAY_NOT_RUN_AGENTS",
    "LaterRun",
    "NO_ASKER",
    "ROOM_GONE",
    "RUN_AGENTS",
    "agent_answers_here",
    "is_a_room",
    "may_run_agents",
    "note_in_the_room",
    "the_room",
    "why_it_does_not_run",
]
