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
* **The re-check before the post** (``refused_before_its_post``): a run can take a while, so the same re-check is
  read again at the room's door, just before any post made under a later mark is saved. A run that opened its own
  check (``checked_before_its_post``: a scheduled task) is re-checked by it: once it fails, nothing more is posted
  for that run, and the run's owner reads why (``PostCheck.refused``). Any other post under a later mark (a room's
  Watch: its verdicts, notices and cancelled report) is re-checked as the run its mark names
  (``LaterRun.of_the_mark``). It fails closed: no open check never means a pass. The one exception is the fixed
  note the agent posts when work does not run (``note_in_the_room``), which passes by name (``_its_fixed_note``).

Nothing here writes but the note.
"""
from __future__ import annotations

import contextlib
import logging
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator, List, Optional

from core import editions
from core.auth import person as people
from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM, MENTION_AGENT
from core.security.room_turn import RoomTurn, current_room_turn, room_turn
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

    @staticmethod
    def of_the_mark(turn: RoomTurn) -> "LaterRun":
        """The run a later mark names: its room, its person (none for the mark of a run that names no one) and its
        agent."""
        return LaterRun(workspace_id=str(turn.workspace_id), room_id=str(turn.room_id),
                        asker_id=int(turn.asker_id) if turn.asker_id else None, agent_id=turn.agent_id)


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


@dataclass(frozen=True)
class PostCheck:
    """The re-check a run's post is read against at the room's door: the run, and the reasons it failed there
    (empty while it passes). Once one is recorded, every later post of the run is refused for it."""

    run: LaterRun
    failures: List[str] = field(default_factory=list)

    @property
    def refused(self) -> Optional[str]:
        """Why the run's post was refused at the door, or None when it never was."""
        return self.failures[0] if self.failures else None

    def again(self, db: Any) -> Optional[str]:
        """The re-check read now (``why_it_does_not_run``); once it has failed, its first reason, unread."""
        if self.failures:
            return self.failures[0]
        reason = why_it_does_not_run(db, self.run)
        if reason is not None:
            self.failures.append(reason)
        return reason


_POST_CHECK: ContextVar[Optional[PostCheck]] = ContextVar("room_later_post_check", default=None)
# The room whose fixed note (``note_in_the_room``) is being posted now, or None.
_FIXED_NOTE: ContextVar[Optional[str]] = ContextVar("room_later_fixed_note", default=None)


@contextlib.contextmanager
def checked_before_its_post(run: LaterRun) -> Iterator[PostCheck]:
    """Inside, a post into ``run``'s room is saved only after the re-check passes again
    (``refused_before_its_post``); the check yielded tells the caller whether it failed."""
    check = PostCheck(run=run)
    token = _POST_CHECK.set(check)
    try:
        yield check
    finally:
        _POST_CHECK.reset(token)


def refused_before_its_post(db: Any, room_id: Any) -> Optional[str]:
    """Why a post into ``room_id`` under a room's later mark is refused by the re-check, read now; None when it
    passes, on any turn that is not a later run, and for the fixed note a run posts when it does not run
    (``_its_fixed_note``). The run's own check when it opened one for that room (``checked_before_its_post``);
    otherwise the re-check of the run the mark names (``LaterRun.of_the_mark``), so a post with no check open is
    re-checked too, never let through."""
    turn = current_room_turn()
    if turn is None or not turn.later:
        return None
    if _FIXED_NOTE.get() == str(room_id):
        return None
    check = _POST_CHECK.get()
    if check is not None and str(check.run.room_id) == str(room_id):
        return check.again(db)
    return why_it_does_not_run(db, LaterRun.of_the_mark(turn))


@contextlib.contextmanager
def _its_fixed_note(run: LaterRun) -> Iterator[None]:
    """Inside, the fixed note into ``run``'s room passes the door's re-check: it says why the work did not run, so
    the re-check has already failed. Opened by ``note_in_the_room`` alone."""
    token = _FIXED_NOTE.set(str(run.room_id))
    try:
        yield
    finally:
        _FIXED_NOTE.reset(token)


def note_in_the_room(db: Any, run: LaterRun, text: str, *, origin: str, link_type: str, link_id: str) -> None:
    """``text`` in the run's room, as its agent, under the run's mark and the fixed note's pass at the door
    (``_its_fixed_note``); nothing when the room is gone or the agent is no longer an active member of it."""
    room = the_room(db, run.workspace_id, run.room_id)
    if room is None or run.agent_id is None or not is_active_agent(db, room.id, int(run.agent_id)):
        logger.info("[rooms] no note for later work in room %s: the room or its agent is gone", run.room_id)
        return
    from services.chat_messenger import deliver_background_message

    with room_turn(run.mark()), _its_fixed_note(run):
        deliver_background_message(db, workspace_id=str(run.workspace_id), text=text, source={"origin": origin},
                                   chat_id=str(room.id), link_type=link_type, link_id=link_id,
                                   author_agent_id=int(run.agent_id))


__all__ = [
    "AGENT_GONE",
    "ASKER_LEFT",
    "ASKER_MAY_NOT_RUN_AGENTS",
    "LaterRun",
    "NO_ASKER",
    "PostCheck",
    "ROOM_GONE",
    "RUN_AGENTS",
    "agent_answers_here",
    "checked_before_its_post",
    "is_a_room",
    "may_run_agents",
    "note_in_the_room",
    "refused_before_its_post",
    "the_room",
    "why_it_does_not_run",
]
