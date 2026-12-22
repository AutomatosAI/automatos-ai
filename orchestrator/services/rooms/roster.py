"""A room's members as they are shown and counted (PRD-289 Wave 1, §5.1).

A room's roster is its active ``chat_members`` rows, less every person who is no longer an active
member of the room's workspace: somebody who leaves the workspace is out of its rooms at once, read
when the request arrives. "Active in the workspace" is the permission gate's own rule (the workspace's
owner, or an active ``workspace_members`` row: ``core.auth.person``), read for many people at once. On
an edition with one person (``local``, D10) that person is the install's operator, whom the gate
treats as the workspace's owner, so every person member counts.

Agents count while their row exists (deleting an agent deletes its memberships). A product's end user
(PRD-303) counts while their membership is active; they are shown by the display name the product gave
them in the room, and their id is their consent record's (``end_users.id``, a string), with the id the
product knows them by beside it. Every read here is a read: nothing is written.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

from core import editions
from core.auth import person as people
from core.cli_runtime import RUNTIME_CLI, runtime_kind_of
from core.models.core import Agent, User
from core.models.end_users import EndUser
from core.models.rooms import (
    MEMBER_ROLE_MEMBER, MEMBER_ROLE_OWNER, MENTION_AGENT, MENTION_END_USER, MENTION_USER, ChatMember,
)

AGENT_ACTIVE = "active"
UNNAMED_PERSON = "Someone"
UNNAMED_AGENT = "An agent"
ASKERS_ROLES = frozenset({MEMBER_ROLE_OWNER, MEMBER_ROLE_MEMBER})  # who may post may ask (api/rooms.py)


@dataclass(frozen=True)
class RosterEntry:
    """One shown member: a person (``kind`` ``user``), an agent or an end user (``end_user``), with their name
    and room role. ``id`` is a ``users.id`` or ``agents.id`` (an int), or an end user's consent record id (a
    string), whose ``end_user_id`` is the id their product knows them by.

    For agents, ``status`` is the agent's current status (e.g. ``active``, ``paused``, ``inactive``),
    ``can_answer`` is whether the agent can currently answer a room ``@`` mention (active and not a CLI session),
    and ``purpose`` is what the agent is for (its ``job_title``, or else its ``description``; PRD-297 §5.2).
    """

    kind: str
    id: Any
    name: str
    role: str
    added_at: Optional[datetime]
    status: Optional[str] = None
    can_answer: Optional[bool] = None
    purpose: Optional[str] = None
    end_user_id: Optional[str] = None


@dataclass(frozen=True)
class Roster:
    """A room's shown members, oldest membership first."""

    entries: Tuple[RosterEntry, ...]

    @property
    def people(self) -> Tuple[RosterEntry, ...]:
        return tuple(entry for entry in self.entries if entry.kind == MENTION_USER)

    @property
    def agents(self) -> Tuple[RosterEntry, ...]:
        return tuple(entry for entry in self.entries if entry.kind == MENTION_AGENT)

    @property
    def end_users(self) -> Tuple[RosterEntry, ...]:
        return tuple(entry for entry in self.entries if entry.kind == MENTION_END_USER)

    def holds(self, kind: str, member_id: Any) -> bool:
        """Whether ``kind``/``member_id`` is a shown member."""
        return any(entry.kind == kind and entry.id == member_id for entry in self.entries)


def active_people(db: Any, workspace_id: Any, user_ids: Iterable[int]) -> FrozenSet[int]:
    """Of ``user_ids``, the people active in the workspace now; all of them on a one-person edition."""
    wanted = frozenset(int(user_id) for user_id in user_ids)
    if not wanted or not editions.current().multi_person:
        return wanted
    return people.who_may_open_workspace(db, sorted(wanted), workspace_id)


def shown_rows(db: Any, workspace_id: Any, rows: Sequence[ChatMember]) -> List[ChatMember]:
    """``rows`` (active memberships) less the people no longer active in the workspace, in order."""
    active = active_people(db, workspace_id, [row.user_id for row in rows if row.user_id is not None])
    return [row for row in rows if row.user_id is None or row.user_id in active]


def shown_rows_by_room(db: Any, workspace_id: Any, room_ids: Sequence[Any]) -> Dict[Any, List[ChatMember]]:
    """Each room's shown memberships, for many rooms of one workspace in two reads."""
    if not room_ids:
        return {}
    rows = db.query(ChatMember).filter(ChatMember.chat_id.in_(list(room_ids)), ChatMember.left_at.is_(None)).order_by(
        ChatMember.created_at.asc(), ChatMember.id.asc()).all()
    by_room: Dict[Any, List[ChatMember]] = defaultdict(list)
    for row in shown_rows(db, workspace_id, rows):
        by_room[row.chat_id].append(row)
    return dict(by_room)


def names_of(db: Any, user_ids: Iterable[int], agent_ids: Iterable[int]) -> Tuple[Mapping[int, str], Mapping[int, str]]:
    """The display names of these people (``users.name``, else ``username``) and agents."""
    users = sorted({int(user_id) for user_id in user_ids})
    agents = sorted({int(agent_id) for agent_id in agent_ids})
    user_names = {row.id: row.name or row.username for row in
                  db.query(User.id, User.name, User.username).filter(User.id.in_(users)).all()} if users else {}
    agent_names = {row.id: row.name for row in
                   db.query(Agent.id, Agent.name).filter(Agent.id.in_(agents)).all()} if agents else {}
    return user_names, agent_names


def agent_is_session(configuration: Any) -> bool:
    """Whether an agent runs as a terminal CLI session and therefore cannot answer in a room."""
    return runtime_kind_of(configuration or {}) == RUNTIME_CLI


def agent_can_answer(status: Optional[str], configuration: Any) -> bool:
    """Whether an agent with ``status`` and ``configuration`` can currently answer a room ``@`` mention."""
    return status == AGENT_ACTIVE and not agent_is_session(configuration)


def agent_purpose(job_title: Any, description: Any) -> Optional[str]:
    """What an agent is for (PRD-297 §5.2): its job title if set, else its description, or None."""
    title = job_title.strip() if isinstance(job_title, str) else ""
    if title:
        return title
    desc = description.strip() if isinstance(description, str) else ""
    return desc or None


_agent_purpose = agent_purpose


def _agent_info(
    db: Any,
    agent_ids: Iterable[int],
) -> Dict[int, Tuple[Optional[str], Optional[str], bool, Optional[str]]]:
    """Each agent's display name, status, answerability, and purpose (job title or description)."""
    agents = sorted({int(agent_id) for agent_id in agent_ids})
    if not agents:
        return {}
    rows = (db.query(Agent.id, Agent.name, Agent.status, Agent.configuration, Agent.job_title, Agent.description)
            .filter(Agent.id.in_(agents)).all())
    return {
        row.id: (
            row.name,
            row.status,
            agent_can_answer(row.status, row.configuration),
            _agent_purpose(getattr(row, "job_title", None), getattr(row, "description", None)),
        )
        for row in rows
    }


def end_user_ids_of(db: Any, record_ids: Iterable[Any]) -> Mapping[str, str]:
    """The id each product knows these end users by, keyed by their consent record id (a string)."""
    wanted = sorted({str(record) for record in record_ids})
    if not wanted:
        return {}
    rows = db.query(EndUser.id, EndUser.end_user_id).filter(EndUser.id.in_(wanted)).all()
    return {str(row.id): row.end_user_id for row in rows}


def entries_of(db: Any, rows: Sequence[ChatMember]) -> Tuple[RosterEntry, ...]:
    """``rows`` as roster entries, with names (and each agent's status, answerability, and purpose)."""
    user_names, _ = names_of(db, [r.user_id for r in rows if r.user_id is not None], ())
    agent_info = _agent_info(db, [r.agent_id for r in rows if r.agent_id is not None])
    end_users = end_user_ids_of(db, [r.end_user_record_id for r in rows if r.end_user_record_id is not None])
    return tuple(_end_user_entry(row, end_users) if row.end_user_record_id is not None
                 else _entry(row, user_names, agent_info) for row in rows)


def _end_user_entry(row: ChatMember, end_users: Mapping[str, str]) -> RosterEntry:
    record = str(row.end_user_record_id)
    return RosterEntry(MENTION_END_USER, record, row.display_name or UNNAMED_PERSON, row.role, row.created_at,
                       end_user_id=end_users.get(record))


def _entry(
    row: ChatMember,
    user_names: Mapping[int, str],
    agent_info: Mapping[int, Tuple[Optional[str], Optional[str], bool, Optional[str]]],
) -> RosterEntry:
    if row.user_id is not None:
        return RosterEntry(MENTION_USER, row.user_id, user_names.get(row.user_id) or UNNAMED_PERSON, row.role,
                           row.created_at)
    name, status, can_answer, purpose = agent_info.get(row.agent_id, (None, None, False, None))
    return RosterEntry(MENTION_AGENT, row.agent_id, name or UNNAMED_AGENT, row.role,
                       row.created_at, status=status, can_answer=can_answer, purpose=purpose)


def asker_may_post(roster: Roster, asker_id: int) -> bool:
    """Whether ``asker_id`` is a shown member of the room (``roster``) who may post in it, and so ask its agents:
    room role owner or member. Read for a live turn (``services.rooms.turns``) and for each later run
    (``services.rooms.later_runs``)."""
    entry = next((e for e in roster.people if e.id == asker_id), None)
    return entry is not None and entry.role in ASKERS_ROLES


def end_user_may_post(roster: Roster, record_id: Any) -> bool:
    """Whether the end user (by consent record id) is a shown member of the room who may post in it, and so
    ask its agents (PRD-303: an end user joins as ``member``)."""
    entry = next((e for e in roster.end_users if e.id == str(record_id)), None)
    return entry is not None and entry.role in ASKERS_ROLES


def room_roster(db: Any, room: Any) -> Roster:
    """``room``'s shown members, with names, oldest membership first."""
    rows = db.query(ChatMember).filter(ChatMember.chat_id == room.id, ChatMember.left_at.is_(None)).order_by(
        ChatMember.created_at.asc(), ChatMember.id.asc()).all()
    return Roster(entries=entries_of(db, shown_rows(db, room.workspace_id, rows)))


__all__ = [
    "AGENT_ACTIVE",
    "ASKERS_ROLES",
    "Roster",
    "RosterEntry",
    "active_people",
    "agent_can_answer",
    "agent_is_session",
    "agent_purpose",
    "asker_may_post",
    "end_user_ids_of",
    "end_user_may_post",
    "entries_of",
    "names_of",
    "room_roster",
    "shown_rows",
    "shown_rows_by_room",
]
