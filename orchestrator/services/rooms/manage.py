"""Making and changing a room (PRD-289 Wave 1, §5.1, §5.2, US-103).

Every change here is one transaction, committed here: a room is made with all its first members or not
at all, a member is added or removed with the room's event, and nothing is written before every check
has passed. A change to a room's members locks the room's row first, so two adds at once cannot both
pass a limit.

* ``create_room``: the maker becomes its room owner; the first members are checked
  (``services.rooms.eligibility``) and counted against the limits together with the maker.
* ``add_room_member`` / ``remove_room_member``: one person or one agent. Removing is ``mark_left``.
* ``leave_room``: the caller leaves. Whenever a change leaves people in the room and no room owner among
  them, the longest-standing of them becomes its owner in the same transaction (``_hand_over``). A room
  with no people left stays, with its agents; only ``rooms:manage`` can manage it then.
* ``rename_room`` / ``delete_room``: deleting removes the room's messages and memberships with it (the
  foreign keys cascade).

Who may do each is the routes' check (``services.rooms.access``); what a member is shown as is
``services.rooms.roster``.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM, MEMBER_ROLE_MEMBER, MEMBER_ROLE_OWNER, MENTION_AGENT, ChatMember
from services.board_events import notify_room_event
from services.rooms.eligibility import JoinRefused, check_limits, check_member
from services.rooms.members import MemberRefused, add_member, mark_left
from services.rooms.roster import shown_rows

LISTED_TWICE = "A member is listed twice."


@dataclass(frozen=True)
class NewMember:
    """A person (``kind`` ``user``) or an agent to add, in a room role."""

    kind: str
    id: int
    role: str = MEMBER_ROLE_MEMBER


@dataclass(frozen=True)
class Departure:
    """A membership that ended, and the person who became the room's owner because of it (or None)."""

    member: ChatMember
    new_owner_user_id: Optional[int]


def _ids(kind: str, member_id: int) -> dict:
    return {"agent_id": member_id} if kind == MENTION_AGENT else {"user_id": member_id}


def _active_rows(db: Any, room: Any) -> List[ChatMember]:
    return db.query(ChatMember).filter(ChatMember.chat_id == room.id, ChatMember.left_at.is_(None)).order_by(
        ChatMember.created_at.asc(), ChatMember.id.asc()).all()


def _lock(db: Any, room: Any) -> None:
    """Hold the room's row until the transaction ends: its member changes are made one at a time."""
    db.query(Chat.id).filter(Chat.id == room.id).with_for_update().first()


def _changed(db: Any, room: Any) -> None:
    """Emit the room's event (sent on commit) and commit."""
    notify_room_event(db, workspace_id=room.workspace_id, chat_id=room.id)
    db.commit()


def _firsts(members: Sequence[NewMember], creator_id: int) -> List[NewMember]:
    """The first members other than the maker, each once; ``JoinRefused`` for one listed twice."""
    seen, firsts = set(), []
    for member in members:
        key = (member.kind, int(member.id))
        if key in seen:
            raise JoinRefused(LISTED_TWICE)
        seen.add(key)
        if not (member.kind != MENTION_AGENT and int(member.id) == creator_id):
            firsts.append(member)
    return firsts


def create_room(db: Any, *, workspace_id: Any, creator_id: int, title: str, room_kind: str,
                members: Sequence[NewMember]) -> Chat:
    """A new room in ``workspace_id`` with its maker as room owner and ``members``; committed.
    ``JoinRefused`` (nothing written) when a first member may not join or the room would be past a limit."""
    workspace = workspace_id if isinstance(workspace_id, uuid.UUID) else uuid.UUID(str(workspace_id))
    firsts = _firsts(members, creator_id)
    for member in firsts:
        check_member(db, workspace, member.kind, member.id, member.role)
    check_limits(1 + len(firsts), sum(1 for member in firsts if member.kind == MENTION_AGENT))
    room = Chat(user_id=creator_id, workspace_id=workspace, title=title, kind=CHAT_KIND_ROOM, room_kind=room_kind)
    db.add(room)
    db.flush()
    try:
        add_member(db, room, user_id=creator_id, role=MEMBER_ROLE_OWNER, added_by_user_id=creator_id)
        for member in firsts:
            add_member(db, room, role=member.role, added_by_user_id=creator_id, **_ids(member.kind, member.id))
    except MemberRefused:
        db.rollback()
        raise
    _changed(db, room)
    return room


def add_room_member(db: Any, room: Any, *, actor_id: int, member: NewMember) -> ChatMember:
    """``member`` added to ``room``; committed. ``JoinRefused`` or ``MemberRefused`` (already a member),
    nothing written, when they may not join."""
    _lock(db, room)
    check_member(db, room.workspace_id, member.kind, member.id, member.role)
    shown = shown_rows(db, room.workspace_id, _active_rows(db, room))
    agents = sum(1 for row in shown if row.agent_id is not None) + (1 if member.kind == MENTION_AGENT else 0)
    check_limits(len(shown) + 1, agents)
    try:
        row = add_member(db, room, role=member.role, added_by_user_id=actor_id, **_ids(member.kind, member.id))
    except MemberRefused:
        db.rollback()
        raise
    _changed(db, room)
    return row


def _hand_over(db: Any, room: Any) -> Optional[int]:
    """With people left in the room and no room owner among them, the longest-standing of them becomes
    its owner (flushed); their ``users.id``, or None when nothing changed."""
    people = [row for row in shown_rows(db, room.workspace_id, _active_rows(db, room)) if row.user_id is not None]
    if not people or any(row.role == MEMBER_ROLE_OWNER for row in people):
        return None
    heir = people[0]
    heir.role = MEMBER_ROLE_OWNER
    db.flush()
    return heir.user_id


def remove_room_member(db: Any, room: Any, *, kind: str, member_id: int) -> Optional[Departure]:
    """The member's membership, ended; committed. None (nothing written) when they are not a member."""
    _lock(db, room)
    row = mark_left(db, room.id, **_ids(kind, member_id))
    if row is None:
        return None
    new_owner = _hand_over(db, room)
    _changed(db, room)
    return Departure(member=row, new_owner_user_id=new_owner)


def leave_room(db: Any, room: Any, *, user_id: int) -> Optional[Departure]:
    """The person leaves ``room``; committed. None when they were not a member."""
    return remove_room_member(db, room, kind="user", member_id=user_id)


def rename_room(db: Any, room: Any, *, title: str) -> Chat:
    """``room`` with its new title; committed."""
    room.title = title
    db.flush()
    _changed(db, room)
    return room


def delete_room(db: Any, room: Any) -> None:
    """``room`` deleted, with its messages and memberships (the foreign keys cascade); committed."""
    notify_room_event(db, workspace_id=room.workspace_id, chat_id=room.id)
    db.query(Chat).filter(Chat.id == room.id, Chat.kind == CHAT_KIND_ROOM).delete(synchronize_session=False)
    db.commit()


__all__ = [
    "Departure",
    "LISTED_TWICE",
    "NewMember",
    "add_room_member",
    "create_room",
    "delete_room",
    "leave_room",
    "remove_room_member",
    "rename_room",
]
