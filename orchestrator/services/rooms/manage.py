"""Making and changing a room (PRD-289 Wave 1, §5.1, §5.2, US-103).

Every change here is one transaction, committed here with its audit row (``services.rooms.audit``,
US-110): a room is made with all its first members or not at all, a member is added or removed with the
room's event and the row, and nothing is written before every check has passed. A change whose audit row
cannot be written is rolled back whole (``RoomNotSaved``). A change to a room's members locks the room's row first, so two adds at once cannot both
pass a limit.

* ``create_room``: the maker becomes its room owner; the first members are checked
  (``services.rooms.eligibility``) and counted against the limits together with the maker.
* ``add_room_member`` / ``remove_room_member``: one person or one agent. Removing is ``mark_left``.
* ``leave_room``: the caller leaves. Whenever a change leaves people in the room and no room owner among
  them, the longest-standing of its members (room role ``member``, never a ``viewer``) becomes its owner
  in the same transaction (``_hand_over``). A room with no people left, or only viewers, stays, with
  its agents; only ``rooms:manage`` can manage it then.
* ``rename_room`` / ``delete_room``: deleting removes the room's messages and memberships with it (the
  foreign keys cascade), and its shared field (Wave 3), or keeps the room when the field cannot go; it
  cancels the scheduled tasks and Watches set in it in the same transaction.

Who may do each is the routes' check (``services.rooms.access``); what a member is shown as is
``services.rooms.roster``.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

from core.models.core import Chat
from core.models.rooms import (
    CHAT_KIND_ROOM, MEMBER_ROLE_MEMBER, MEMBER_ROLE_OWNER, MENTION_AGENT, MENTION_USER, ChatMember,
)
from services.board_events import notify_room_event
from services.rooms.audit import (
    ROOM_CREATED, ROOM_DELETED, ROOM_MEMBER_ADDED, ROOM_MEMBER_LEFT, ROOM_MEMBER_REMOVED, ROOM_RENAMED,
    commit_audited, commit_key_audited, member_detail,
)
from services.rooms.departures import people_in, tell_who_lost_the_room
from services.rooms.eligibility import JoinRefused, check_limits, check_member
from services.rooms.field import delete_with_the_room
from services.rooms.members import MemberRefused, add_member, mark_left
from services.rooms.roster import shown_rows
from services.rooms.schedules import cancel_the_rooms_tasks
from services.rooms.watches import cancel_the_rooms_watches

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


def _changed(db: Any, room: Any, *, actor_id: Optional[int], action: str, details: dict) -> None:
    """Emit the room's event (sent on commit), and commit the change with its audit row."""
    notify_room_event(db, workspace_id=room.workspace_id, chat_id=room.id)
    commit_audited(db, room, actor_user_id=actor_id, action=action, details=details)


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
    joined = [member_detail("user", creator_id, MEMBER_ROLE_OWNER)]
    joined += [member_detail(member.kind, int(member.id), member.role) for member in firsts]
    _changed(db, room, actor_id=creator_id, action=ROOM_CREATED, details={"roomKind": room_kind, "members": joined})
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
    _changed(db, room, actor_id=actor_id, action=ROOM_MEMBER_ADDED,
             details={"member": member_detail(member.kind, int(member.id), member.role)})
    return row


def _hand_over(db: Any, room: Any) -> Optional[int]:
    """With no room owner among the people left in the room (active in its workspace too), the
    longest-standing of its ``member``s becomes its owner (flushed); their ``users.id``, or None when
    nothing changed. A viewer is never promoted: with only viewers left nobody is, and the workspace's
    owners and admins (``rooms:manage``) can still manage the room."""
    people = [row for row in shown_rows(db, room.workspace_id, _active_rows(db, room)) if row.user_id is not None]
    if any(row.role == MEMBER_ROLE_OWNER for row in people):
        return None
    heirs = [row for row in people if row.role == MEMBER_ROLE_MEMBER]  # oldest first, ties by id
    if not heirs:
        return None
    heir = heirs[0]
    heir.role = MEMBER_ROLE_OWNER
    db.flush()
    return heir.user_id


def _end(db: Any, room: Any, *, actor_id: Optional[int], kind: str, member_id: int,
         action: str) -> Optional[Departure]:
    """The member's membership ended, the room handed over if it needs an owner, audited as ``action``; the room's
    event reaches the person who is out of it as well."""
    _lock(db, room)
    row = mark_left(db, room.id, **_ids(kind, member_id))
    if row is None:
        return None
    new_owner = _hand_over(db, room)
    tell_who_lost_the_room(db, room, [] if kind == MENTION_AGENT else [member_id])
    commit_audited(db, room, actor_user_id=actor_id, action=action,
                   details={"member": member_detail(kind, member_id), "newOwnerUserId": new_owner})
    return Departure(member=row, new_owner_user_id=new_owner)


def remove_room_member(db: Any, room: Any, *, actor_id: Optional[int], kind: str,
                       member_id: int) -> Optional[Departure]:
    """The member's membership, ended by ``actor_id``; committed. None (nothing written) when they are not
    a member."""
    return _end(db, room, actor_id=actor_id, kind=kind, member_id=member_id, action=ROOM_MEMBER_REMOVED)


def leave_room(db: Any, room: Any, *, user_id: int) -> Optional[Departure]:
    """The person leaves ``room``; committed. None when they were not a member."""
    return _end(db, room, actor_id=user_id, kind=MENTION_USER, member_id=user_id, action=ROOM_MEMBER_LEFT)


def rename_room(db: Any, room: Any, *, actor_id: Optional[int], title: str) -> Chat:
    """``room`` with its new title; committed."""
    before = room.title
    room.title = title
    db.flush()
    _changed(db, room, actor_id=actor_id, action=ROOM_RENAMED, details={"from": before, "to": title})
    return room


def delete_room(db: Any, room: Any, *, actor_id: Optional[int], api_key_id: Any = None) -> None:
    """``room`` deleted, with its messages and memberships (the foreign keys cascade) and its shared field
    (``services.rooms.field``, first: when the field's store does not take its delete the room is kept,
    ``RoomFieldNotDeleted``), and the work set from it that would run later cancelled
    (``services.rooms.schedules``, ``services.rooms.watches``); committed together. The people who were in it are
    told (``services.rooms.departures``). ``api_key_id``: a product's server key deleted its room (PRD-303), and the
    audit row names the key."""
    from services.board_events import notify_board_event
    from services.rooms.ticket_rooms import clear_task_link_on_room_delete

    delete_with_the_room(db, room.id)
    tell_who_lost_the_room(db, room, people_in(db, room.id))
    cancel_the_rooms_tasks(db, room)
    cancel_the_rooms_watches(db, room)
    cleared_task_id = clear_task_link_on_room_delete(db, room)
    if cleared_task_id is not None:
        notify_board_event(db, workspace_id=room.workspace_id, task_id=cleared_task_id, status="updated", event="task_updated")
    db.query(Chat).filter(Chat.id == room.id, Chat.kind == CHAT_KIND_ROOM).delete(synchronize_session=False)
    if api_key_id is not None:
        commit_key_audited(db, room, api_key_id=api_key_id, action=ROOM_DELETED, details={"roomKind": room.room_kind})
        return
    commit_audited(db, room, actor_user_id=actor_id, action=ROOM_DELETED, details={"roomKind": room.room_kind})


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
