"""A room's members, read and written (PRD-289 Wave 1, §5.1).

A member is a person (``user_id``), an agent (``agent_id``) or, in a product's room (PRD-303), a product's
end user (``end_user_record_id``, their consent record, with the ``display_name`` the product gave them),
with a role in the room. A membership is
active while ``left_at`` is NULL; a member who leaves keeps their row, and joining again adds a new one.

Reads answer active memberships only. Writes add a row or mark one left, and leave the transaction
to the caller to commit, so a route can make a room, its members and its audit rows in one. Nothing
here checks a limit, a permission, or that the person or agent belongs to the room's workspace: the
routes do (``ROOM_MAX_MEMBERS``, ``ROOM_MAX_AGENT_MEMBERS``, the role table). The table's own rules
hold: exactly one of a person, an agent or an end user, a known role, one active row per member.

A membership is also muted or not (PRD-289 Wave 4, D12: ``set_muted``). Muting is the member's own: it
holds on their row, so a member who leaves and is added again has a new row and starts unmuted.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, List, Optional

from sqlalchemy import func, update
from sqlalchemy.exc import IntegrityError

from core.models.rooms import (
    ACTIVE_AGENT_INDEX, ACTIVE_END_USER_INDEX, ACTIVE_PERSON_INDEX, CHAT_KIND_ROOM, MEMBER_ROLE_MEMBER, MEMBER_ROLES,
    ChatMember,
)


class MemberRefused(ValueError):
    """A membership the table's rules do not allow: not a room, not exactly one member, an unknown role,
    a person or agent that does not exist, or a member already active in the room."""


ONE_MEMBER = "A room member is one person, one agent or one end user: name exactly one."
UNKNOWN_ROLE = "A room member's role is one of: " + ", ".join(MEMBER_ROLES) + "."
ALREADY_A_MEMBER = "Already an active member of this room."
NOT_A_ROOM = "Only a room has members."
NO_SUCH_MEMBER = "No such person or agent."


def _active(db: Any, chat_id: Any) -> Any:
    return db.query(ChatMember).filter(ChatMember.chat_id == chat_id, ChatMember.left_at.is_(None))


def active_members(db: Any, chat_id: Any) -> List[ChatMember]:
    """The room's active members, people and agents, oldest membership first."""
    return _active(db, chat_id).order_by(ChatMember.created_at.asc(), ChatMember.id.asc()).all()


def person_membership(db: Any, chat_id: Any, user_id: int) -> Optional[ChatMember]:
    """The person's active membership of the room, or None."""
    return _active(db, chat_id).filter(ChatMember.user_id == user_id).first()


def agent_membership(db: Any, chat_id: Any, agent_id: int) -> Optional[ChatMember]:
    """The agent's active membership of the room, or None."""
    return _active(db, chat_id).filter(ChatMember.agent_id == agent_id).first()


def end_user_membership(db: Any, chat_id: Any, end_user_record_id: Any) -> Optional[ChatMember]:
    """The end user's active membership of the room, by their consent record id, or None (PRD-303)."""
    return _active(db, chat_id).filter(ChatMember.end_user_record_id == end_user_record_id).first()


def _one_of(*members: Any) -> bool:
    return sum(member is not None for member in members) == 1


def is_active_person(db: Any, chat_id: Any, user_id: int) -> bool:
    """Whether the person is an active member of the room."""
    return person_membership(db, chat_id, user_id) is not None


def is_active_agent(db: Any, chat_id: Any, agent_id: int) -> bool:
    """Whether the agent is an active member of the room."""
    return agent_membership(db, chat_id, agent_id) is not None


def add_member(db: Any, room: Any, *, user_id: Optional[int] = None, agent_id: Optional[int] = None,
               end_user_record_id: Any = None, display_name: Optional[str] = None,
               role: str = MEMBER_ROLE_MEMBER, added_by_user_id: Optional[int] = None) -> ChatMember:
    """A new active membership of ``room`` (a ``chats`` row of kind ``room``) for one person, one agent or
    one end user (with the display name the product gave them), in the room's workspace. Flushed, not
    committed. ``MemberRefused`` when the table's rules refuse it; the caller's transaction stays usable
    (the insert runs in a savepoint)."""
    if getattr(room, "kind", None) != CHAT_KIND_ROOM:
        raise MemberRefused(NOT_A_ROOM)
    if not _one_of(user_id, agent_id, end_user_record_id):
        raise MemberRefused(ONE_MEMBER)
    if role not in MEMBER_ROLES:
        raise MemberRefused(UNKNOWN_ROLE)
    row = ChatMember(chat_id=room.id, workspace_id=room.workspace_id, user_id=user_id, agent_id=agent_id,
                     end_user_record_id=end_user_record_id,
                     display_name=display_name if end_user_record_id is not None else None,
                     role=role, added_by_user_id=added_by_user_id)
    try:
        with db.begin_nested():
            db.add(row)
            db.flush()
    except IntegrityError as refused:
        raise MemberRefused(_why(refused)) from None
    return row


def set_muted(db: Any, member: ChatMember, muted: bool) -> bool:
    """Mute or unmute one active membership (the member's own row only); the state it now holds. Setting
    the state it already holds changes nothing. Flushed, not committed."""
    if member.muted != muted:
        member.muted = muted
        db.flush()
    return bool(member.muted)


def mark_read(db: Any, member: ChatMember) -> datetime:
    """Advance one active membership's ``last_read_at`` watermark monotonically to at least now.
    Flushed, not committed."""
    now_expr = func.clock_timestamp()
    watermark = func.greatest(func.coalesce(ChatMember.last_read_at, now_expr), now_expr)
    read_at = db.execute(
        update(ChatMember)
        .where(ChatMember.id == member.id)
        .values(last_read_at=watermark)
        .returning(ChatMember.last_read_at)
    ).scalar_one()
    member.last_read_at = read_at
    return read_at


def _why(refused: IntegrityError) -> str:
    """An active member's second row breaks a unique index; anything else, a foreign key."""
    said = str(getattr(refused, "orig", refused))
    active = (ACTIVE_PERSON_INDEX, ACTIVE_AGENT_INDEX, ACTIVE_END_USER_INDEX)
    return ALREADY_A_MEMBER if any(index in said for index in active) else NO_SUCH_MEMBER


def _membership_of(db: Any, chat_id: Any, user_id: Optional[int], agent_id: Optional[int],
                   end_user_record_id: Any) -> Optional[ChatMember]:
    if user_id is not None:
        return person_membership(db, chat_id, user_id)
    if agent_id is not None:
        return agent_membership(db, chat_id, agent_id)
    return end_user_membership(db, chat_id, end_user_record_id)


def mark_left(db: Any, chat_id: Any, *, user_id: Optional[int] = None, agent_id: Optional[int] = None,
              end_user_record_id: Any = None) -> Optional[ChatMember]:
    """The member's active membership, now marked left; None when they had none. Flushed, not committed."""
    if not _one_of(user_id, agent_id, end_user_record_id):
        raise MemberRefused(ONE_MEMBER)
    row = _membership_of(db, chat_id, user_id, agent_id, end_user_record_id)
    if row is None:
        return None
    row.left_at = datetime.now(timezone.utc)
    db.flush()
    return row


__all__ = [
    "ALREADY_A_MEMBER",
    "MemberRefused",
    "NOT_A_ROOM",
    "NO_SUCH_MEMBER",
    "ONE_MEMBER",
    "UNKNOWN_ROLE",
    "active_members",
    "add_member",
    "agent_membership",
    "end_user_membership",
    "is_active_agent",
    "is_active_person",
    "mark_left",
    "mark_read",
    "person_membership",
    "set_muted",
]
