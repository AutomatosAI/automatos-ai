"""A product's rooms and their members (PRD-303 §5.1, §5.2, US-C1).

A product room (``room_kind`` = product) is made, changed and deleted by a product's server key only
(``api.product_rooms``). Its members are the product's end users and lean agents of the key's workspace, never a
person of the workspace (D2). The same write paths as a person's room are used: ``members.add_member`` and
``mark_left``, ``eligibility.check_agent`` and ``check_limits``, ``manage.delete_room``; every change is one
transaction committed with its audit row, which names the key (``audit.commit_key_audited``).

* **An end user** joins as ``member``, while their consent is on record and no erase of them has started
  (``CONFLICT``, the message a key's turn gives, otherwise), with a display name (``checked_display_name``) that
  lives on their membership only. Leaving clears it: the name goes when the membership does. No two active end-user
  members of a room hold the same name (``name_key``: after NFC and case folding), so one cannot pose as another
  in front of the agent or the group: two in one request are ``INVALID`` (``NAME_LISTED_TWICE``), a name another
  member holds is ``CONFLICT`` (``NAME_TAKEN``) on an add and on a rename.
* **An agent** joins when it is a lean agent of the key's workspace, named by its public id, active and able to
  answer in a room (``INVALID`` otherwise).
* ``ROOM_MAX_MEMBERS`` and ``ROOM_MAX_AGENT_MEMBERS`` count end users and agents as they count people and agents.

``chats.user_id`` (a room's creator) is the key's service user (``api.chat_server_key.service_user_for``): the row
needs one, no person made the room, and the key's token limit counts the room's turns by it.
"""
from __future__ import annotations

import unicodedata
import uuid
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Union

from core.models.core import Agent, Chat
from core.models.end_users import consent_record_id, record_held
from core.models.rooms import (
    CHAT_KIND_ROOM, DISPLAY_NAME_MAX, MEMBER_ROLE_MEMBER, MENTION_AGENT, MENTION_END_USER, ROOM_KIND_PRODUCT, ChatMember,
)
from services.board_events import notify_room_event
from services.rooms.audit import (
    ROOM_CREATED, ROOM_MEMBER_ADDED, ROOM_MEMBER_REMOVED, ROOM_RENAMED, commit_key_audited,
)
from services.rooms.eligibility import JoinRefused, check_agent, check_limits
from services.rooms.members import MemberRefused, add_member, end_user_membership, mark_left

CONFLICT, INVALID = "conflict", "invalid"
NO_CONSENT = "Record this end user's consent first: PUT /api/memory/end-users/{end_user_id}."
NAME_A_LEAN_AGENT = "Name a lean agent of this workspace by its public id."
LISTED_TWICE = "A member is listed twice."
# §5.2: letters of any alphabet (with the marks some scripts write letters with), digits, spaces, ``.``, ``'`` and
# ``-``; 1 to 40 characters; no space first or last; so no line break and no bracket. At least one letter or digit,
# and no default-ignorable code point (Unicode's Default_Ignorable_Code_Point: the Hangul fillers, the combining
# grapheme joiner, variation selectors and the rest), so no name made only of marks, punctuation or characters
# that show as nothing reads as blank. Read after NFC normalisation, so a name typed with combining accents passes
# as its composed form does. The pattern a product's server mirrors (Unicode property classes, as ICU, the
# ``regex`` package and JavaScript's ``u`` flag read them); ``checked_display_name`` reads the same rule by
# ``unicodedata.category`` and ``DEFAULT_IGNORABLE``.
DISPLAY_NAME_PATTERN = (r"^(?!.*\p{Default_Ignorable_Code_Point})(?=.*[\p{L}\p{N}])"
                        r"[\p{L}\p{M}\p{N}.'-](?:[\p{L}\p{M}\p{N} .'-]{0,"
                        + str(DISPLAY_NAME_MAX - 2) + r"}[\p{L}\p{M}\p{N}.'-])?$")
DISPLAY_NAME_RULE = (f"A display name is 1 to {DISPLAY_NAME_MAX} characters of letters, digits, spaces, '.', \"'\" "
                     "and '-', with at least one letter or digit, no space first or last, and no character that "
                     "shows as nothing.")
# The longest name a request may send, before NFC: a name typed decomposed (a letter and its combining marks as
# separate code points) is longer than the DISPLAY_NAME_MAX it counts once composed; this cap only keeps a body small.
DISPLAY_NAME_SENT_MAX = 4 * DISPLAY_NAME_MAX
NAME_CATEGORIES = ("L", "M", "N")  # letters, marks, numbers: the first letter of a Unicode general category
SEEN_CATEGORIES = ("L", "N")  # a name holds at least one of these: marks and punctuation alone are no name
NAME_PUNCTUATION = frozenset(".'-")
NAME_SPACE = " "
# Unicode's Default_Ignorable_Code_Point (DerivedCoreProperties.txt), as inclusive ranges. Most are format
# characters (category Cf), which no name holds anyway; the letters and marks among them (U+115F, U+1160, U+3164,
# U+FFA0, U+034F, U+17B4, U+17B5, the variation selectors) are why the list is read.
DEFAULT_IGNORABLE = (
    (0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C), (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F),
    (0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x206F), (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF),
)
NAME_LISTED_TWICE = "Two end users are given the same display name: each member of a room needs a name of their own."
NAME_TAKEN = "Another member of this room already has that display name: each member needs a name of their own."


class ProductRoomRefused(ValueError):
    """A change to a product room that may not be made: ``kind`` ``CONFLICT`` (an end user with no consent on
    record) or ``INVALID`` (anything else), with the sentence to answer."""

    def __init__(self, kind: str, said: str) -> None:
        super().__init__(said)
        self.kind = kind


@dataclass(frozen=True)
class EndUserJoin:
    """An end user to add: their consent record id, the id their product knows them by, the name given them."""

    record_id: uuid.UUID
    end_user_id: str
    display_name: str


@dataclass(frozen=True)
class AgentJoin:
    """A lean agent of the workspace to add, by its internal id."""

    agent_id: int


Join = Union[EndUserJoin, AgentJoin]


def checked_display_name(value: Any) -> str:
    """``value`` as a display name (NFC), or ``ValueError`` with ``DISPLAY_NAME_RULE``."""
    name = unicodedata.normalize("NFC", value) if isinstance(value, str) else ""
    fits = 0 < len(name) <= DISPLAY_NAME_MAX and name[0] != NAME_SPACE and name[-1] != NAME_SPACE
    seen = any(unicodedata.category(char)[0] in SEEN_CATEGORIES for char in name)
    if not (fits and seen and all(_name_char(char) for char in name)):
        raise ValueError(DISPLAY_NAME_RULE)
    return name


def _default_ignorable(char: str) -> bool:
    point = ord(char)
    return any(low <= point <= high for low, high in DEFAULT_IGNORABLE)


def _name_char(char: str) -> bool:
    if _default_ignorable(char):
        return False
    return (char == NAME_SPACE or char in NAME_PUNCTUATION
            or unicodedata.category(char)[0] in NAME_CATEGORIES)


def name_key(name: str) -> str:
    """How two display names are compared: after NFC normalisation and case folding (normalised again, as folding
    can leave a string that is not NFC). "Ana", "ANA" and "ana" are one name."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", name).casefold())


def _names_once(joins: Sequence["Join"]) -> None:
    """``INVALID`` when two end users of one request are given the same name (``name_key``)."""
    keys = [name_key(join.display_name) for join in joins if isinstance(join, EndUserJoin)]
    if len(keys) != len(set(keys)):
        raise ProductRoomRefused(INVALID, NAME_LISTED_TWICE)


def _name_free(db: Any, room: Any, name: str, record_id: Any) -> None:
    """``CONFLICT`` when another active end-user member of the room (not ``record_id``) holds ``name``
    (``name_key``). Read under the room's lock, so two changes cannot both take one name."""
    rows = db.query(ChatMember.end_user_record_id, ChatMember.display_name).filter(
        ChatMember.chat_id == room.id, ChatMember.left_at.is_(None), ChatMember.end_user_record_id.isnot(None)).all()
    wanted = name_key(name)
    if any(str(row.end_user_record_id) != str(record_id) and row.display_name and name_key(row.display_name) == wanted
           for row in rows):
        raise ProductRoomRefused(CONFLICT, NAME_TAKEN)


def _workspace(workspace_id: Any) -> uuid.UUID:
    return workspace_id if isinstance(workspace_id, uuid.UUID) else uuid.UUID(str(workspace_id))


def end_user_join(db: Any, workspace_id: Any, end_user_id: str, display_name: str) -> EndUserJoin:
    """The end user to add; ``CONFLICT`` when no consent of theirs is on record or their erase has started."""
    record = consent_record_id(db, _workspace(workspace_id), end_user_id)
    if record is None:
        raise ProductRoomRefused(CONFLICT, NO_CONSENT)
    return EndUserJoin(record_id=uuid.UUID(record), end_user_id=end_user_id, display_name=display_name)


def agent_join(db: Any, workspace_id: Any, public_id: Any) -> AgentJoin:
    """The agent ``public_id`` names, when it is a lean agent of the workspace able to answer in a room;
    ``INVALID`` otherwise (another workspace's, none, not lean, paused, a terminal session)."""
    from consumers.chatbot.lean_turn import is_lean

    agent = db.query(Agent).filter(Agent.public_id == public_id, Agent.workspace_id == _workspace(workspace_id)).first()
    if agent is None or not is_lean(agent):
        raise ProductRoomRefused(INVALID, NAME_A_LEAN_AGENT)
    try:
        check_agent(db, workspace_id, agent.id)
    except JoinRefused as refused:
        raise ProductRoomRefused(INVALID, str(refused)) from None
    return AgentJoin(agent_id=int(agent.id))


def _key_of(join: Join) -> tuple:
    return (MENTION_AGENT, join.agent_id) if isinstance(join, AgentJoin) else (MENTION_END_USER, join.record_id)


def _each_once(joins: Sequence[Join]) -> List[Join]:
    seen = set()
    for join in joins:
        if _key_of(join) in seen:
            raise ProductRoomRefused(INVALID, LISTED_TWICE)
        seen.add(_key_of(join))
    return list(joins)


def _within_limits(members: int, agents: int) -> None:
    try:
        check_limits(members, agents)
    except JoinRefused as refused:
        raise ProductRoomRefused(INVALID, str(refused)) from None


def _member_fields(join: Join) -> dict:
    if isinstance(join, AgentJoin):
        return {"agent_id": join.agent_id}
    return {"end_user_record_id": join.record_id, "display_name": join.display_name}


def _detail(join: Join) -> dict:
    """Who joined, for the audit row: ids only (never a display name)."""
    kind, ident = _key_of(join)
    return {"type": kind, "id": str(ident) if kind == MENTION_END_USER else ident, "role": MEMBER_ROLE_MEMBER}


def _added(db: Any, room: Any, join: Join) -> ChatMember:
    """``join``'s membership, in the caller's transaction. An end user's consent record is read again first,
    ``FOR SHARE`` (``record_held``), so an erase that began since ``end_user_join`` refuses the whole change (the
    transaction rolled back, a room being made included: ``CONFLICT``), and one that begins now waits for it."""
    if isinstance(join, EndUserJoin) and not record_held(db, join.record_id):
        db.rollback()
        raise ProductRoomRefused(CONFLICT, NO_CONSENT)
    try:
        return add_member(db, room, role=MEMBER_ROLE_MEMBER, **_member_fields(join))
    except MemberRefused as refused:
        db.rollback()
        raise ProductRoomRefused(INVALID, str(refused)) from None


def _changed(db: Any, room: Any, api_key_id: Any, action: str, details: dict) -> None:
    notify_room_event(db, workspace_id=room.workspace_id, chat_id=room.id)
    commit_key_audited(db, room, api_key_id=api_key_id, action=action, details=details)


def create_product_room(db: Any, *, workspace_id: Any, creator_id: int, api_key_id: Any, title: str,
                        joins: Sequence[Join]) -> Chat:
    """A new product room in the key's workspace with its first members; committed with its audit row.
    ``ProductRoomRefused`` (nothing written) when a member is listed twice or the room would be past a limit."""
    firsts = _each_once(joins)
    _names_once(firsts)
    _within_limits(len(firsts), sum(1 for join in firsts if isinstance(join, AgentJoin)))
    room = Chat(user_id=creator_id, workspace_id=_workspace(workspace_id), title=title, kind=CHAT_KIND_ROOM,
                room_kind=ROOM_KIND_PRODUCT)
    db.add(room)
    db.flush()
    for join in firsts:
        _added(db, room, join)
    _changed(db, room, api_key_id, ROOM_CREATED,
             {"roomKind": ROOM_KIND_PRODUCT, "members": [_detail(join) for join in firsts]})
    return room


def _lock(db: Any, room: Any) -> None:
    """The room's row held until the transaction ends: its member changes are made one at a time (as
    ``services.rooms.manage`` and erasure take it)."""
    db.query(Chat.id).filter(Chat.id == room.id).with_for_update().first()


def _active_counts(db: Any, room: Any) -> tuple:
    rows = db.query(ChatMember.agent_id).filter(ChatMember.chat_id == room.id, ChatMember.left_at.is_(None)).all()
    return len(rows), sum(1 for row in rows if row.agent_id is not None)


def add_product_member(db: Any, room: Any, *, api_key_id: Any, join: Join) -> ChatMember:
    """``join`` added to the product room; committed. ``ProductRoomRefused`` (nothing written) past a limit, for a
    member already active (``members.ALREADY_A_MEMBER``), or for an end user whose display name another active
    member holds (``NAME_TAKEN``)."""
    _lock(db, room)
    if isinstance(join, EndUserJoin):
        _name_free(db, room, join.display_name, join.record_id)
    members, agents = _active_counts(db, room)
    _within_limits(members + 1, agents + (1 if isinstance(join, AgentJoin) else 0))
    row = _added(db, room, join)
    _changed(db, room, api_key_id, ROOM_MEMBER_ADDED, {"member": _detail(join)})
    return row


def remove_product_member(db: Any, room: Any, *, api_key_id: Any, agent_id: Optional[int] = None,
                          record_id: Optional[uuid.UUID] = None) -> Optional[ChatMember]:
    """The agent's or end user's membership ended; committed. An end user's display name goes with it. None
    (nothing written) when they are not an active member."""
    _lock(db, room)
    row = mark_left(db, room.id, agent_id=agent_id, end_user_record_id=record_id)
    if row is None:
        db.rollback()
        return None
    row.display_name = None  # §5.2: the name lives on the membership and goes when it goes
    db.flush()
    detail = {"type": MENTION_AGENT, "id": agent_id} if agent_id is not None else {
        "type": MENTION_END_USER, "id": str(record_id)}
    _changed(db, room, api_key_id, ROOM_MEMBER_REMOVED, {"member": detail})
    return row


def rename_end_user(db: Any, room: Any, *, api_key_id: Any, record_id: uuid.UUID,
                    display_name: str) -> Optional[ChatMember]:
    """The end user's display name in the room changed; committed. None when they are not an active member;
    ``ProductRoomRefused`` (``NAME_TAKEN``, nothing written) when another active member holds the name."""
    _lock(db, room)
    row = end_user_membership(db, room.id, record_id)
    if row is None:
        db.rollback()
        return None
    try:
        _name_free(db, room, display_name, record_id)
    except ProductRoomRefused:
        db.rollback()
        raise
    row.display_name = display_name
    db.flush()
    _changed(db, room, api_key_id, ROOM_RENAMED, {"member": {"type": MENTION_END_USER, "id": str(record_id)}})
    return row


def delete_product_room(db: Any, room: Any, *, api_key_id: Any) -> None:
    """The product room deleted, with its messages and memberships, as a person's room is
    (``services.rooms.manage.delete_room``), its audit row naming the key."""
    from services.rooms.manage import delete_room

    delete_room(db, room, actor_id=None, api_key_id=api_key_id)


__all__ = ["AgentJoin", "CONFLICT", "DEFAULT_IGNORABLE", "DISPLAY_NAME_PATTERN", "DISPLAY_NAME_RULE",
           "DISPLAY_NAME_SENT_MAX", "EndUserJoin",
           "INVALID", "LISTED_TWICE", "NAME_A_LEAN_AGENT", "NAME_LISTED_TWICE", "NAME_TAKEN", "NO_CONSENT",
           "ProductRoomRefused", "add_product_member", "agent_join", "checked_display_name", "create_product_room",
           "delete_product_room", "end_user_join", "name_key", "remove_product_member", "rename_end_user"]
