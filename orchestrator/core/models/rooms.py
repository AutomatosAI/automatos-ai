"""Rooms: a chat with members, who are people and agents (PRD-289 Wave 1, §5.1, US-101).

A room reuses ``chats`` and ``messages`` (D1). What this module adds to the schema:

* ``chats.kind`` gains ``room`` (``CHAT_KINDS``); every new rule is conditional on it.
* ``chats.room_kind`` (:class:`RoomChatColumns`): ``channel`` or ``standup`` in core. A module may add
  a kind of its own, named from its module id (PRD-288, D3), so the database holds no list of values;
  code checks a kind (``services.rooms``). A check keeps it NULL on every chat that is not a room,
  and set on every room (``ROOM_KIND_CHECK``).
* ``chat_members`` (:class:`ChatMember`): one row per membership of a person, an agent or (PRD-303) a
  product's end user, with the member's role in the room, who added them, when, and when they left. At
  most one ACTIVE row (``left_at IS NULL``) per person, per agent and per end user, in a room. An end
  user's row names their consent record (``end_users.id``) and holds the display name the product gave
  them in that room, and nowhere else.
* On ``messages`` (:class:`RoomMessageColumns`): ``author_user_id``, ``author_agent_id`` or (PRD-303)
  ``author_end_user_record_id`` (who wrote it), ``mentions`` (the server-checked list, each
  ``{"type": "agent" | "user", "id": <int>}`` or ``{"type": "end_user", "id": "<end_users.id>"}``) and
  ``reply_to_message_id`` (the message a room reply answers). All NULL on every personal-chat row:
  there the author of a person's message is the chat's owner.

``chats.user_id`` stays required: on a room it holds the person who created it, and access to a room
is never decided by it (``services.rooms.access``). ``core.models.core`` is over the file-size limit,
so ``Chat`` and ``Message`` take their new columns and rules from the mixins and factories here, as
``User`` takes ``system_role`` from ``core.models.user_identities``.

The Alembic revisions ``prd289_w1_rooms_20261202`` and ``prd303_end_users_in_rooms_20261213`` declare the
same names.
"""
from __future__ import annotations

from uuid import uuid4

from sqlalchemy import Boolean, CheckConstraint, Column, DateTime, ForeignKey, Index, Integer, String, UniqueConstraint, func, text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import declared_attr

from core.database.base import Base

# chats.kind
CHAT_KIND_USER = "user"
CHAT_KIND_AUTO = "auto"
CHAT_KIND_ROOM = "room"
CHAT_KINDS = (CHAT_KIND_USER, CHAT_KIND_AUTO, CHAT_KIND_ROOM)
CHAT_KIND_CHECK_NAME = "check_chat_kind"
CHAT_KIND_CHECK = "kind IN (" + ", ".join(f"'{kind}'" for kind in CHAT_KINDS) + ")"

# chats.room_kind: core's kinds. A module's own kind is named from its module id (PRD-288).
ROOM_KIND_CHANNEL = "channel"
ROOM_KIND_STANDUP = "standup"
CORE_ROOM_KINDS = (ROOM_KIND_CHANNEL, ROOM_KIND_STANDUP)
# PRD-303: a product's room, made only through ``/api/product-rooms``. Not a kind a person may make
# (``CORE_ROOM_KINDS``), and no room of the people routes (``services.rooms.access``).
ROOM_KIND_PRODUCT = "product"
ROOM_KIND_MAX = 64
ROOM_KIND_CHECK_NAME = "ck_chats_room_kind"
ROOM_KIND_CHECK = f"(kind = '{CHAT_KIND_ROOM}') = (room_kind IS NOT NULL)"

# chat_members.role
MEMBER_ROLE_OWNER = "owner"
MEMBER_ROLE_MEMBER = "member"
MEMBER_ROLE_VIEWER = "viewer"
MEMBER_ROLES = (MEMBER_ROLE_OWNER, MEMBER_ROLE_MEMBER, MEMBER_ROLE_VIEWER)
MEMBER_ROLE_MAX = 16
MEMBER_ROLE_CHECK_NAME = "ck_chat_members_role"
MEMBER_ROLE_CHECK = "role IN (" + ", ".join(f"'{role}'" for role in MEMBER_ROLES) + ")"
ONE_MEMBER_CHECK_NAME = "ck_chat_members_one_member"
# Exactly one of a person, an agent and (PRD-303) an end user.
ONE_MEMBER_CHECK = "num_nonnulls(user_id, agent_id, end_user_record_id) = 1"
DISPLAY_NAME_MAX = 40

ACTIVE = "left_at IS NULL"
ACTIVE_PERSON_INDEX = "uq_chat_members_active_person"
ACTIVE_AGENT_INDEX = "uq_chat_members_active_agent"
ROOM_MEMBERS_INDEX = "ix_chat_members_chat"
PERSONS_ROOMS_INDEX = "ix_chat_members_person_rooms"
# A person's, and an agent's, every row (left ones too): their delete cascades by these.
MEMBER_USER_INDEX = "ix_chat_members_user"
MEMBER_AGENT_INDEX = "ix_chat_members_agent"
# PRD-303: an end user's active membership (one per room), and their every row (their erase reads it).
ACTIVE_END_USER_INDEX = "uq_chat_members_active_end_user"
MEMBER_END_USER_INDEX = "ix_chat_members_end_user"
MEMBER_END_USER_FK = "fk_chat_members_end_user"

# messages: a mention's two kinds, the foreign keys' names (the migration adds them by name) and the
# index ON DELETE SET NULL of a replied-to message reads (deleting a chat deletes every message in it).
MENTION_AGENT = "agent"
MENTION_USER = "user"
MENTION_END_USER = "end_user"  # PRD-303: its id is the end user's consent record id (``end_users.id``), a string
MENTION_TYPES = (MENTION_AGENT, MENTION_USER, MENTION_END_USER)
AUTHOR_USER_FK = "fk_messages_author_user"
AUTHOR_AGENT_FK = "fk_messages_author_agent"
REPLY_TO_FK = "fk_messages_reply_to"
REPLY_TO_INDEX = "ix_messages_reply_to"
# The ON DELETE SET NULL of a deleted person or agent reads these; erasure's ``mentions @> ...`` the GIN.
AUTHOR_USER_INDEX = "ix_messages_author_user"
AUTHOR_AGENT_INDEX = "ix_messages_author_agent"
AUTHOR_END_USER_FK = "fk_messages_author_end_user"
AUTHOR_END_USER_INDEX = "ix_messages_author_end_user"
MENTIONS_INDEX = "ix_messages_mentions"


class RoomChatColumns:
    """Declarative mixin: the kind of room a ``chats`` row is; NULL unless it is a room."""

    room_kind = Column(String(ROOM_KIND_MAX), nullable=True)


def room_chat_table_args() -> tuple:
    """``chats``' rules for rooms, made fresh for the table: the kinds, and ``room_kind`` on rooms only."""
    return (
        CheckConstraint(CHAT_KIND_CHECK, name=CHAT_KIND_CHECK_NAME),
        CheckConstraint(ROOM_KIND_CHECK, name=ROOM_KIND_CHECK_NAME),
    )


class RoomMessageColumns:
    """Declarative mixin: a room message's author, mentions and the message it answers; NULL elsewhere."""

    mentions = Column(JSONB, nullable=True)

    @declared_attr
    def author_user_id(cls):
        """The person who wrote it. Erasing the person keeps the message (their erasure decides its text)."""
        return Column(Integer, ForeignKey("users.id", ondelete="SET NULL", name=AUTHOR_USER_FK), nullable=True)

    @declared_attr
    def author_agent_id(cls):
        """The agent that wrote it. Deleting the agent keeps the message."""
        return Column(Integer, ForeignKey("agents.id", ondelete="SET NULL", name=AUTHOR_AGENT_FK), nullable=True)

    @declared_attr
    def author_end_user_record_id(cls):
        """The product's end user who wrote it (PRD-303), by their consent record. Their erase removes its
        words first; the record going sets it NULL."""
        return Column(UUID(as_uuid=True), ForeignKey("end_users.id", ondelete="SET NULL", name=AUTHOR_END_USER_FK),
                      nullable=True)

    @declared_attr
    def reply_to_message_id(cls):
        """The message a room reply answers (PRD-289 §5.3)."""
        return Column(UUID(as_uuid=True), ForeignKey("messages.id", ondelete="SET NULL", name=REPLY_TO_FK),
                      nullable=True)


def room_message_table_args() -> tuple:
    """``messages``' indexes for rooms, made fresh for the table; each partial, where its column is set."""
    return (
        Index(REPLY_TO_INDEX, "reply_to_message_id", postgresql_where=text("reply_to_message_id IS NOT NULL")),
        Index(AUTHOR_USER_INDEX, "author_user_id", postgresql_where=text("author_user_id IS NOT NULL")),
        Index(AUTHOR_AGENT_INDEX, "author_agent_id", postgresql_where=text("author_agent_id IS NOT NULL")),
        Index(AUTHOR_END_USER_INDEX, "author_end_user_record_id",
              postgresql_where=text("author_end_user_record_id IS NOT NULL")),
        Index(MENTIONS_INDEX, "mentions", postgresql_using="gin", postgresql_ops={"mentions": "jsonb_path_ops"},
              postgresql_where=text("mentions IS NOT NULL")),
    )


class ChatMember(Base):
    """One membership of a person, an agent or a product's end user in a room. ``left_at`` is NULL while it is
    active."""

    __tablename__ = "chat_members"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    chat_id = Column(UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False)
    workspace_id = Column(UUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True)
    agent_id = Column(Integer, ForeignKey("agents.id", ondelete="CASCADE"), nullable=True)
    # PRD-303: a product's end user, by their consent record; the record going takes the membership with it.
    end_user_record_id = Column(UUID(as_uuid=True),
                                ForeignKey("end_users.id", ondelete="CASCADE", name=MEMBER_END_USER_FK), nullable=True)
    # PRD-303 (D3): the name the product gave an end user in this room; NULL on every other membership.
    display_name = Column(String(DISPLAY_NAME_MAX), nullable=True)
    role = Column(String(MEMBER_ROLE_MAX), nullable=False, default=MEMBER_ROLE_MEMBER,
                  server_default=text(f"'{MEMBER_ROLE_MEMBER}'"))
    added_by_user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    # clock_timestamp(), not now(): members added in one transaction keep the order they were added in.
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.clock_timestamp())
    left_at = Column(DateTime(timezone=True), nullable=True)
    # PRD-289 Wave 4 (D12): the member muted the room, so a mention of them sends no push. A membership
    # added again is a new row, so it starts unmuted.
    muted = Column(Boolean, nullable=False, default=False, server_default=text("false"))
    # Issue #1806: per-member read watermark; NULL until the member marks the room read (unread counts
    # fall back to created_at when NULL).
    last_read_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        CheckConstraint(ONE_MEMBER_CHECK, name=ONE_MEMBER_CHECK_NAME),
        CheckConstraint(MEMBER_ROLE_CHECK, name=MEMBER_ROLE_CHECK_NAME),
        Index(ACTIVE_PERSON_INDEX, "chat_id", "user_id", unique=True,
              postgresql_where=text(f"{ACTIVE} AND user_id IS NOT NULL")),
        Index(ACTIVE_AGENT_INDEX, "chat_id", "agent_id", unique=True,
              postgresql_where=text(f"{ACTIVE} AND agent_id IS NOT NULL")),
        Index(ROOM_MEMBERS_INDEX, "chat_id"),
        # The rooms this person is an active member of in this workspace.
        Index(PERSONS_ROOMS_INDEX, "workspace_id", "user_id",
              postgresql_where=text(f"{ACTIVE} AND user_id IS NOT NULL")),
        Index(MEMBER_USER_INDEX, "user_id", postgresql_where=text("user_id IS NOT NULL")),
        Index(MEMBER_AGENT_INDEX, "agent_id", postgresql_where=text("agent_id IS NOT NULL")),
        Index(ACTIVE_END_USER_INDEX, "chat_id", "end_user_record_id", unique=True,
              postgresql_where=text(f"{ACTIVE} AND end_user_record_id IS NOT NULL")),
        Index(MEMBER_END_USER_INDEX, "end_user_record_id", postgresql_where=text("end_user_record_id IS NOT NULL")),
        {"extend_existing": True},
    )


# workspace_room_kind_crews (PRD-297 Wave 3, §5.6, US-301)
CREW_WORKSPACE_KIND_UQ = "uq_workspace_room_kind_crews_ws_kind"
CREW_WORKSPACE_INDEX = "ix_workspace_room_kind_crews_workspace"


class WorkspaceRoomKindCrew(Base):
    """A workspace's chosen crew for one module room kind (PRD-297 §5.6, US-301).

    One row per ``(workspace_id, room_kind)``. When absent, a new room of the kind gets the module's suggested crew.
    ``suggested_agents`` and ``suggested_auto`` snapshot what the module suggested when the workspace saved its crew,
    so a newer package can flag that the suggestion changed without overwriting the workspace's choice.
    """

    __tablename__ = "workspace_room_kind_crews"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(UUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    room_kind = Column(String(ROOM_KIND_MAX), nullable=False)
    agent_ids = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    include_auto = Column(Boolean, nullable=False, default=True, server_default=text("true"))
    suggested_agents = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    suggested_auto = Column(Boolean, nullable=True)
    updated_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    __table_args__ = (
        UniqueConstraint("workspace_id", "room_kind", name=CREW_WORKSPACE_KIND_UQ),
        Index(CREW_WORKSPACE_INDEX, "workspace_id"),
        {"extend_existing": True},
    )


__all__ = [
    "ACTIVE_AGENT_INDEX",
    "ACTIVE_END_USER_INDEX",
    "ACTIVE_PERSON_INDEX",
    "AUTHOR_AGENT_FK",
    "AUTHOR_AGENT_INDEX",
    "AUTHOR_END_USER_FK",
    "AUTHOR_END_USER_INDEX",
    "AUTHOR_USER_FK",
    "AUTHOR_USER_INDEX",
    "CHAT_KINDS",
    "CHAT_KIND_AUTO",
    "CHAT_KIND_CHECK",
    "CHAT_KIND_CHECK_NAME",
    "CHAT_KIND_ROOM",
    "CHAT_KIND_USER",
    "CORE_ROOM_KINDS",
    "CREW_WORKSPACE_INDEX",
    "CREW_WORKSPACE_KIND_UQ",
    "ChatMember",
    "DISPLAY_NAME_MAX",
    "MEMBER_AGENT_INDEX",
    "MEMBER_END_USER_FK",
    "MEMBER_END_USER_INDEX",
    "MEMBER_ROLES",
    "MEMBER_ROLE_MEMBER",
    "MEMBER_ROLE_OWNER",
    "MEMBER_ROLE_VIEWER",
    "MEMBER_USER_INDEX",
    "MENTIONS_INDEX",
    "MENTION_AGENT",
    "MENTION_END_USER",
    "MENTION_TYPES",
    "MENTION_USER",
    "PERSONS_ROOMS_INDEX",
    "REPLY_TO_FK",
    "REPLY_TO_INDEX",
    "ROOM_KIND_CHANNEL",
    "ROOM_KIND_CHECK",
    "ROOM_KIND_CHECK_NAME",
    "ROOM_KIND_MAX",
    "ROOM_KIND_PRODUCT",
    "ROOM_KIND_STANDUP",
    "ROOM_MEMBERS_INDEX",
    "RoomChatColumns",
    "RoomMessageColumns",
    "WorkspaceRoomKindCrew",
    "room_chat_table_args",
    "room_message_table_args",
]
