"""The request bodies of ``/api/rooms`` (PRD-289 Wave 1, US-103, US-104). What the routes answer is
``services.rooms.views``.

* ``CreateRoomRequest``: ``{title, roomKind, members}``. ``roomKind`` (``room_kind`` is accepted too) is
  ``channel`` (the default) or ``standup``; ``members`` is the first members besides the maker, each
  ``{type: "user" | "agent", id, role?}``.
* ``AddMemberRequest``: one ``{type, id, role?}``. ``role`` is ``owner``, ``member`` (the default) or
  ``viewer`` for a person; an agent is always ``member``.
* ``RenameRoomRequest``: ``{title}``.
* ``PostMessageRequest``: ``{parts | content, mentions?, replyTo?}``. A ``content``-only message is one
  text part, as chat's is; a message needs some text, at most ``MESSAGE_TEXT_MAX`` characters.
  ``mentions`` is ``[{type: "user" | "agent", id}]``; ``replyTo`` a message of the same room.

A title is trimmed, and is 1 to 255 characters (``chats.title``).
"""
from __future__ import annotations

from typing import List, Literal, Optional
from uuid import UUID

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator

from api.chat_models import MessagePart
from core.models.rooms import CORE_ROOM_KINDS, MEMBER_ROLE_MEMBER, ROOM_KIND_CHANNEL

TITLE_MAX = 255  # chats.title
MEMBERS_IN_ONE_REQUEST_MAX = 200
MENTIONS_IN_ONE_MESSAGE_MAX = 50
PARTS_IN_ONE_MESSAGE_MAX = 50
MESSAGE_TEXT_MAX = 20000
EMPTY_TITLE = "A room needs a title."
UNKNOWN_ROOM_KIND = "A room's kind is one of: " + ", ".join(CORE_ROOM_KINDS) + "."
EMPTY_MESSAGE = "A message needs some text."
LONG_MESSAGE = f"A message is at most {MESSAGE_TEXT_MAX} characters."

MemberType = Literal["user", "agent"]


def _title(value: str) -> str:
    title = value.strip()
    if not title:
        raise ValueError(EMPTY_TITLE)
    return title


class MemberRef(BaseModel):
    """A person (``user``, their ``users.id``) or an agent (``agent``, its ``agents.id``)."""

    type: MemberType
    id: int = Field(..., gt=0)


class NewMemberRequest(MemberRef):
    """A member to add, in a room role."""

    role: str = MEMBER_ROLE_MEMBER


class CreateRoomRequest(BaseModel):
    """``POST /api/rooms``."""

    title: str = Field(..., max_length=TITLE_MAX)
    room_kind: str = Field(ROOM_KIND_CHANNEL, validation_alias=AliasChoices("roomKind", "room_kind"))
    members: List[NewMemberRequest] = Field(default_factory=list, max_length=MEMBERS_IN_ONE_REQUEST_MAX)

    @field_validator("title")
    @classmethod
    def _trimmed(cls, value: str) -> str:
        return _title(value)

    @field_validator("room_kind")
    @classmethod
    def _known_kind(cls, value: str) -> str:
        if value not in CORE_ROOM_KINDS:
            raise ValueError(UNKNOWN_ROOM_KIND)
        return value


class AddMemberRequest(NewMemberRequest):
    """``POST /api/rooms/{room_id}/members``."""


class RenameRoomRequest(BaseModel):
    """``PATCH /api/rooms/{room_id}``."""

    title: str = Field(..., max_length=TITLE_MAX)

    @field_validator("title")
    @classmethod
    def _trimmed(cls, value: str) -> str:
        return _title(value)


class PostMessageRequest(BaseModel):
    """``POST /api/rooms/{room_id}/messages``."""

    parts: Optional[List[MessagePart]] = Field(None, max_length=PARTS_IN_ONE_MESSAGE_MAX)
    content: Optional[str] = None
    mentions: List[MemberRef] = Field(default_factory=list, max_length=MENTIONS_IN_ONE_MESSAGE_MAX)
    replyTo: Optional[UUID] = None

    def _parts(self) -> List[MessagePart]:
        if self.parts:
            return list(self.parts)
        return [MessagePart(type="text", text=self.content)] if self.content else []

    @model_validator(mode="after")
    def _has_text(self) -> "PostMessageRequest":
        texts = [part.text for part in self._parts() if isinstance(part.text, str)]
        if not any(text.strip() for text in texts):
            raise ValueError(EMPTY_MESSAGE)
        if sum(len(text) for text in texts) > MESSAGE_TEXT_MAX:
            raise ValueError(LONG_MESSAGE)
        return self

    def message_parts(self) -> List[dict]:
        """The message's parts as saved: ``parts``, or one text part for ``content``."""
        return [part.model_dump(exclude_none=True) for part in self._parts()]

    def mention_list(self) -> List[dict]:
        """The mentions as ``[{type, id}]``, in the order given."""
        return [{"type": mention.type, "id": mention.id} for mention in self.mentions]


__all__ = [
    "AddMemberRequest",
    "CreateRoomRequest",
    "EMPTY_MESSAGE",
    "EMPTY_TITLE",
    "MemberRef",
    "MemberType",
    "NewMemberRequest",
    "PostMessageRequest",
    "RenameRoomRequest",
    "TITLE_MAX",
]
