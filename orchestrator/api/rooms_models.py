"""The request bodies of ``/api/rooms`` (PRD-289 Wave 1, US-103). What the routes answer is
``services.rooms.views``.

* ``CreateRoomRequest``: ``{title, roomKind, members}``. ``roomKind`` (``room_kind`` is accepted too) is
  ``channel`` (the default) or ``standup``; ``members`` is the first members besides the maker, each
  ``{type: "user" | "agent", id, role?}``.
* ``AddMemberRequest``: one ``{type, id, role?}``. ``role`` is ``owner``, ``member`` (the default) or
  ``viewer`` for a person; an agent is always ``member``.
* ``RenameRoomRequest``: ``{title}``.

A title is trimmed, and is 1 to 255 characters (``chats.title``).
"""
from __future__ import annotations

from typing import List, Literal

from pydantic import AliasChoices, BaseModel, Field, field_validator

from core.models.rooms import CORE_ROOM_KINDS, MEMBER_ROLE_MEMBER, ROOM_KIND_CHANNEL

TITLE_MAX = 255  # chats.title
MEMBERS_IN_ONE_REQUEST_MAX = 200
EMPTY_TITLE = "A room needs a title."
UNKNOWN_ROOM_KIND = "A room's kind is one of: " + ", ".join(CORE_ROOM_KINDS) + "."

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


__all__ = [
    "AddMemberRequest",
    "CreateRoomRequest",
    "EMPTY_TITLE",
    "MemberRef",
    "MemberType",
    "NewMemberRequest",
    "RenameRoomRequest",
    "TITLE_MAX",
]
