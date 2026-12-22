"""The request bodies of ``/api/rooms`` (PRD-289 Wave 1, US-103, US-104). What the routes answer is
``services.rooms.views``.

* ``CreateRoomRequest``: ``{title, roomKind, members}``. ``roomKind`` (``room_kind`` is accepted too) is
  ``channel`` (the default), ``standup``, or a module's kind ``<module id>/<name>`` (PRD-290 §5.4: its grammar is
  checked here; whether that module is on, and has the kind, is ``services.rooms.kinds``'); ``members`` is the
  first members besides the maker, each ``{type: "user" | "agent", id, role?}``.
* ``AddMemberRequest``: one ``{type, id, role?}``. ``role`` is ``owner``, ``member`` (the default) or
  ``viewer`` for a person; an agent is always ``member``.
* ``RenameRoomRequest``: ``{title}``.
* ``PostMessageRequest``: ``{parts | content, mentions?, replyTo?}``. A ``content``-only message is one
  text part, as chat's is. ``mentions`` is ``[{type: "user" | "agent", id}]``; ``replyTo`` a message of
  the same room.
* ``CancelTurnRequest``: ``{messageId}``, the person's message whose post Stop stops.

A person's or an agent's id is a positive integer of at most ``ID_MAX`` (an ``integer`` column).

**A room message is text only (Wave 1).** In a personal chat only the poster reads a message's parts; in
a room every member does. So a part is ``{type: "text", text}`` and nothing else (``RoomTextPart``): no
``url``, ``attachment_id``, ``mediaType`` or ``filename`` from a client reaches a room, any other field or
type is refused, each part's text is non-blank and at most ``PART_TEXT_MAX`` characters, a message holds
at most ``PARTS_IN_ONE_MESSAGE_MAX`` parts and ``MESSAGE_TEXT_MAX`` characters in all, and the body takes
no field it does not name. Every refusal is a 422. What a stored row's parts hold is shown unchanged
(``services.rooms.views``): a background post may carry server-made parts, an erased message a
``removed`` part.

A title is trimmed, and is 1 to 255 characters (``chats.title``).
"""
from __future__ import annotations

from typing import List, Literal, Optional
from uuid import UUID

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from core.models.rooms import CORE_ROOM_KINDS, MEMBER_ROLE_MEMBER, ROOM_KIND_CHANNEL
from services.module_host.room_kinds import split_kind

TITLE_MAX = 255  # chats.title
ID_MAX = 2**31 - 1  # users.id, agents.id: integer columns
MEMBERS_IN_ONE_REQUEST_MAX = 200
MENTIONS_IN_ONE_MESSAGE_MAX = 50
PARTS_IN_ONE_MESSAGE_MAX = 20
MESSAGE_TEXT_MAX = 20000  # the whole message, every part's text together
PART_TEXT_MAX = MESSAGE_TEXT_MAX  # one part may hold the whole message
TEXT_PART = "text"
EMPTY_TITLE = "A room needs a title."
UNKNOWN_ROOM_KIND = ("A room's kind is one of: " + ", ".join(CORE_ROOM_KINDS)
                     + ", or the kind of a module that is on, written <module id>/<name>.")
EMPTY_MESSAGE = "A message needs some text."
EMPTY_PART = "Each part of a message needs some text."
LONG_MESSAGE = f"A message is at most {MESSAGE_TEXT_MAX} characters."
PARTS_OR_CONTENT = "Send the message as parts or as content, not both."

MemberType = Literal["user", "agent"]


def _title(value: str) -> str:
    title = value.strip()
    if not title:
        raise ValueError(EMPTY_TITLE)
    return title


class MemberRef(BaseModel):
    """A person (``user``, their ``users.id``) or an agent (``agent``, its ``agents.id``)."""

    type: MemberType
    id: int = Field(..., gt=0, le=ID_MAX)


class NewMemberRequest(MemberRef):
    """A member to add, in a room role."""

    model_config = ConfigDict(extra="forbid")

    role: str = MEMBER_ROLE_MEMBER


def _check_positive_ids(values: Optional[List[int]]) -> Optional[List[int]]:
    if values is None:
        return None
    for value in values:
        if isinstance(value, bool) or value <= 0 or value > ID_MAX:
            raise ValueError(f"Each agent id must be between 1 and {ID_MAX}.")
    return values


class CreateRoomRequest(BaseModel):
    """``POST /api/rooms``."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., max_length=TITLE_MAX)
    room_kind: str = Field(ROOM_KIND_CHANNEL, validation_alias=AliasChoices("roomKind", "room_kind"))
    members: List[NewMemberRequest] = Field(default_factory=list, max_length=MEMBERS_IN_ONE_REQUEST_MAX)
    agent_ids: Optional[List[int]] = Field(
        None, validation_alias=AliasChoices("agentIds", "agent_ids"), max_length=MEMBERS_IN_ONE_REQUEST_MAX
    )
    include_auto: Optional[bool] = Field(None, validation_alias=AliasChoices("includeAuto", "include_auto"))

    @field_validator("title")
    @classmethod
    def _trimmed(cls, value: str) -> str:
        return _title(value)

    @field_validator("room_kind")
    @classmethod
    def _known_kind(cls, value: str) -> str:
        if value not in CORE_ROOM_KINDS and split_kind(value) is None:
            raise ValueError(UNKNOWN_ROOM_KIND)
        return value

    @field_validator("agent_ids")
    @classmethod
    def _valid_agent_ids(cls, value: Optional[List[int]]) -> Optional[List[int]]:
        return _check_positive_ids(value)


class SetRoomKindCrewRequest(BaseModel):
    """``PUT /api/rooms/kinds/{module_id}/{kind_name}/crew`` (PRD-297 Wave 3, US-301)."""

    model_config = ConfigDict(extra="forbid")

    agent_ids: List[int] = Field(
        default_factory=list, validation_alias=AliasChoices("agentIds", "agent_ids"), max_length=MEMBERS_IN_ONE_REQUEST_MAX
    )
    include_auto: bool = Field(True, validation_alias=AliasChoices("includeAuto", "include_auto"))
    revoke_module_agent_ids: List[int] = Field(
        default_factory=list,
        validation_alias=AliasChoices("revokeModuleAgentIds", "revoke_module_agent_ids"),
        max_length=MEMBERS_IN_ONE_REQUEST_MAX,
    )

    @field_validator("agent_ids", "revoke_module_agent_ids")
    @classmethod
    def _valid_ids(cls, value: List[int]) -> List[int]:
        return _check_positive_ids(value) or []


class AddMemberRequest(NewMemberRequest):
    """``POST /api/rooms/{room_id}/members``."""


class RenameRoomRequest(BaseModel):
    """``PATCH /api/rooms/{room_id}``."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., max_length=TITLE_MAX)

    @field_validator("title")
    @classmethod
    def _trimmed(cls, value: str) -> str:
        return _title(value)


class RoomTextPart(BaseModel):
    """One part of a room message: text, and nothing else."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["text"]
    text: str = Field(..., max_length=PART_TEXT_MAX)

    @field_validator("text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(EMPTY_PART)
        return value


class PostMessageRequest(BaseModel):
    """``POST /api/rooms/{room_id}/messages``: text parts, or ``content``, and mentions as data."""

    model_config = ConfigDict(extra="forbid")

    parts: Optional[List[RoomTextPart]] = Field(None, max_length=PARTS_IN_ONE_MESSAGE_MAX)
    content: Optional[str] = Field(None, max_length=MESSAGE_TEXT_MAX)
    mentions: List[MemberRef] = Field(default_factory=list, max_length=MENTIONS_IN_ONE_MESSAGE_MAX)
    replyTo: Optional[UUID] = None

    def _texts(self) -> List[str]:
        if self.parts:
            return [part.text for part in self.parts]
        return [self.content] if self.content else []

    def _may_be_wordless(self) -> bool:
        """Whether the message may have no text: never for a person's (PRD-310: a product's post with a picture)."""
        return False

    @model_validator(mode="after")
    def _bounded_text(self) -> "PostMessageRequest":
        if self.parts and self.content is not None:
            raise ValueError(PARTS_OR_CONTENT)
        texts = self._texts()
        if not any(text.strip() for text in texts) and not self._may_be_wordless():
            raise ValueError(EMPTY_MESSAGE)
        if sum(len(text) for text in texts) > MESSAGE_TEXT_MAX:
            raise ValueError(LONG_MESSAGE)
        return self

    def message_parts(self) -> List[dict]:
        """The message's parts as saved: one ``{type: "text", text}`` for each part, or for ``content``.
        Built here, so nothing else a client sends reaches them."""
        return [{"type": TEXT_PART, "text": text} for text in self._texts()]

    def mention_list(self) -> List[dict]:
        """The mentions as ``[{type, id}]``, in the order given."""
        return [{"type": mention.type, "id": mention.id} for mention in self.mentions]


class CancelTurnRequest(BaseModel):
    """``POST /api/rooms/{room_id}/cancel``: the person's message whose post's turns stop."""

    model_config = ConfigDict(extra="forbid")

    messageId: UUID


__all__ = [
    "AddMemberRequest",
    "CancelTurnRequest",
    "CreateRoomRequest",
    "EMPTY_MESSAGE",
    "EMPTY_PART",
    "LONG_MESSAGE",
    "MESSAGE_TEXT_MAX",
    "PARTS_IN_ONE_MESSAGE_MAX",
    "PARTS_OR_CONTENT",
    "EMPTY_TITLE",
    "ID_MAX",
    "MemberRef",
    "MemberType",
    "NewMemberRequest",
    "PostMessageRequest",
    "RenameRoomRequest",
    "RoomTextPart",
    "SetRoomKindCrewRequest",
    "TITLE_MAX",
]
