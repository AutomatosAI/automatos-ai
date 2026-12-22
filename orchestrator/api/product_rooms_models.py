"""The request bodies of ``/api/product-rooms`` (PRD-303 §5.3, §5.4). What the routes answer is
``services.rooms.product_views``.

From a key, a member is named as its product knows it: an end user by their end-user id (``END_USER_ID_PATTERN``,
the id a keyed turn's ``endUserId`` takes), an agent by its public id (a UUID). An internal number is never taken.

* ``CreateProductRoomRequest``: ``{title, members}``; ``members`` its first members, each ``ProductMember``.
* ``ProductMember``: ``{type: "end_user", id, name}`` (``name`` the display name, ``checked_display_name``) or
  ``{type: "agent", id}``.
* ``RenameMemberRequest``: ``{endUserId, name}``, an end user's display name in the room.
* ``ProductPostRequest``: a person's post's body (text parts or ``content``, ``replyTo``, today's limits), with
  ``endUserId`` (who wrote it), ``mentions`` as ``[{type: "agent" | "end_user", id}]`` and an optional
  ``appContext`` (a string or a JSON value, up to ``APP_CONTEXT_MAX_CHARS`` once rendered).
* ``ProductPostRequest.picture`` (PRD-310): one picture, ``{mediaType, data}``, checked in code by the route
  (``modules.attachments.turn_picture``) so that no validation error repeats its data; typed ``Any`` for that reason.
  With a picture the text may be empty.
* ``AgentPostRequest``: ``{agentId, instruction, appContext?}``; the ``Idempotency-Key`` header is required.

Every refusal of a body's shape is a 422.
"""
from __future__ import annotations

import re
from typing import Annotated, Any, List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from api.rooms_models import (
    MEMBERS_IN_ONE_REQUEST_MAX, MENTIONS_IN_ONE_MESSAGE_MAX, MESSAGE_TEXT_MAX, TITLE_MAX, PostMessageRequest, _title,
)
from core.models.end_users import END_USER_ID_MAX, END_USER_ID_PATTERN
from core.models.rooms import MENTION_AGENT, MENTION_END_USER
from services.rooms.product_rooms import DISPLAY_NAME_SENT_MAX, checked_display_name

NAME_FOR_AN_END_USER = "An end user joins with a display name: send name."
NO_NAME_FOR_AN_AGENT = "An agent joins with its own name: send no name."
AGENT_BY_PUBLIC_ID = "Name an agent by its public id."
EMPTY_INSTRUCTION = "An agent post needs an instruction."

ProductMemberType = Literal["end_user", "agent"]
BAD_END_USER_ID = "An end user's id is letters, digits and . _ : @ - only."
EndUserId = Annotated[str, Field(min_length=1, max_length=END_USER_ID_MAX, pattern=END_USER_ID_PATTERN)]


def _uuid_text(value: str) -> str:
    try:
        return str(UUID(value))
    except ValueError:
        raise ValueError(AGENT_BY_PUBLIC_ID) from None


class ProductMemberRef(BaseModel):
    """A member as a key names it: an end user by end-user id, an agent by public id."""

    model_config = ConfigDict(extra="forbid")

    type: ProductMemberType
    id: str = Field(..., min_length=1, max_length=END_USER_ID_MAX)

    @model_validator(mode="after")
    def _id_of_its_kind(self) -> "ProductMemberRef":
        if self.type == MENTION_AGENT:
            self.id = _uuid_text(self.id)  # one spelling of a public id
        elif not re.fullmatch(END_USER_ID_PATTERN, self.id):
            raise ValueError(BAD_END_USER_ID)
        return self


class ProductMember(ProductMemberRef):
    """A member to add: an end user with their display name, or an agent."""

    name: Optional[str] = Field(None, max_length=DISPLAY_NAME_SENT_MAX)  # DISPLAY_NAME_MAX is counted after NFC

    @model_validator(mode="after")
    def _named_when_an_end_user(self) -> "ProductMember":
        if self.type == MENTION_END_USER:
            if self.name is None:
                raise ValueError(NAME_FOR_AN_END_USER)
            self.name = checked_display_name(self.name)
        elif self.name is not None:
            raise ValueError(NO_NAME_FOR_AN_AGENT)
        return self


class CreateProductRoomRequest(BaseModel):
    """``POST /api/product-rooms``."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., max_length=TITLE_MAX)
    members: List[ProductMember] = Field(default_factory=list, max_length=MEMBERS_IN_ONE_REQUEST_MAX)

    @field_validator("title")
    @classmethod
    def _trimmed(cls, value: str) -> str:
        return _title(value)


class RenameMemberRequest(BaseModel):
    """``PATCH /api/product-rooms/{room_id}/members``: an end user's display name in the room."""

    model_config = ConfigDict(extra="forbid")

    endUserId: EndUserId
    name: str = Field(..., max_length=DISPLAY_NAME_SENT_MAX)  # DISPLAY_NAME_MAX is counted after NFC

    @field_validator("name")
    @classmethod
    def _display_name(cls, value: str) -> str:
        return checked_display_name(value)


class ProductPostRequest(PostMessageRequest):
    """``POST /api/product-rooms/{room_id}/messages``: a message an end user wrote, and its app context."""

    endUserId: EndUserId
    mentions: List[ProductMemberRef] = Field(default_factory=list, max_length=MENTIONS_IN_ONE_MESSAGE_MAX)
    appContext: Any = None
    picture: Any = None  # PRD-310: checked by the route, never by a validation error that repeats it

    def _may_be_wordless(self) -> bool:
        """A post with a picture may have no text."""
        return self.picture is not None


class AgentPostRequest(BaseModel):
    """``POST /api/product-rooms/{room_id}/agent-posts``."""

    model_config = ConfigDict(extra="forbid")

    agentId: UUID
    instruction: str = Field(..., max_length=MESSAGE_TEXT_MAX)
    appContext: Any = None

    @field_validator("instruction")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(EMPTY_INSTRUCTION)
        return value


__all__ = ["AgentPostRequest", "CreateProductRoomRequest", "ProductMember", "ProductMemberRef", "ProductPostRequest",
           "RenameMemberRequest"]
