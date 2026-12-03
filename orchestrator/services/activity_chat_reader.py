"""PRD-291 (D27): which chats the run feed (``GET /api/activity/feed``) lists for its reader.

``ActivityService._fetch_chats`` (``services/activity_service.py``) ANDs this with the
workspace rule (a message in the workspace), the room rule (no ``room_kind``) and the agent filter
(``services.activity_agent_filter``). The feed lists two kinds of chat:

* **The reader's own chats**: ``chats.user_id`` is the reader's ``users.id``. Only these carry a link
  (``source_url``), because ``/api/chat`` opens a person's own chat alone
  (``services.rooms.access.personal_chat_or_none``).
* **The workspace's visitor conversations**: conversations started by someone who is not a member of
  the workspace, told apart by what their writers store:

  - a widget conversation: ``chats.widget_key_id`` names the widget key that started it
    (``api/widgets/chat.py``);
  - a server key's conversation: it runs as the key's own service user, a ``users`` row that is never a
    workspace member (``sdk_api_keys.service_user_id``, ``api/chat_server_key.py``), whether it is for an
    end user of the product (``chats.end_user_id``, which only a key's turn sets) or for no one;
  - a call on the phone lane with no account: ``modules/voice/call_binding.py`` writes it into the per-call
    chat it remembers on ``voice_calls.fallback_chat_id``, on a row that holds no minted thread
    (``voice_calls.chat_id`` is NULL). Every minted call holds the thread it was bound to, so a member's
    own call is never one of these.

A reader that is no person (a server key, a widget key, a job that acts for no one: ``reader_id`` None)
gets the visitor conversations alone. Every value in the conditions is a bound parameter.
"""
from __future__ import annotations

from typing import Any, Optional

from sqlalchemy import String, cast, or_, select

from core.models.core import Chat
from core.models.sdk_api_keys import SdkApiKey
from core.models.voice_calls import VoiceCall

CHAT_LINK = "/chat/{chat_id}"


def _key_service_users(workspace_id: Any):
    """The ``users.id`` of every server key's service user in the workspace (``idx_sdk_api_keys_workspace_id``)."""
    return select(SdkApiKey.service_user_id).where(
        SdkApiKey.workspace_id == workspace_id, SdkApiKey.service_user_id.isnot(None),
    )


def _phone_lane_chats(workspace_id: Any):
    """The chat ids (as ``voice_calls`` holds them, text) of the workspace's calls that arrived with no minted
    thread. A call that arrived with no mint row at all holds no workspace, so those rows are read too; the
    feed's own workspace rule (a message in the workspace) decides whose chat each one is."""
    return select(VoiceCall.fallback_chat_id).where(
        VoiceCall.chat_id.is_(None), VoiceCall.fallback_chat_id.isnot(None),
        or_(VoiceCall.workspace_id == workspace_id, VoiceCall.workspace_id.is_(None)),
    )


def visitor_conversation(workspace_id: Any) -> Any:
    """The condition a visitor conversation of ``workspace_id`` meets (the module docstring's list)."""
    return or_(
        Chat.widget_key_id.isnot(None),
        Chat.end_user_id.isnot(None),
        Chat.user_id.in_(_key_service_users(workspace_id)),
        cast(Chat.id, String).in_(_phone_lane_chats(workspace_id)),
    )


def chat_reader_filter(workspace_id: Any, reader_id: Optional[int]) -> tuple:
    """The feed's reader rule as filter conditions: the reader's own chats and the workspace's visitor
    conversations; the visitor conversations alone when ``reader_id`` is None."""
    visitors = visitor_conversation(workspace_id)
    if reader_id is None:
        return (visitors,)
    return (or_(Chat.user_id == int(reader_id), visitors),)


def chat_link(chat: Any, reader_id: Optional[int]) -> Optional[str]:
    """``/chat/{id}`` for the reader's own chat; None for any other chat, which ``/api/chat`` does not open
    for them."""
    if reader_id is None or chat.user_id != int(reader_id):
        return None
    return CHAT_LINK.format(chat_id=chat.id)


__all__ = ["CHAT_LINK", "chat_link", "chat_reader_filter", "visitor_conversation"]
