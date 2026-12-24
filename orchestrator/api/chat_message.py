"""The message a chat turn answers, read from the request (``POST /api/chat``)."""
from __future__ import annotations

from typing import Any, List

from fastapi import HTTPException

from api.chat_models import ChatMessageRequest, ChatRequest, MessagePart

TEXT_PART = "text"


def current_message(request: ChatRequest) -> ChatMessageRequest:
    """The message this turn answers: ``message``, or the last of ``messages[]``."""
    current = request.message or (request.messages[-1] if request.messages else None)
    if not current:
        raise HTTPException(status_code=400, detail="No message provided")
    return current


def message_parts(message: ChatMessageRequest) -> List[MessagePart]:
    """A message's parts; a ``content``-only message is one text part."""
    if message.parts:
        return message.parts
    if message.content:
        return [MessagePart(type=TEXT_PART, text=message.content)]
    return []


def message_text(parts: List[MessagePart]) -> str:
    """The text the turn is classified by: the first part, when it is text."""
    return (parts[0].text or "") if parts and parts[0].type == TEXT_PART else ""


def words_alone(request: Any, text: str) -> str:
    """``text`` when it is all the person sent: no second part, no file or picture, and no Mission or plan
    asked for with it. "" otherwise."""
    message = request.message
    more = len(message.parts or ()) > 1 or message.attachment_ids or request.missionMode or request.planMode
    return "" if more else text


__all__ = ["current_message", "message_parts", "message_text", "words_alone"]
