"""A chat's title: the one it starts with, and when the app may still change it (PRD-315 5.1).

A new chat is titled with the first words of its first message (``api.chat._unique_title``), a voice call
with the time it began and a website visitor's chat with their words and a code. The web
app then sends an automatic title of its own (``PATCH /api/chat/{id}`` with ``automatic``), and it sends
it again each time the chat is opened. That must never undo a name a person gave the chat, so an
automatic title is taken only while the chat still has the title it started with.
"""

import re
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.models import Chat

UNTITLED_CHAT = "New Chat"
FIRST_WORDS_MAX_CHARS = 50
# " (2)" and up: the number a title gets when the person already has a chat called that.
_NUMBERED = r"( \(\d+\))?"
# The titles made without a message's first words alone: a voice call's (``modules.voice.call_binding``) and a
# visitor's on a customer's website (``api.widgets.chat``).
_GENERATED = re.compile(r"Voice call — \w+ \d{2}, \d{2}:\d{2}( \(\d+\))?|.{1,40} \[[0-9a-f]{8}\]", re.DOTALL)
_FIRST_SAID = text("""
    SELECT m.parts FROM messages m
    WHERE m.chat_id = :chat_id AND m.role = 'user'
    ORDER BY m.created_at, m.id
    LIMIT 1
""")


def first_words(said: str) -> str:
    """The title a message gives the chat it starts: its first words."""
    return said[:FIRST_WORDS_MAX_CHARS]


def _starting_title(parts: Any) -> str:
    """The title a chat got from its first message's ``parts``; ``UNTITLED_CHAT`` when they hold no text first."""
    first = parts[0] if isinstance(parts, list) and parts else None
    said = first.get("text") if isinstance(first, dict) else None
    return first_words(said) if said else UNTITLED_CHAT


def has_its_starting_title(db: Session, chat: Chat) -> bool:
    """Whether ``chat`` still has the title it started with, numbered or not: nobody has renamed it."""
    if _GENERATED.fullmatch(chat.title):
        return True
    started_as = _starting_title(db.execute(_FIRST_SAID, {"chat_id": chat.id}).scalar())
    return re.fullmatch(re.escape(started_as) + _NUMBERED, chat.title) is not None
