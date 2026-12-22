"""PRD-289 Wave 1 (§5.11, US-109): a mission's recent chat context leaves rooms out.

``handlers_missions._recent_chat_context`` reads the workspace's recent messages when it is given no
chat id. A room's messages are its members', so that read never carries one into a mission's
context. A personal chat's messages are read as before, and a chat id still narrows the read to that
one thread.

Real Postgres, inside a transaction rolled back at the end. Not run locally: CI is the first run.
"""
from __future__ import annotations

import uuid

from sqlalchemy import text

from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM, ROOM_KIND_CHANNEL
from modules.tools.discovery.handlers_missions import _recent_chat_context
from services.rooms.messages import save_room_message

PERSONAL_WORDS = "launch the spring campaign"
ROOM_WORDS = "the board meets on Thursday"


def _person(db) -> int:
    tag = uuid.uuid4().hex[:10]
    return db.execute(text("INSERT INTO users (username, email, is_active) VALUES (:u, :e, true) RETURNING id"),
                      {"u": f"prd289m-{tag}", "e": f"prd289m-{tag}@example.invalid"}).scalar_one()


def _world(db, seed_workspace):
    workspace = uuid.UUID(seed_workspace())
    person = _person(db)
    personal = Chat(user_id=person, workspace_id=workspace, title="notes")
    room = Chat(user_id=person, workspace_id=workspace, title="board", kind=CHAT_KIND_ROOM,
                room_kind=ROOM_KIND_CHANNEL)
    db.add_all([personal, room])
    db.flush()
    from consumers.chatbot.service import ChatService

    ChatService(db).save_message(chat_id=str(personal.id), role="user",
                                  parts=[{"type": "text", "text": PERSONAL_WORDS}], workspace_id=str(workspace))
    save_room_message(db, room, [{"type": "text", "text": ROOM_WORDS}], author_user_id=person)
    db.flush()
    return workspace, personal, room


def test_the_workspace_read_leaves_rooms_out(db_session, seed_workspace):
    workspace, _personal, _room = _world(db_session, seed_workspace)

    read = [turn["content"] for turn in _recent_chat_context(db_session, workspace)]

    assert PERSONAL_WORDS in read
    assert ROOM_WORDS not in read


def test_a_named_chat_still_narrows_the_read_to_it(db_session, seed_workspace):
    workspace, personal, _room = _world(db_session, seed_workspace)

    assert _recent_chat_context(db_session, workspace, chat_id=personal.id) == [
        {"role": "user", "content": PERSONAL_WORDS}]
