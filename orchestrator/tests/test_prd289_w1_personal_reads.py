"""PRD-289 Wave 1 (§5.11, US-109): the readers that find "this person's chats" by owner stay personal.

A room's creator is its ``chats.user_id``. Each reader below found its chats by that column, so the
creator would have got the room as one of their own chats. Each now leaves rooms out:

* ``GET /api/chat/history`` (``ChatService.get_chat_history``): a room is never listed, and a cursor
  (``starting_after``) naming a room answers 404 "Chat not found", as an unknown id does;
* ``GET /api/chat/search``: a room's messages are never found; the answer's shape is unchanged;
* a new chat's title is never numbered because a room has it;
* a live voice call never binds to a room, and a room titled like a voice thread is never reused;
* "what did Auto do" (``my_actions_reads.writes_in``) reads the person's own chats only;
* the Command Center feed lists no room (its title and first message are its members');
* a turn's waiting-card note never reads a room creator's cards;
* a thread checkpoint never files a room into one person's memories;
* a calibration and a check-in (follow-up) never take a room as the person's own chat.

Personal chats keep every answer. Real Postgres (the schema ``create_all`` built), inside a transaction
rolled back at the end. Not run locally: CI is the first run.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest
from fastapi import HTTPException
from sqlalchemy import text

import api.chat as chat_api
from api.chat_models import MessagePart
from consumers.chatbot.service import ChatService
from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM, ROOM_KIND_CHANNEL

WORD = "standup"
HISTORY_KEYS = {"id", "userId", "title", "createdAt", "updatedAt", "visibility", "lastContext",
                "lastMessagePreview", "kind"}
RESULT_KEYS = {"message_id", "chat_id", "chat_title", "role", "content", "created_at"}


def _person(db) -> int:
    tag = uuid.uuid4().hex[:10]
    return db.execute(text("INSERT INTO users (username, email, is_active) VALUES (:u, :e, true) RETURNING id"),
                      {"u": f"prd289r-{tag}", "e": f"prd289r-{tag}@example.invalid"}).scalar_one()


def _say(db, chat, role, words, parts=None):
    return ChatService(db).save_message(chat_id=str(chat.id), role=role,
                                        parts=parts or [{"type": "text", "text": words}],
                                        workspace_id=str(chat.workspace_id))


@pytest.fixture
def world(db_session, seed_workspace, monkeypatch):
    """One person with a personal chat and a room they created, both saying the word."""
    db = db_session
    workspace = uuid.UUID(seed_workspace())
    owner = _person(db)
    title = f"Standup {uuid.uuid4().hex[:6]}"
    room = Chat(user_id=owner, workspace_id=workspace, title=title, kind=CHAT_KIND_ROOM, room_kind=ROOM_KIND_CHANNEL)
    personal = Chat(user_id=owner, workspace_id=workspace, title=f"notes {uuid.uuid4().hex[:6]}")
    db.add_all([room, personal])
    db.flush()
    _say(db, personal, "user", f"{WORD} notes for me")
    _say(db, room, "user", f"{WORD} in five, everyone")
    monkeypatch.setattr(chat_api, "get_user_id", lambda db, ctx=None: owner)
    return NS(db=db, workspace=workspace, owner=owner, room=room, personal=personal, title=title,
              ctx=NS(workspace_id=workspace, user=NS(id=owner)))


# --------------------------------------------------------------------------- the chat list


def test_the_chat_list_leaves_out_the_room_its_caller_created(world):
    listed = chat_api.get_chat_history(limit=20, starting_after=None, ctx=world.ctx, db=world.db)

    assert [row["id"] for row in listed] == [str(world.personal.id)]
    assert set(listed[0]) == HISTORY_KEYS
    service = ChatService(world.db).get_chat_history(user_id=world.owner, workspace_id=world.workspace)
    assert [chat.id for chat in service] == [world.personal.id]


@pytest.mark.parametrize("cursor", ["room", "unknown"])
def test_a_cursor_naming_a_room_answers_as_an_unknown_chat(world, cursor):
    named = str(world.room.id) if cursor == "room" else str(uuid.uuid4())
    with pytest.raises(HTTPException) as refused:
        chat_api.get_chat_history(limit=20, starting_after=named, ctx=world.ctx, db=world.db)
    assert (refused.value.status_code, refused.value.detail) == (404, "Chat not found")


# --------------------------------------------------------------------------- search


def test_search_finds_the_callers_own_chats_and_never_a_room(world):
    found = chat_api.search_chat_history(q=WORD, limit=20, days=30, ctx=world.ctx, db=world.db)

    assert set(found) == {"query", "total", "results"}
    assert (found["query"], found["total"]) == (WORD, 1)
    [result] = found["results"]
    assert set(result) == RESULT_KEYS
    assert (result["chat_id"], result["role"]) == (str(world.personal.id), "user")
    assert result["content"] == f"{WORD} notes for me"


# --------------------------------------------------------------------------- a new chat's title


def test_a_rooms_title_never_numbers_a_new_chat(world):
    first = [MessagePart(type="text", text=world.title)]
    assert chat_api._unique_title(world.db, world.owner, first) == world.title

    world.db.add(Chat(user_id=world.owner, workspace_id=world.workspace, title=world.title))
    world.db.flush()
    assert chat_api._unique_title(world.db, world.owner, first) == f"{world.title} (2)"


# --------------------------------------------------------------------------- voice


def test_a_live_call_never_binds_to_a_room(world):
    from modules.voice.mint import CHAT_NOT_IN_WORKSPACE, MintRefused, _own_chat

    with pytest.raises(MintRefused) as refused:
        _own_chat(world.db, world.workspace, world.owner, str(world.room.id))
    assert (refused.value.status_code, refused.value.detail) == (400, CHAT_NOT_IN_WORKSPACE)
    assert _own_chat(world.db, world.workspace, world.owner, str(world.personal.id)) == str(world.personal.id)


def test_a_room_titled_like_a_voice_thread_is_never_reused(world):
    from modules.voice import mint

    world.db.add(Chat(user_id=world.owner, workspace_id=world.workspace, title="Voice call (room)",
                      kind=CHAT_KIND_ROOM, room_kind=ROOM_KIND_CHANNEL))
    voice = Chat(user_id=world.owner, workspace_id=world.workspace, title="Voice call",
                 created_at=datetime.utcnow() - timedelta(days=1))
    world.db.add(voice)
    world.db.flush()

    assert mint._voice_thread(world.db, world.workspace, world.owner) == str(voice.id)


# --------------------------------------------------------------------------- what Auto did


def test_what_auto_did_reads_the_persons_own_chats_only(world):
    from modules.tools.discovery.my_actions_reads import RECEIPTS_PART, writes_in
    from modules.tools.discovery.my_actions_window import Window

    receipt = [{"type": RECEIPTS_PART, RECEIPTS_PART: [{"kind": "write", "status": "done", "effect": "filed",
                                                       "subject": "a ticket", "action": "platform_create_task"}]}]
    _say(world.db, world.personal, "assistant", "", parts=receipt)
    _say(world.db, world.room, "assistant", "", parts=receipt)
    now = datetime.now(timezone.utc)

    found = writes_in(world.db, world.workspace, world.owner, Window(now - timedelta(hours=1), now + timedelta(hours=1), "today"))

    assert [item["chat_id"] for item in found[0]] == [str(world.personal.id)]


# --------------------------------------------------------------------------- the Command Center feed


def test_the_command_center_feed_lists_no_room(world):
    from services.activity_service import ActivityService

    items = ActivityService(world.db, world.workspace)._fetch_chats(datetime.utcnow() - timedelta(days=1), 50,
                                                                    reader_id=world.owner)  # the creator reads

    ids = {item["source_id"] for item in items}
    assert str(world.personal.id) in ids and str(world.room.id) not in ids


# --------------------------------------------------------------------------- a turn's waiting cards


def test_a_rooms_turn_never_reads_its_creators_waiting_cards(world, monkeypatch):
    from consumers.chatbot import waiting_asks_turn
    import services.waiting_asks as waiting

    cards = [{"card": "#0042 approve the spend", "at": "09:00"}]
    monkeypatch.setattr(waiting, "waiting_asks", lambda db, ws, user, now: cards if user == world.owner else [])
    turn = NS(db=world.db, workspace_id=world.workspace, widget_mode=False)

    assert waiting_asks_turn._read(turn, str(world.room.id)) == []
    assert waiting_asks_turn._read(turn, str(world.personal.id)) == cards


# --------------------------------------------------------------------------- memory and check-ins


def test_a_thread_checkpoint_never_loads_a_room(world):
    from modules.memory.thread_checkpoint import _load_chat

    assert _load_chat(world.db, str(world.workspace), str(world.room.id)) is None
    assert _load_chat(world.db, str(world.workspace), str(world.personal.id)).id == world.personal.id


def test_a_calibration_never_takes_a_room_as_the_persons_chat(world):
    from services.calibration.offer import own_chat

    assert own_chat(world.db, world.workspace, world.owner, world.room.id) is None
    assert own_chat(world.db, world.workspace, world.owner, world.personal.id) == str(world.personal.id)


def test_a_check_in_never_takes_a_room_as_the_persons_chat(world):
    from modules.tools.discovery.handlers_follow_ups import _own_chat

    assert _own_chat(world.db, world.workspace, world.owner, str(world.room.id)) is None
    assert _own_chat(world.db, world.workspace, world.owner, str(world.personal.id)) == world.personal.id


def test_the_room_is_still_there_for_its_own_routes(world):
    """Nothing above changed the room: it is a room, its creator's, with its message."""
    row = world.db.execute(text("SELECT kind, user_id, (SELECT count(*) FROM messages WHERE chat_id = c.id) AS n "
                                "FROM chats c WHERE id = :id"), {"id": world.room.id}).one()
    assert (row.kind, row.user_id, row.n) == (CHAT_KIND_ROOM, world.owner, 1)
