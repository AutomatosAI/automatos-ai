"""PRD-315 5.1: the chat list finds any chat by its words, and a rename holds.

1. ``GET /api/chat/history?q=``: the caller's chats whose title or messages hold the words, however old,
   in the list's own order, rows and pages. Never a room, another person's chat or another workspace's.
   The words are taken as they are: ``%``, ``_`` and a backslash match only themselves.
2. ``PATCH /api/chat/{id}``: a title is one to 255 characters, and the answer carries the title the chat
   has now. The web app sends an automatic title each time it opens a chat; it is taken only while the
   chat still has the title it started with, so it never undoes a rename.

Real Postgres (the schema ``create_all`` built), inside a transaction rolled back at the end. Not run
locally: CI is the first run.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace as NS

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy import text

import api.chat as chat_api
from api.chat_models import TITLE_MAX_CHARS, MessagePart, UpdateTitleRequest
from core.models.core import Chat, Message
from core.models.rooms import CHAT_KIND_ROOM, ROOM_KIND_CHANNEL
from modules.voice.call_binding import _voice_chat_title

BASE_TIME = datetime(2026, 1, 5, 9, 0, 0)  # long before any search window
WORD = "marmalade"
RECENT_CHATS = 25  # more than one page of the list
PAGE = 20
FIRST_MESSAGE = "Please compare the two suppliers we talked about last week and say which one is cheaper"


def _person(db) -> int:
    tag = uuid.uuid4().hex[:10]
    return db.execute(text("INSERT INTO users (username, email, is_active) VALUES (:u, :e, true) RETURNING id"),
                      {"u": f"prd315c-{tag}", "e": f"prd315c-{tag}@example.invalid"}).scalar_one()


@pytest.fixture
def world(db_session, seed_workspace, monkeypatch):
    """One person in one workspace, with a second person and a second workspace beside them."""
    owner, other = _person(db_session), _person(db_session)
    here, elsewhere = uuid.UUID(seed_workspace()), uuid.UUID(seed_workspace())
    monkeypatch.setattr(chat_api, "get_user_id", lambda db, ctx=None: owner)
    return NS(db=db_session, owner=owner, other=other, here=here, elsewhere=elsewhere,
              ctx=NS(workspace_id=here, user=NS(id=owner)))


def _chat(world, title, *, minutes=0, said=None, parts=None, **fields) -> Chat:
    """A chat of the world's person, last active ``minutes`` after ``BASE_TIME``; ``said`` is its first message."""
    at = BASE_TIME + timedelta(minutes=minutes)
    chat = Chat(**{"user_id": world.owner, "workspace_id": world.here, "title": title, "created_at": at,
                   "updated_at": at, **fields})
    world.db.add(chat)
    world.db.flush()
    if said is not None or parts is not None:
        world.db.add(Message(chat_id=chat.id, workspace_id=chat.workspace_id, role="user", created_at=at,
                             parts=parts if parts is not None else [{"type": "text", "text": said}]))
        world.db.flush()
    return chat


def _listed(world, **params) -> list:
    return [row["id"] for row in chat_api.get_chat_history(ctx=world.ctx, db=world.db, **params)]


def _rename(world, chat, title, **fields) -> dict:
    return chat_api.update_chat(str(chat.id), UpdateTitleRequest(title=title, **fields), ctx=world.ctx, db=world.db)


# --------------------------------------------------------------------------- the list, by words


def test_words_find_an_old_chat_that_is_not_on_the_first_page(world):
    by_title = _chat(world, f"The {WORD.upper()} order", minutes=1)
    by_message = _chat(world, "Groceries", minutes=0, said=f"how much {WORD} is left?")
    for n in range(RECENT_CHATS):
        _chat(world, f"recent {n}", minutes=100 + n, said="nothing of note")

    first_page = _listed(world, limit=PAGE)
    assert str(by_title.id) not in first_page and str(by_message.id) not in first_page

    assert _listed(world, limit=PAGE, q=WORD) == [str(by_title.id), str(by_message.id)]
    assert _listed(world, limit=PAGE, q=f"  {WORD} ") == [str(by_title.id), str(by_message.id)]
    assert _listed(world, limit=PAGE, q="no chat says this") == []


def test_what_was_found_pages_as_the_list_does(world):
    found = [_chat(world, f"{WORD} {n}", minutes=n) for n in range(3)]
    _chat(world, "something else", minutes=1)
    newest_first = [str(chat.id) for chat in reversed(found)]

    first = _listed(world, limit=2, q=WORD)
    rest = _listed(world, limit=2, q=WORD, starting_after=first[-1])

    assert first + rest == newest_first


@pytest.mark.parametrize("blank", [None, "", "   "])
def test_blank_words_list_every_chat(world, blank):
    chats = [_chat(world, f"note {n}", minutes=n) for n in range(2)]
    assert _listed(world, q=blank) == [str(chat.id) for chat in reversed(chats)]


@pytest.mark.parametrize("words, literal, lookalike", [
    ("50%", "a 50% cut", "a 500 cut"),
    ("a_b", "file a_b here", "file axb here"),
    ("c:\\temp", "look in c:\\temp", "look in c:temp"),
])
def test_the_words_are_taken_as_they_are(world, words, literal, lookalike):
    titled = _chat(world, literal, minutes=2)
    said = _chat(world, "said", minutes=1, said=literal)
    _chat(world, lookalike, minutes=4)
    _chat(world, "not said", minutes=3, said=lookalike)

    assert _listed(world, q=words) == [str(titled.id), str(said.id)]


def test_words_never_find_a_room_or_a_chat_that_is_not_the_callers_here(world):
    mine = _chat(world, "mine", said=WORD)
    _chat(world, WORD, said=WORD, kind=CHAT_KIND_ROOM, room_kind=ROOM_KIND_CHANNEL)
    _chat(world, WORD, said=WORD, user_id=world.other)
    _chat(world, WORD, said=WORD, workspace_id=world.elsewhere)

    assert _listed(world, q=WORD) == [str(mine.id)]


def test_a_message_whose_parts_are_not_a_list_does_not_break_the_search(world):
    _chat(world, "odd", parts={"text": WORD})
    mine = _chat(world, "mine", said=WORD)

    assert _listed(world, q=WORD) == [str(mine.id)]


# --------------------------------------------------------------------------- a rename


def _started(world) -> Chat:
    """A chat as the app starts one: titled by the route from its first message."""
    title = chat_api._unique_title(world.db, world.owner, [MessagePart(type="text", text=FIRST_MESSAGE)])
    return _chat(world, title, said=FIRST_MESSAGE)


def test_a_rename_is_kept_and_answers_the_title_the_chat_has(world):
    chat = _started(world)

    assert _rename(world, chat, "  Suppliers  ") == {"success": True, "title": "Suppliers"}
    [row] = chat_api.get_chat_history(ctx=world.ctx, db=world.db)
    assert row["title"] == "Suppliers"


def test_an_automatic_title_replaces_the_one_the_chat_started_with(world):
    chat = _started(world)
    assert _rename(world, chat, "Compare the two suppliers", automatic=True)["title"] == "Compare the two suppliers"

    numbered = _chat(world, f"{FIRST_MESSAGE[:50]} (2)", said=FIRST_MESSAGE)
    assert _rename(world, numbered, "Suppliers again", automatic=True)["title"] == "Suppliers again"

    untitled = _chat(world, "New Chat", parts=[{"type": "file", "filename": "a.pdf"}])
    assert _rename(world, untitled, "About a file", automatic=True)["title"] == "About a file"


@pytest.mark.parametrize("attempt", [0, 1])
def test_an_automatic_title_replaces_the_time_of_a_voice_call(world, attempt):
    chat = _chat(world, _voice_chat_title("", attempt), said=FIRST_MESSAGE)
    assert _rename(world, chat, "Compare the two suppliers", automatic=True)["title"] == "Compare the two suppliers"


@pytest.mark.parametrize("started", [f"{FIRST_MESSAGE[:40]} [0a1b2c3d]", "Widget Chat [0a1b2c3d]"])
def test_an_automatic_title_replaces_the_code_of_a_visitors_chat(world, started):
    chat = _chat(world, started, said=FIRST_MESSAGE)
    assert _rename(world, chat, "Compare the two suppliers", automatic=True)["title"] == "Compare the two suppliers"


@pytest.mark.parametrize("named", ["Suppliers", "Suppliers (2)", "New Chat about suppliers", "Voice call with Sam", "Suppliers [draft]"])
def test_an_automatic_title_never_undoes_a_rename(world, named):
    chat = _started(world)
    _rename(world, chat, named)

    assert _rename(world, chat, "Please compare the two...", automatic=True) == {"success": True, "title": named}
    [row] = chat_api.get_chat_history(ctx=world.ctx, db=world.db)
    assert row["title"] == named


@pytest.mark.parametrize("title", ["", "   ", "x" * (TITLE_MAX_CHARS + 1)])
def test_a_title_is_one_to_255_characters(title):
    with pytest.raises(ValidationError):
        UpdateTitleRequest(title=title)


def test_renaming_someone_elses_chat_is_still_refused(world):
    theirs = _chat(world, "theirs", user_id=world.other)
    with pytest.raises(HTTPException) as refused:
        _rename(world, theirs, "mine now")
    assert refused.value.status_code == 403
