"""PRD-289 Wave 3 (§5.8, US-303): when a room's field holds entries, an agent is given fewer of its messages.

Proven here, on real Postgres (the ``world`` of ``tests/helpers_prd289_rooms.py``) with the field's store over a
fake Qdrant (``tests/helpers_prd289_field.py``):

* whether the field holds entries (``services.rooms.field.field_has_entries``) is read cheaply: a room never
  marked is answered from its row alone (read off the event loop), without the store; a marked room by the
  store, a page of its entries; an empty field, a field whose entries have all decayed below the archival
  line, a store that does not answer, and an install without fields are each "no entries";
* the shorter window is held between one and ``config.ROOM_CONTEXT_MESSAGES``;
* with entries, the agent is given ``config.ROOM_CONTEXT_MESSAGES_WITH_FIELD`` of the room's latest messages,
  and the note says the room has a field it can search (``platform_field_query``) and that earlier messages can
  be read with ``platform_search_chat_history``, on its first line (the note keeps its three lines);
* without entries nothing changes: ``config.ROOM_CONTEXT_MESSAGES`` and no word of the field;
* through the route, the agent is handed the shorter window when the field has entries, the full window when
  the store does not answer, and its turn is opened for the person's message (what it keeps names it).

Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
from typing import Any, List

import pytest
from sqlalchemy import text

from config import config
from core.security.room_turn import RoomTurn
from modules.context.adapters.room_field import KIND_FINDING, RoomFieldEntry
from services.rooms import field as room_field_service
from services.rooms.field import field_has_entries, mark_the_room
from services.rooms.field_turn import current_field_turn
from services.rooms.messages import save_room_message
from services.rooms.roster import room_roster
from services.rooms.turn_input import Asked, room_turn_messages
from tests.helpers_prd289_field import FakeQdrant, adapter, rooms
from tests.helpers_prd289_rooms import as_, db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import mentions_of, turns  # noqa: F401

FIXTURES = (db_session, rooms_on, world, turns)
MARK = "w1nd"
QDRANT = "http://qdrant.invalid:6333"


def _say(world: Any, who: int, words: str) -> Any:
    return save_room_message(world.db, world.room, [{"type": "text", "text": words}], author_user_id=who)


@pytest.fixture
def field(monkeypatch):
    """The rooms' fields over a fake Qdrant, as the turn reads them (``shared_room_field``)."""
    client = FakeQdrant()
    inner = adapter(client)
    monkeypatch.setattr(config, "QDRANT_URL", QDRANT, raising=False)
    monkeypatch.setattr(room_field_service, "shared_room_field", lambda: rooms(inner))
    return client


def _kept(world: Any, client: FakeQdrant) -> None:
    """``world.room`` marked, and one entry in its field."""
    assert mark_the_room(world.db, world.room.id) is True
    settle(world.db)
    entry = RoomFieldEntry(room_id=str(world.room.id), workspace_id=str(world.home), key="decision",
                           value="we open on Monday", kind=KIND_FINDING, agent_id=world.scout)
    asyncio.run(rooms(adapter(client)).write(entry))
    client.calls.clear()


def _windows(monkeypatch: Any) -> None:
    monkeypatch.setattr(config, "ROOM_CONTEXT_MESSAGES", 4)
    monkeypatch.setattr(config, "ROOM_CONTEXT_MESSAGES_WITH_FIELD", 2)


def _six_lines_then_asked(world: Any) -> Any:
    for n in range(6):
        _say(world, world.vic.pk, f"line {n}")
    asked = _say(world, world.ed.pk, "Scout, where are we?")
    settle(world.db)
    return asked


def _input(world: Any, asked: Any, with_field: bool) -> List[Any]:
    return room_turn_messages(world.db, world.room, world.scout, Asked(asked, world.ed.pk),
                              room_roster(world.db, world.room), mark=MARK, with_field=with_field)


# ── whether the field holds entries ───────────────────────────────────────────

def _has(world: Any) -> bool:
    return asyncio.run(field_has_entries(world.db, world.room.id))


def test_a_room_never_marked_is_answered_without_the_store(world, field):
    assert _has(world) is False and field.calls == []


def test_a_marked_room_with_an_entry_has_entries_read_by_one_point(world, field):
    _kept(world, field)

    assert _has(world) is True
    (scroll,) = field.named("scroll")
    assert scroll["filter"].must[0].key == "room_id"


def test_a_marked_room_whose_field_is_empty_has_none(world, field):
    assert mark_the_room(world.db, world.room.id) is True
    settle(world.db)

    assert _has(world) is False


def test_a_store_that_does_not_answer_is_read_as_no_entries(world, field):
    _kept(world, field)
    field.fail.add("scroll")

    assert _has(world) is False


def test_an_install_without_fields_has_no_entries(world, field, monkeypatch):
    _kept(world, field)
    monkeypatch.setattr(room_field_service, "shared_room_field", lambda: None)

    assert _has(world) is False


# ── the window and the note ───────────────────────────────────────────────────

def test_with_entries_the_agent_is_given_the_shorter_window_and_told_where_the_rest_is(world, monkeypatch):
    _windows(monkeypatch)
    entries = _input(world, _six_lines_then_asked(world), with_field=True)

    shown, note = entries[0]["parts"][0]["text"], entries[-1]["parts"][0]["text"]
    assert "line 4" in shown and "line 5" in shown and "line 3" not in shown
    first = note.splitlines()[0]
    assert len(note.splitlines()) == 3
    assert "platform_field_query" in first and "platform_search_chat_history" in first and "latest 2" in first


def test_without_entries_nothing_changes(world, monkeypatch):
    _windows(monkeypatch)
    entries = _input(world, _six_lines_then_asked(world), with_field=False)

    shown, note = entries[0]["parts"][0]["text"], entries[-1]["parts"][0]["text"]
    assert all(f"line {n}" in shown for n in (2, 3, 4, 5)) and "line 1" not in shown
    assert "platform_field_query" not in note and "platform_search_chat_history" not in note


# ── through the route ─────────────────────────────────────────────────────────

def _ask(world: Any) -> None:
    as_(world, "ed").post(f"/api/rooms/{world.room.id}/messages",
                          json={"content": "Scout, where are we?", "mentions": mentions_of(world.scout)})


def _shown(turns: Any) -> str:
    return turns.calls[0]["messages"][0]["parts"][0]["text"]


def test_through_the_route_a_room_with_entries_hands_the_agent_the_shorter_window(world, turns, field, monkeypatch):
    _windows(monkeypatch)
    for n in range(6):
        _say(world, world.vic.pk, f"line {n}")
    settle(world.db)
    _kept(world, field)

    _ask(world)

    assert "line 5" in _shown(turns) and "line 3" not in _shown(turns)
    assert "platform_field_query" in turns.calls[0]["messages"][-1]["parts"][0]["text"]


def test_through_the_route_a_store_that_does_not_answer_gives_the_full_window(world, turns, field, monkeypatch):
    _windows(monkeypatch)
    for n in range(6):
        _say(world, world.vic.pk, f"line {n}")
    settle(world.db)
    _kept(world, field)
    field.fail.add("scroll")

    _ask(world)

    assert all(f"line {n}" in _shown(turns) for n in (2, 3, 4, 5))
    assert "platform_field_query" not in turns.calls[0]["messages"][-1]["parts"][0]["text"]


def test_the_agents_turn_is_opened_for_the_persons_message(world, turns):
    seen = []
    turns.script[world.scout] = lambda db: seen.append(current_field_turn().message_id)

    _ask(world)

    asked = world.db.execute(text("SELECT id FROM messages WHERE chat_id = :c AND author_user_id IS NOT NULL"),
                             {"c": world.room.id}).scalar_one()
    assert [str(message_id) for message_id in seen] == [str(asked)]
    assert isinstance(turns.calls[0]["mark"], RoomTurn)


# ── decayed entries, the clamp, and the loop (F5, F6, F9b) ───────────────────

def test_a_marked_room_whose_entries_have_all_decayed_has_none(world, field):
    _kept(world, field)
    for point in field.points.values():
        point.payload = {**point.payload, "last_accessed": "2020-01-01T00:00:00+00:00", "strength": 0.01}

    assert _has(world) is False


@pytest.mark.parametrize("with_field, full, expected", [(0, 4, 1), (-3, 4, 1), (50, 4, 4), (2, 4, 2)],
                         ids=["zero", "below zero", "past the full window", "within"])
def test_the_shorter_window_is_held_between_one_and_the_full_window(monkeypatch, with_field, full, expected):
    from services.rooms.turn_input import window_size

    monkeypatch.setattr(config, "ROOM_CONTEXT_MESSAGES", full)
    monkeypatch.setattr(config, "ROOM_CONTEXT_MESSAGES_WITH_FIELD", with_field)

    assert window_size(True) == expected and window_size(False) == full


def test_the_rooms_mark_is_read_off_the_event_loop(world, field, monkeypatch):
    import threading

    threads = []

    def marked(db: Any, room_id: Any, *, lock: bool = False) -> bool:
        threads.append(threading.get_ident())
        return False

    monkeypatch.setattr(room_field_service, "room_is_marked", marked)

    async def read() -> int:
        await field_has_entries(world.db, world.room.id)
        return threading.get_ident()

    loop_thread = asyncio.run(read())

    assert len(threads) == 1 and threads[0] != loop_thread
