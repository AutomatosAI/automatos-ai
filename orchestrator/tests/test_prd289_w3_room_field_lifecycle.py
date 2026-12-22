"""PRD-289 Wave 3 (§5.8, §5.11, US-301): a room's field goes with its room and with the people who wrote in it.

Proven here, on real Postgres (the ``world`` of ``tests/helpers_prd289_rooms.py``) with the field's store over a
fake Qdrant (``tests/helpers_prd289_field.py``, put in for ``services.rooms.field.with_a_store``):

* **the room's mark** (``chats.last_context['room_field']``): set on a room, kept beside its other context,
  never set on a personal chat or a room that does not exist; a write commits it before the store's put, so
  a put that raises, or a turn cancelled inside the put, leaves the room marked once the turn's session is
  rolled back: a room with no mark has no entries;
* **deleting a room deletes its field**: a marked room's entries are deleted, no other room's; a room with no
  mark is deleted without a call to the store, also when the store cannot be reached; when the store does not
  take a marked room's delete the route answers 503 and the room, its messages and its field are kept: no
  field outlives its room; with the store configured off a marked room is deleted without it, named in one
  warning;
* **erasing a person clears the fields of the marked rooms they wrote in**, in the same pass as their messages:
  every entry of each marked room they wrote in, the field of a marked room of theirs the erasure deletes, and
  every entry their own turns wrote in a room of a workspace holding a marked room (``asker_id``); a room
  they did not write in keeps the entries others asked for; a person with only unmarked rooms is erased
  without a call to the store, also when it cannot be reached; when the store does not take it the erasure
  raises (the purge's transaction rolls back and it runs again); with the store configured off it goes ahead;
* the purge's one place that deletes a person (``workspace_purge._delete_person``) runs it.

Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace as NS
from typing import Any, List

import pytest
from sqlalchemy import text

from config import config
from core.models.core import Chat
from core.models.rooms import CHAT_KIND_USER
from core.security.room_turn import RoomTurn, room_turn
from modules.context.adapters.room_field import KIND_FINDING, RoomFieldEntry
from modules.tools.discovery.handlers_room_field import NOT_KEPT, keep_in_the_room
from services.rooms import field as room_field_service
from services.rooms.field import FIELD_MARK, NOT_DELETED, mark_the_room, room_is_marked
from services.rooms.field_erasure import erase_person_and_their_room_fields
from services.rooms.messages import save_room_message
from tests.helpers_prd289_field import FakeQdrant, PutRecorded, StoreDown, adapter, rooms
from tests.helpers_prd289_rooms import (  # noqa: F401 - fixtures used by name
    HELLO, as_, count, db_session, make_room, person, rooms_on, settle, world,
)

FIXTURES = (db_session, rooms_on, world)
QDRANT = "http://qdrant.invalid:6333"


class Store:
    """``with_a_store`` over one fake Qdrant: each use counted."""

    def __init__(self, fail=()) -> None:
        self.client = FakeQdrant(fail=fail)
        self.inner = adapter(self.client)
        self.uses = 0

    def with_a_store(self, work: Any) -> Any:
        self.uses += 1
        return asyncio.run(work(rooms(self.inner)))

    def keep(self, room_id: Any, value: str, workspace: Any, asker: Any = None) -> None:
        """``value`` kept in the room's field, by a turn ``asker`` asked for (the room's mark) when given."""
        entry = RoomFieldEntry(room_id=str(room_id), workspace_id=str(workspace), key="note", value=value,
                               kind=KIND_FINDING, agent_id=1)
        mark = RoomTurn(room_id=str(room_id), workspace_id=str(workspace), asker_id=asker) if asker else None
        with room_turn(mark):
            asyncio.run(rooms(self.inner).write(entry))

    def entries(self, room_id: Any) -> List[str]:
        return [p["value"] for p in self.client.payloads() if p.get("room_id") == str(room_id)]


class Unreachable:
    """``with_a_store`` over a store that cannot be reached: every use counted, and each one raises."""

    def __init__(self) -> None:
        self.uses = 0

    def with_a_store(self, work: Any) -> Any:
        self.uses += 1
        raise StoreDown("with_a_store")


@pytest.fixture
def store(monkeypatch):
    kept = Store()
    _store_on(monkeypatch, kept)
    return kept


def _store_on(monkeypatch: Any, kept: Any) -> None:
    monkeypatch.setattr(config, "QDRANT_URL", QDRANT, raising=False)
    monkeypatch.setattr(config, "SHARED_CONTEXT_BACKEND", "vector_field", raising=False)
    monkeypatch.setattr(room_field_service, "with_a_store", kept.with_a_store)


def _marked_with(world: Any, store: Store, room: Any, *values: str) -> None:
    """``room`` marked, its field holding ``values``, committed."""
    assert mark_the_room(world.db, room.id) is True
    for value in values:
        store.keep(room.id, value, room.workspace_id)
    settle(world.db)


def _chat_exists(db: Any, chat_id: Any) -> bool:
    return count(db, "SELECT count(*) FROM chats WHERE id = :c", c=chat_id) == 1


# ── the mark ──────────────────────────────────────────────────────────────────

def test_a_room_is_marked_and_keeps_its_other_context(world):
    db = world.db
    db.execute(text("UPDATE chats SET last_context = CAST('{\"topic\": \"launch\"}' AS jsonb) WHERE id = :c"),
               {"c": world.room.id})

    assert room_is_marked(db, world.room.id) is False
    assert mark_the_room(db, world.room.id) is True

    context = db.execute(text("SELECT last_context FROM chats WHERE id = :c"), {"c": world.room.id}).scalar()
    assert context == {"topic": "launch", FIELD_MARK: True}
    assert room_is_marked(db, world.room.id) is True and room_is_marked(db, world.other_room.id) is False


def test_a_personal_chat_and_a_room_that_does_not_exist_are_never_marked(world):
    db = world.db
    mine = Chat(user_id=world.ed.pk, workspace_id=world.home, title="mine", kind=CHAT_KIND_USER)
    db.add(mine)
    db.flush()
    chat_id = mine.id

    assert mark_the_room(db, chat_id) is False and room_is_marked(db, chat_id) is False
    assert mark_the_room(db, "5d1c2f9e-0000-4000-8000-0000000000ee") is False


# ── deleting a room ───────────────────────────────────────────────────────────

def test_deleting_a_room_deletes_its_field_and_no_other(world, store):
    _marked_with(world, store, world.room, "launch on Monday")
    _marked_with(world, store, world.other_room, "other room's note")
    room_id = world.room.id

    answer = as_(world, "ed").delete(f"/api/rooms/{room_id}")

    assert answer.status_code == 200 and not _chat_exists(world.db, room_id)
    assert store.entries(room_id) == [] and store.entries(world.other_room.id) == ["other room's note"]


def test_a_room_with_no_mark_is_deleted_without_asking_the_store(world, monkeypatch, caplog):
    """A room's mark is committed before its first entry is put: a room with no mark has no entries, so its
    delete never asks the store, even one that cannot be reached, and warns of nothing."""
    unreachable = Unreachable()
    _store_on(monkeypatch, unreachable)
    save_room_message(world.db, world.room, HELLO, author_user_id=world.ed.pk)
    settle(world.db)
    room_id = world.room.id
    caplog.set_level(logging.WARNING, logger=room_field_service.logger.name)

    answer = as_(world, "ed").delete(f"/api/rooms/{room_id}")

    assert answer.status_code == 200 and not _chat_exists(world.db, room_id) and unreachable.uses == 0
    assert [r for r in caplog.records if r.name == room_field_service.logger.name] == []


def test_a_marked_room_whose_field_cannot_be_deleted_is_kept_whole(world, monkeypatch):
    kept = Store(fail={"delete"})
    _store_on(monkeypatch, kept)
    save_room_message(world.db, world.room, HELLO, author_user_id=world.ed.pk)
    _marked_with(world, kept, world.room, "launch on Monday")
    room_id = world.room.id

    answer = as_(world, "ed").delete(f"/api/rooms/{room_id}")

    assert (answer.status_code, answer.json()["detail"]) == (503, NOT_DELETED)
    assert _chat_exists(world.db, room_id) and room_is_marked(world.db, room_id) is True
    assert count(world.db, "SELECT count(*) FROM messages WHERE chat_id = :c", c=room_id) == 1
    assert kept.entries(room_id) == ["launch on Monday"]


@pytest.mark.parametrize("url, backend", [("", "vector_field"), (QDRANT, "redis")],
                         ids=["no vector store URL", "another field backend"])
def test_with_the_store_off_a_marked_room_is_deleted_with_one_warning(world, store, monkeypatch, caplog, url,
                                                                      backend):
    _marked_with(world, store, world.room, "launch on Monday")
    monkeypatch.setattr(config, "QDRANT_URL", url, raising=False)
    monkeypatch.setattr(config, "SHARED_CONTEXT_BACKEND", backend, raising=False)
    room_id = world.room.id
    caplog.set_level(logging.WARNING, logger=room_field_service.logger.name)

    answer = as_(world, "ed").delete(f"/api/rooms/{room_id}")

    assert answer.status_code == 200 and not _chat_exists(world.db, room_id) and store.uses == 0
    warnings = [r.getMessage() for r in caplog.records
                if r.levelno == logging.WARNING and r.name == room_field_service.logger.name]
    assert len(warnings) == 1 and str(room_id) in warnings[0] and "launch" not in warnings[0]


# ── erasing a person ──────────────────────────────────────────────────────────

def test_erasing_a_person_clears_the_fields_of_the_rooms_they_wrote_in(world, store):
    db = world.db
    save_room_message(db, world.room, HELLO, author_user_id=world.vic.pk)
    _marked_with(world, store, world.room, "vic said launch on Monday", "ed's plan")
    _marked_with(world, store, world.other_room, "not vic's room")

    erase_person_and_their_room_fields(db, world.vic.pk)

    assert store.entries(world.room.id) == [] and store.entries(world.other_room.id) == ["not vic's room"]
    assert _chat_exists(db, world.room.id)


def test_a_room_they_were_in_but_never_wrote_in_keeps_its_field(world, store):
    _marked_with(world, store, world.room, "ed's plan")

    erase_person_and_their_room_fields(world.db, world.watcher.pk)

    assert store.entries(world.room.id) == ["ed's plan"]


def test_the_field_of_a_room_of_theirs_the_erasure_deletes_goes_with_it(world, store):
    db = world.db
    loner = person(db, world.home, "editor", name="Lone")
    alone = make_room(db, world.home, loner.pk, title="Just me")
    settle(db)
    _marked_with(world, store, alone, "my own notes")
    alone_id = alone.id

    erased = erase_person_and_their_room_fields(db, loner.pk)

    assert erased.rooms_deleted == 1 and not _chat_exists(db, alone_id) and store.entries(alone_id) == []


def test_a_person_with_only_unmarked_rooms_is_erased_without_asking_the_store(world, monkeypatch):
    """No room of their workspace is marked, so no room holds an entry: neither a room's field nor the entries
    their turns wrote are asked of the store, even one that cannot be reached."""
    unreachable = Unreachable()
    _store_on(monkeypatch, unreachable)
    save_room_message(world.db, world.room, HELLO, author_user_id=world.vic.pk)
    settle(world.db)

    erased = erase_person_and_their_room_fields(world.db, world.vic.pk)

    assert erased.messages_removed == 1 and unreachable.uses == 0


def test_erasing_a_person_removes_the_entries_their_turns_wrote_in_any_room_of_the_workspace(world, store):
    """Vic never wrote in ``other_room``, but an entry there was written by a turn Vic asked for: it goes. An
    entry another person's turn wrote there stays, and so does one in another workspace (not this erasure's)."""
    save_room_message(world.db, world.room, HELLO, author_user_id=world.vic.pk)
    _marked_with(world, store, world.other_room)  # the first write in a room marks it
    store.keep(world.other_room.id, "what vic asked for", world.home, asker=world.vic.pk)
    store.keep(world.other_room.id, "what out asked for", world.home, asker=world.outsider.pk)

    erase_person_and_their_room_fields(world.db, world.vic.pk)

    assert store.entries(world.other_room.id) == ["what out asked for"]
    deletes = [c["selector"].filter for c in store.client.named("delete")]
    assert any({c.key for c in flt.must} == {"room_workspace_id", "asker_id"} for flt in deletes)
    assert {c["field"] for c in store.client.named("create_payload_index")} >= {"room_workspace_id", "asker_id"}


def test_with_the_store_off_an_erasure_goes_ahead(world, store, monkeypatch):
    save_room_message(world.db, world.room, HELLO, author_user_id=world.vic.pk)
    _marked_with(world, store, world.room, "vic said launch on Monday")
    monkeypatch.setattr(config, "QDRANT_URL", "", raising=False)

    erased = erase_person_and_their_room_fields(world.db, world.vic.pk)

    assert erased is not None and store.uses == 0


def test_an_erasure_the_store_does_not_take_raises(world, monkeypatch):
    kept = Store(fail={"delete"})
    _store_on(monkeypatch, kept)
    save_room_message(world.db, world.room, HELLO, author_user_id=world.vic.pk)
    _marked_with(world, kept, world.room, "vic said launch on Monday")

    with pytest.raises(StoreDown):
        erase_person_and_their_room_fields(world.db, world.vic.pk)
    assert kept.entries(world.room.id) == ["vic said launch on Monday"]


def test_the_purge_deletes_a_person_through_the_field_clearing_erasure(world, monkeypatch):
    from services import workspace_purge
    from services.rooms import field_erasure
    from services.rooms.erasure import RoomErasure

    erased = []
    monkeypatch.setattr(field_erasure, "erase_person_and_their_room_fields",
                        lambda db, user_id: erased.append(user_id) or RoomErasure())
    gone = person(world.db, name="Gone soon")

    workspace_purge._delete_person(world.db, gone.pk, NS(rows_deleted={}))

    assert erased == [gone.pk]
    assert count(world.db, "SELECT count(*) FROM users WHERE id = :u", u=gone.pk) == 0


# ── a write: the mark is committed before the put ─────────────────────────────

def _write_whose_put_fails(world: Any, monkeypatch: Any, failure: BaseException) -> Any:
    """One entry written in ``world.room`` by a turn Ed asked for, the store's put raising ``failure``; then
    the turn's session rolled back, as a failed or cancelled turn's is. The write's answer, or None when the
    turn was cancelled."""
    kept, events = Store(), []
    _store_on(monkeypatch, kept)
    monkeypatch.setattr(room_field_service, "shared_room_field",
                        lambda: PutRecorded(rooms(kept.inner), events, failure))
    turn = RoomTurn(room_id=str(world.room.id), workspace_id=str(world.home), asker_id=world.ed.pk, agent_id=1)
    settle(world.db)
    answer = None
    with room_turn(turn):
        try:
            answer = asyncio.run(keep_in_the_room(world.db, turn, key="decision", value="We open on Monday.",
                                                  kind=KIND_FINDING))
        except asyncio.CancelledError:
            pass
    world.db.rollback()
    assert events == ["put"] and kept.entries(world.room.id) == []
    return answer


def test_a_put_that_raises_leaves_the_room_marked(world, monkeypatch):
    answer = _write_whose_put_fails(world, monkeypatch, StoreDown("upsert"))

    assert answer == {"success": False, "error": NOT_KEPT}
    assert room_is_marked(world.db, world.room.id) is True


def test_a_turn_cancelled_inside_the_put_leaves_the_room_marked(world, monkeypatch):
    answer = _write_whose_put_fails(world, monkeypatch, asyncio.CancelledError())

    assert answer is None and room_is_marked(world.db, world.room.id) is True
