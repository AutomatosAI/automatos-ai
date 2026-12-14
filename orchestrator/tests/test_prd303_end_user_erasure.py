"""PRD-303 US-C5, §5.7, D7, D8: erasing an end user from a product's rooms, and their retention there.

``services.end_user_memory.erase`` runs ``services.rooms.product_erasure.erase_end_user_from_product_rooms`` after
the erase mark is set and before the consent record goes. Proven here:

* every message they wrote in a room keeps its row and place and becomes the "removed" line: ``parts`` exactly
  ``[{"type": "removed"}]``, attachments, mentions, the author reference and the traces cleared; the traces on an
  agent's reply to it go; the agent's reply itself, and another member's message that quotes them, stay (D7);
* mentions of them in other members' messages go, the rest kept in order; a list left empty is NULL;
* their memberships go, and their display names with them; a room that held only theirs (and agents') goes; a room
  another end user is or was in stays;
* the fields of the marked rooms they wrote in, and of a marked room that went, are cleared;
* a second run changes nothing and counts nothing; a run that fails part-way changes nothing, keeps the erase mark,
  and the next erase finishes it; the erase's answer says how many rooms they left and how many messages lost
  their words;
* retention (D8): the daily sweep removes the words of their room messages older than their ``retention_days``,
  and leaves newer ones; a sweep whose room step fails still counts what its earlier steps deleted.

Real Postgres (the savepoint session of ``tests/helpers_prd289_rooms.py``); the memory store is a stand-in.
Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.models.core import Chat
from services.rooms import members, product_erasure
from services.rooms.erasure import MESSAGE_PART_REMOVED
from services.rooms.field import mark_the_room
from services.rooms.messages import save_room_message
from tests.helpers_prd289_rooms import count, db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import Kept
from tests.helpers_prd303_rooms import (  # noqa: F401 - fixtures used by name
    an_agent, end_user, make_product_room, product, products_on,
)

FIXTURES = (db_session, rooms_on, world, products_on, product)
REMOVED = [{"type": MESSAGE_PART_REMOVED}]


def _say(words):
    return [{"type": "text", "text": words}]


def _room(db, room):
    return db.get(Chat, uuid.UUID(room["id"]))


def _message(db, message_id):
    return db.execute(text("SELECT parts, attachments, mentions, author_end_user_record_id, author_agent_id, "
                           "retrieval_context, context_trace, reply_to_message_id FROM messages WHERE id = :id"),
                      {"id": message_id}).one()


def _traced(db, message_id):
    db.execute(text("UPDATE messages SET attachments = CAST(:a AS jsonb), retrieval_context = CAST(:r AS jsonb), "
                    "context_trace = CAST(:t AS jsonb) WHERE id = :id"),
               {"a": json.dumps([{"name": "plan.pdf"}]), "r": json.dumps({"query": "my salary"}),
                "t": json.dumps({"mode": "room"}), "id": message_id})


@pytest.fixture
def rooms(world, product, monkeypatch) -> NS:
    """Ana (player-7, to be erased) and Bo (player-8) share a room with Coach; Ana has a room of her own with Coach;
    Ana left a room Bo is still in. Each said something; Bo mentioned Ana; Coach replied to Ana. The shared room
    and Ana's own room carry the field's mark. ``cleared`` records the rooms whose fields are cleared."""
    db = world.db
    ana, bo = (uuid.UUID(product.records[k]) for k in ("player-7", "player-8"))
    shared = _room(db, make_product_room(product, end_user("player-7", "Ana"), end_user("player-8", "Bo"),
                                         an_agent(product.coach.public_id)))
    solo = _room(db, make_product_room(product))
    deserted = _room(db, make_product_room(product, end_user("player-7", "Ana"), end_user("player-8", "Bo")))
    hers = save_room_message(db, shared, _say("my salary is 40k"), author_end_user_record_id=ana,
                             mentions=[{"type": "end_user", "id": str(bo)}, {"type": "agent", "id": product.coach.id}])
    _traced(db, hers.id)
    bos = save_room_message(db, shared, _say("thanks Ana"), author_end_user_record_id=bo,
                            mentions=[{"type": "agent", "id": product.coach.id}, {"type": "end_user", "id": str(ana)}])
    only_her = save_room_message(db, deserted, _say("Ana?"), author_end_user_record_id=bo,
                                 mentions=[{"type": "end_user", "id": str(ana)}])
    reply = save_room_message(db, shared, _say("noted"), author_agent_id=product.coach.id, reply_to_message_id=hers.id)
    _traced(db, reply.id)
    in_solo = save_room_message(db, solo, _say("just me"), author_end_user_record_id=ana)
    in_deserted = save_room_message(db, deserted, _say("bye"), author_end_user_record_id=ana)
    members.mark_left(db, deserted.id, end_user_record_id=ana)
    for room in (shared, solo):
        mark_the_room(db, room.id)
    settle(db)
    cleared = []

    def _clear(marked):
        cleared.append(sorted(str(room_id) for room_id in marked))
        return len(cleared[-1])

    monkeypatch.setattr(product_erasure, "clear_fields", _clear)
    return NS(db=db, ana=ana, bo=bo, shared=shared.id, solo=solo.id, deserted=deserted.id, hers=hers.id, bos=bos.id,
              only_her=only_her.id, reply=reply.id, in_solo=in_solo.id, in_deserted=in_deserted.id, cleared=cleared)


def test_her_words_become_the_removed_line_and_the_replies_stay(rooms, product):
    erased = product_erasure.erase_end_user_from_product_rooms(rooms.db, rooms.ana)

    for message_id in (rooms.hers, rooms.in_deserted):
        row = _message(rooms.db, message_id)
        assert row.parts == REMOVED
        assert (row.attachments, row.mentions, row.author_end_user_record_id) == ([], None, None)
        assert (row.retrieval_context, row.context_trace) == (None, None)
    reply = _message(rooms.db, rooms.reply)
    assert (reply.parts, reply.reply_to_message_id, reply.author_agent_id) == (_say("noted"), rooms.hers,
                                                                               product.coach.id)
    assert (reply.retrieval_context, reply.context_trace) == (None, None)
    assert _message(rooms.db, rooms.bos).parts == _say("thanks Ana")  # another member's words that quote her stay
    assert (erased.messages_erased, erased.reply_traces_cleared) == (3, 1)


def test_mentions_of_her_go_and_the_rest_stay_in_order(rooms, product):
    erased = product_erasure.erase_end_user_from_product_rooms(rooms.db, rooms.ana)

    assert _message(rooms.db, rooms.bos).mentions == [{"type": "agent", "id": product.coach.id}]
    assert _message(rooms.db, rooms.only_her).mentions is None
    assert erased.mentions_removed == 2


def test_her_memberships_and_display_names_go_and_a_room_only_hers_goes(rooms):
    erased = product_erasure.erase_end_user_from_product_rooms(rooms.db, rooms.ana)

    assert count(rooms.db, "SELECT count(*) FROM chat_members WHERE end_user_record_id = :r", r=rooms.ana) == 0
    assert count(rooms.db, "SELECT count(*) FROM chats WHERE id = :c", c=rooms.solo) == 0
    for kept in (rooms.shared, rooms.deserted):
        assert count(rooms.db, "SELECT count(*) FROM chats WHERE id = :c", c=kept) == 1
    assert count(rooms.db, "SELECT count(*) FROM chat_members WHERE chat_id = :c AND end_user_record_id = :r "
                 "AND display_name = 'Bo'", c=rooms.shared, r=rooms.bo) == 1
    assert (erased.rooms_left, erased.rooms_deleted) == (2, 1)


def test_the_fields_of_the_marked_rooms_she_wrote_in_are_cleared(rooms):
    erased = product_erasure.erase_end_user_from_product_rooms(rooms.db, rooms.ana)

    assert rooms.cleared == [sorted([str(rooms.shared), str(rooms.solo)])]
    assert erased.fields_cleared == 2


def test_a_second_run_changes_nothing_and_counts_nothing(rooms):
    product_erasure.erase_end_user_from_product_rooms(rooms.db, rooms.ana)
    before = rooms.db.execute(text("SELECT id, parts, mentions FROM messages WHERE chat_id IN (:a, :b) ORDER BY id"),
                              {"a": rooms.shared, "b": rooms.deserted}).all()

    again = product_erasure.erase_end_user_from_product_rooms(rooms.db, rooms.ana)

    assert again.counts() == {}
    assert rooms.db.execute(text("SELECT id, parts, mentions FROM messages WHERE chat_id IN (:a, :b) ORDER BY id"),
                            {"a": rooms.shared, "b": rooms.deserted}).all() == before


def test_a_run_that_fails_part_way_changes_nothing(rooms, monkeypatch):
    def _store_down(marked):
        raise ConnectionError("the field's store is unreachable")

    monkeypatch.setattr(product_erasure, "clear_fields", _store_down)
    with pytest.raises(ConnectionError):
        product_erasure.erase_end_user_from_product_rooms(rooms.db, rooms.ana)

    assert _message(rooms.db, rooms.hers).parts == _say("my salary is 40k")
    assert count(rooms.db, "SELECT count(*) FROM chat_members WHERE end_user_record_id = :r", r=rooms.ana) == 3
    assert count(rooms.db, "SELECT count(*) FROM chats WHERE id = :c", c=rooms.solo) == 1


def test_another_end_user_and_the_workspaces_people_are_untouched(rooms, world):
    from services.rooms.erasure import erase_person_from_rooms

    save_room_message(world.db, world.room, _say("people's words"), author_user_id=world.vic.pk)
    settle(world.db)
    product_erasure.erase_end_user_from_product_rooms(rooms.db, rooms.ana)
    erase_person_from_rooms(world.db, world.vic.pk)  # a person's erase finds nothing of an end user's

    assert _message(rooms.db, rooms.bos).parts == _say("thanks Ana")
    assert count(rooms.db, "SELECT count(*) FROM chat_members WHERE end_user_record_id = :r AND left_at IS NULL",
                 r=rooms.bo) == 2


# --------------------------------------------------------------------------- through the erase


def _memory_service(monkeypatch):
    from modules.memory.unified_memory_service import MemoryNamespace

    async def erase_namespace(user_id):
        return 0

    fake = NS(_durable=NS(erase_namespace=erase_namespace), _get_redis=lambda: None, namespace=MemoryNamespace)
    monkeypatch.setattr("api.widget_memory._get_memory_service", lambda: fake)


def _erase(db, world, end_user_id):
    from services import end_user_memory

    return asyncio.run(end_user_memory.erase(db, world.home, end_user_id))


def test_the_erase_answers_how_many_rooms_she_left_and_messages_lost_their_words(rooms, world, monkeypatch):
    _memory_service(monkeypatch)
    done = _erase(rooms.db, world, "player-7")

    assert (done["erased"], done["rooms_left"], done["room_messages_erased"]) == (True, 2, 3)
    assert _message(rooms.db, rooms.hers).parts == REMOVED
    assert count(rooms.db, "SELECT count(*) FROM end_users WHERE id = :r", r=rooms.ana) == 0


def test_an_erase_that_fails_in_the_rooms_keeps_its_mark_and_the_next_one_finishes(rooms, world, monkeypatch):
    from services.end_user_memory import EndUserRefused

    _memory_service(monkeypatch)
    finish = product_erasure.clear_fields

    def _store_down(marked):
        raise ConnectionError("the field's store is unreachable")

    monkeypatch.setattr(product_erasure, "clear_fields", _store_down)
    with pytest.raises(EndUserRefused):
        _erase(rooms.db, world, "player-7")
    assert count(rooms.db, "SELECT count(*) FROM end_users WHERE id = :r AND erasing_at IS NOT NULL", r=rooms.ana) == 1
    assert _message(rooms.db, rooms.hers).parts == _say("my salary is 40k")

    monkeypatch.setattr(product_erasure, "clear_fields", finish)
    done = _erase(rooms.db, world, "player-7")
    assert (done["erased"], done["room_messages_erased"]) == (True, 3)
    assert _message(rooms.db, rooms.hers).parts == REMOVED


# --------------------------------------------------------------------------- retention (D8)


def _sent_days_ago(db, message_id, days):
    db.execute(text("UPDATE messages SET created_at = (now() AT TIME ZONE 'utc') - make_interval(days => :d) "
                    "WHERE id = :id"), {"d": days, "id": message_id})


def test_retention_removes_the_words_of_her_room_messages_older_than_it(rooms):
    _sent_days_ago(rooms.db, rooms.hers, 40)
    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=30)

    removed = product_erasure.remove_words_older_than(rooms.db, rooms.ana, cutoff)

    assert removed == 1
    assert _message(rooms.db, rooms.hers).parts == REMOVED
    reply = _message(rooms.db, rooms.reply)
    assert (reply.context_trace, reply.parts) == (None, _say("noted"))
    assert _message(rooms.db, rooms.in_solo).parts == _say("just me")  # newer: kept
    assert count(rooms.db, "SELECT count(*) FROM chat_members WHERE end_user_record_id = :r", r=rooms.ana) == 3
    assert product_erasure.remove_words_older_than(rooms.db, None, cutoff) == 0


def test_the_daily_sweep_removes_old_room_words_for_an_end_user_with_a_retention(rooms, world, monkeypatch):
    from services import end_user_retention

    async def prune_older_than(namespace, cutoff):
        return 0

    service = NS(_durable=NS(prune_older_than=prune_older_than))
    monkeypatch.setattr("modules.memory.unified_memory_service.get_unified_memory_service", lambda: service)
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: Kept(world.db))
    rooms.db.execute(text("UPDATE end_users SET retention_days = 30 WHERE id = :r"), {"r": rooms.ana})
    _sent_days_ago(rooms.db, rooms.hers, 40)
    settle(rooms.db)

    totals = asyncio.run(end_user_retention.sweep_end_user_retention(now=datetime.now(timezone.utc)))

    assert totals["room_messages"] >= 1
    assert _message(rooms.db, rooms.hers).parts == REMOVED
    assert _message(rooms.db, rooms.in_solo).parts == _say("just me")


def test_a_sweep_whose_room_step_fails_still_counts_what_its_earlier_steps_deleted(monkeypatch):
    """Each step commits on its own: when the room step raises, the memories, messages and chats already deleted
    are counted, and the end user is counted as failed."""
    from services import end_user_retention

    async def prune_older_than(namespace, cutoff):
        return 2

    def _rooms_down(workspace_id, end_user_id, cutoff):
        raise RuntimeError("the rooms' store is down")

    service = NS(_durable=NS(prune_older_than=prune_older_than))
    monkeypatch.setattr("modules.memory.unified_memory_service.get_unified_memory_service", lambda: service)
    monkeypatch.setattr(end_user_retention, "_with_retention", lambda: [(str(uuid.uuid4()), "player-7", 30)])
    monkeypatch.setattr(end_user_retention, "_prune_their_conversations", lambda *args: (3, 1))
    monkeypatch.setattr(end_user_retention, "_prune_their_room_words", _rooms_down)

    totals = asyncio.run(end_user_retention.sweep_end_user_retention(now=datetime.now(timezone.utc)))

    assert totals == {"end_users": 1, "memories": 2, "messages": 3, "chats": 1, "room_messages": 0, "failed": 1}
