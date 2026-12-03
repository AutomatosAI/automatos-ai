"""PRD-289 Wave 2 (§5.5): every write of an ask locks the room's row first, the order a room's delete takes.

Deleting a room (``services.rooms.manage.delete_room``) locks its ``chats`` row, then cascades to its messages and
its asks. A write that locked a message or an ask's row first and then touched the room would wait on the delete
while the delete waits on it. So each of these takes a KEY SHARE lock on the room's ``chats`` row before any other
row lock: an ask made (``record_ask``), an ask answered from another turn (``answer_ask``), the claim of a late
reply's follow-up (``follow_up_claimed``) and the re-check after a delivery's claim (``claimed_and_checked``).

The statements each sends are read off the session's connection, in order. Real Postgres, the room ``world``. Not
run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Iterator, List

import pytest
from sqlalchemy import event

from core.models.agent_asks import ASK_ANSWERED, ASK_WAITING
from core.session_queue import SessionQueue
from services.chat_turns import TurnRegistry
from services.rooms import ask_delivery, ask_jobs, members
from services.rooms import turns as room_turns
from tests.helpers_prd289_asks import BODY, ask_tables, asks, call, mark, posted, the_ask  # noqa: F401
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import turns  # noqa: F401

FIXTURES = (db_session, rooms_on, world, turns, asks, ask_tables)
ROOM_ROW = ("FROM chats", "FOR KEY SHARE")
ROW_LOCKS = ("FOR UPDATE", "FOR NO KEY UPDATE", "FOR SHARE")


class _LocalOnly(TurnRegistry):
    def _client(self):
        return None


@pytest.fixture(autouse=True)
def local_room(monkeypatch):
    local = _LocalOnly()
    for where in ("services.chat_turns", "services.rooms.turns", "services.rooms.ask_turns"):
        monkeypatch.setattr(f"{where}.get_turn_registry", lambda: local)
    monkeypatch.setattr(room_turns, "get_session_queue", lambda queue=SessionQueue(): queue)


@contextmanager
def _sent(world) -> Iterator[List[str]]:
    """The statements sent on the test's connection while the block runs, in order, on one line each."""
    seen: List[str] = []

    def _seen(conn, cursor, statement, parameters, context, executemany):
        seen.append(" ".join(statement.split()))

    bind = world.db.get_bind()
    event.listen(bind, "before_cursor_execute", _seen)
    try:
        yield seen
    finally:
        event.remove(bind, "before_cursor_execute", _seen)


def _room_row_first(seen: List[str]) -> None:
    rooms = [i for i, s in enumerate(seen) if all(part in s for part in ROOM_ROW)]
    others = [i for i, s in enumerate(seen) if any(lock in s for lock in ROW_LOCKS) and i not in rooms]
    assert rooms and others, seen
    assert rooms[0] < others[0], seen


def _accepted(world, asks):
    root = posted(world)
    return call(world, "ask_agent", mark(world, world.scout, root), to="Ada", body=BODY)


def test_an_ask_made_locks_the_room_first(world, asks):
    root = posted(world)

    with _sent(world) as seen:
        made = call(world, "ask_agent", mark(world, world.scout, root), to="Ada", body=BODY)

    assert made["state"] == ASK_WAITING
    _room_row_first(seen)


def test_an_ask_answered_from_another_turn_locks_the_room_first(world, asks):
    asked = _accepted(world, asks)
    later = posted(world, "Ada, answer Scout")

    with _sent(world) as seen:
        answered = call(world, "reply_to_ask", mark(world, asks.ada, later), ask_id=asked["ask_id"], body="Ten.")

    assert answered["success"] is True
    _room_row_first(seen)


def test_the_follow_up_claim_locks_the_room_first(world, asks):
    asked = _accepted(world, asks)
    asyncio.run(ask_jobs.deliver(asked["ask_id"]))
    seen_ask = ask_jobs.read_ask(asked["ask_id"], state=ASK_ANSWERED)

    with _sent(world) as seen:
        claimed = ask_delivery.follow_up_claimed(seen_ask)

    assert claimed is True and the_ask(world, asked["ask_id"]).followed_up_at is not None
    _room_row_first(seen)


def test_the_recheck_after_a_deliverys_claim_locks_the_room_first(world, asks):
    asked = _accepted(world, asks)
    members.mark_left(world.db, world.room.id, agent_id=asks.ada)
    settle(world.db)
    seen_ask = ask_jobs.read_ask(asked["ask_id"], state=ASK_WAITING)

    with _sent(world) as seen:
        runs = ask_delivery.claimed_and_checked(seen_ask)

    assert runs is False
    after_the_claim = [s for s in seen if "UPDATE agent_asks SET delivered_at" not in s]
    _room_row_first(after_the_claim)
