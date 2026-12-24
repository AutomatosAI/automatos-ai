"""Workers that change one Knowledge Graph at the same time take turns, so that no change undoes another.

The turn (``modules.knowledge.graph_turns``) is a Postgres advisory lock. ``_Database`` keeps its rules in memory: a
lock belongs to the connection that took it, and ends when it is given back or that connection is dropped.
"""
from __future__ import annotations

import asyncio
import threading
import uuid

import pytest

from modules.knowledge import graph_turns
from modules.knowledge.graph_service import GraphifyService
from tests.helpers_stored_graph import fact, links_in, nodes_in, open_store, write

WS, OTHER = str(uuid.uuid4()), str(uuid.uuid4())
TURN = graph_turns.turn_to_change  # before a test's store stands in for it


class _Answer:
    def __init__(self, value):
        self.value = value

    def scalar(self):
        return self.value


class _Connection:
    def __init__(self, database):
        self.database = database

    def execute(self, statement, params):
        assert params["namespace"] == graph_turns.GRAPH_LOCK_NAMESPACE
        if "pg_try_advisory_lock" in str(statement):
            self.database.asked.set()
            assert self.database.may_answer.wait(5)
            return _Answer(self.database.holders.setdefault(params["key"], self) is self)
        assert "pg_advisory_unlock" in str(statement)
        if self.database.unlock_fails:
            raise ConnectionError("the server went away")
        assert self.database.holders.pop(params["key"]) is self
        return _Answer(True)

    def commit(self):
        """The lock is the session's: it outlives its transaction."""

    def invalidate(self):
        for key in [k for k, holder in self.database.holders.items() if holder is self]:
            del self.database.holders[key]

    def close(self):
        self.database.open.remove(self)


class _Database:
    """The engine: who holds each lock, and the connections that are out."""

    def __init__(self):
        self.holders, self.open, self.unlock_fails = {}, [], False
        self.asked, self.may_answer = threading.Event(), threading.Event()
        self.may_answer.set()

    def connect(self):
        connection = _Connection(self)
        self.open.append(connection)
        return connection


@pytest.fixture
def database(monkeypatch):
    fake = _Database()
    monkeypatch.setattr("core.database.database.engine", fake)
    monkeypatch.setattr(graph_turns, "_ASK_AGAIN_SECONDS", 0.01)
    return fake


async def _until(done):
    """Wait for ``done()``, five seconds at most."""
    for _ in range(500):
        if done():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("it never happened")


def test_two_workers_that_each_drop_a_deleted_document_at_once_both_keep_it_out(database, monkeypatch):
    store = open_store(monkeypatch, gone={7, 8})
    monkeypatch.setattr(graph_turns, "turn_to_change", TURN)
    write(store, WS, [fact("blend", 7), fact("price", 7), fact("cafe", 8), fact("town", 8), fact("hours", 9), fact("day", 9)],
          [("blend", "price", 7), ("cafe", "town", 8), ("hours", "day", 9)])

    async def at_once():
        await asyncio.gather(*(GraphifyService().forget_documents_now(WS, [doc_id]) for doc_id in (7, 8)))

    asyncio.run(at_once())
    assert set(nodes_in(store, WS)) == {"hours", "day"}
    assert links_in(store, WS) == {frozenset(("hours", "day"))}
    assert database.holders == {} and database.open == []


def test_a_second_worker_waits_for_the_first_and_holds_no_connection_meanwhile(database):
    order = []

    async def second():
        async with TURN(WS):
            order.append("second")

    async def both():
        async with TURN(WS):
            waiting = asyncio.create_task(second())
            database.asked.clear()
            await _until(database.asked.is_set)
            await _until(lambda: len(database.open) == 1)
            order.append("first")
        await waiting

    asyncio.run(both())
    assert order == ["first", "second"]
    assert database.holders == {} and database.open == []


def test_another_workspaces_change_is_never_held_up(database):
    async def both():
        async with TURN(WS):
            async with TURN(OTHER):
                return set(database.holders)

    assert asyncio.run(both()) == {WS, OTHER}


def test_a_change_that_fails_ends_its_turn(database):
    async def failing():
        async with TURN(WS):
            raise RuntimeError("the store does not answer")

    with pytest.raises(RuntimeError):
        asyncio.run(failing())
    assert database.holders == {} and database.open == []


def test_a_turn_that_cannot_be_given_back_ends_with_its_connection(database):
    database.unlock_fails = True

    async def change():
        async with TURN(WS):
            pass

    asyncio.run(change())
    assert database.holders == {} and database.open == []


def test_a_worker_cancelled_while_it_asks_gives_back_the_turn_it_still_gets(database):
    database.may_answer.clear()

    async def change():
        async with TURN(WS):
            raise AssertionError("a cancelled change never starts")

    async def cancelled():
        asking = asyncio.create_task(change())
        await _until(database.asked.is_set)
        asking.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asking
        database.may_answer.set()
        await _until(lambda: database.open == [])

    asyncio.run(cancelled())
    assert database.holders == {}


@pytest.mark.integration
def test_on_postgres_the_turn_keeps_every_other_connection_out_until_it_ends(test_engine, monkeypatch):
    monkeypatch.setattr("core.database.database.engine", test_engine)
    params = {"namespace": graph_turns.GRAPH_LOCK_NAMESPACE, "key": WS}

    async def tried_during_and_after():
        async with TURN(WS):
            during = await asyncio.to_thread(graph_turns._try_lock, params)
        after = await asyncio.to_thread(graph_turns._try_lock, params)
        return during, after

    during, after = asyncio.run(tried_during_and_after())
    assert during is None and after is not None
    graph_turns._give_back(after, params)


@pytest.mark.integration
def test_on_postgres_only_the_workspaces_own_documents_count_as_there(db_session, monkeypatch):
    from contextlib import nullcontext

    from sqlalchemy import text

    from core.models.core import Document
    from modules.knowledge.deleted_documents import documents_gone

    ours, theirs = uuid.uuid4(), uuid.uuid4()
    for workspace_id in (ours, theirs):
        db_session.execute(text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), 'test-ws')"),
                           {"id": str(workspace_id)})
    rows = [Document(workspace_id=workspace_id, filename="a.md", status="completed") for workspace_id in (ours, theirs)]
    db_session.add_all(rows)
    db_session.flush()
    monkeypatch.setattr("core.database.database.get_db_session", lambda: nullcontext(db_session))
    mine, not_mine = (row.id for row in rows)
    assert asyncio.run(documents_gone(str(ours), [mine, str(mine), not_mine, None, "report-3"])) == {str(not_mine)}
