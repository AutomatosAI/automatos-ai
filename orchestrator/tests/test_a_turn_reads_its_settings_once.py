"""A chat turn reads the system settings in one query (``consumers.chatbot.turn_embeddings``).

* Every settings read of a turn, over all its frames, is answered from one load, made in a thread as
  the turn starts, whether or not ``TURN_EMBED_ONCE`` is on. A load that fails there is made again
  by the first read; a turn that ends meanwhile does not wait for it.
* The chat route's turn does so from the moment it holds the chat's queue (``api.chat._produce_turn``):
  AutoBrain's verdict and the reply read from the same load, not one session for each read.
* Whoever reads the frames sees no snapshot between them, and the next turn loads again, so a
  setting saved while a turn ran counts there.
* Work the turn leaves behind reads the database.
* A setting saved from inside the turn counts at the turn's next read (``resolver.forget``).

The table is a real one, in memory.
"""
from __future__ import annotations

import asyncio
import inspect
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS

import pytest

import core.database.database as database
from api import chat, chat_turn_verdict
from api.chat_dispatch import TurnLane
from config import config
from consumers.chatbot import service as svc
from consumers.chatbot.streaming import get_streaming_handler
from consumers.chatbot.turn_embeddings import embeds_each_text_once, reads_its_settings_once
from core.llm import settings_snapshot as snapshots
from core.llm.manager import get_system_setting
from core.settings_register import resolver
from tests.test_settings_are_read_once_for_one_piece_of_work import _Table

PLACE = ("system_llm", "model")
BEFORE, SAVED = "vendor/small", "vendor/saved-meanwhile"


@pytest.fixture(params=[True, False], ids=["texts embedded once", "every text embedded"])
def table(request, monkeypatch):
    monkeypatch.setattr(config, "TURN_EMBED_ONCE", request.param)
    table = _Table()
    table.save(*PLACE, BEFORE)
    monkeypatch.setattr(database, "SessionLocal", table)
    return table


def _model():
    return get_system_setting(*PLACE, "no setting")


@embeds_each_text_once
async def _a_turn(chat):
    """Reads the setting twice for each of its three frames."""
    for _frame in range(3):
        yield _model(), _model()


def test_every_read_of_a_turn_is_one_query(table):
    async def scenario():
        return [frame async for frame in _a_turn(object())]

    assert asyncio.run(scenario()) == [(BEFORE, BEFORE)] * 3
    assert table.opened == 1


def test_a_reply_inside_a_turn_reads_the_turns_settings_and_leaves_them_open(table):
    async def turn():
        yield _model()
        async for frame in _a_turn(object()):
            yield frame
        yield _model()

    async def scenario():
        return [frame async for frame in reads_its_settings_once(turn())]

    assert asyncio.run(scenario()) == [BEFORE, *[(BEFORE, BEFORE)] * 3, BEFORE]
    assert table.opened == 1


@pytest.fixture
def route(monkeypatch):
    """The chat route's turn with its collaborators stood in; ``said`` is what the verdict read."""
    said = []

    @asynccontextmanager
    async def acquire(_key):
        yield

    async def no_apps(*_args, **_given):
        return False

    async def lane(*_args, **_given):
        said.append((_model(), _model()))
        return TurnLane(agent_id=42)

    class _Service:
        def __init__(self, db, workspace_id=None):
            self.db, self.workspace_id, self.streaming_handler = db, workspace_id, get_streaming_handler()

        async def stream_response_with_agent(self, **_given):
            async for first, _second in _a_turn(self):
                yield first

    monkeypatch.setattr(chat, "SessionLocal", lambda: NS(close=lambda: None, rollback=lambda: None))
    monkeypatch.setattr(chat, "ChatService", lambda _db: None)
    monkeypatch.setattr(chat, "StreamingChatService", _Service)
    monkeypatch.setattr(chat, "get_session_queue", lambda: NS(acquire=acquire))
    monkeypatch.setattr(chat, "turn_history", lambda *_args, **_given: [])
    monkeypatch.setattr(chat, "apps_skipped", no_apps)
    monkeypatch.setattr(chat, "answered_by", lambda reply, *_who: reply)
    monkeypatch.setattr(chat_turn_verdict, "auto_lane", lane)
    return NS(said=said, turn=chat._Turn(
        workspace_id="ws", chat_id="c-1", user_id=7, message=None, message_id=None,
        lane=TurnLane(agent_id=42, awaits_verdict=True), message_text="Hello", mission_mode=False, plan_mode=False,
        is_super_admin=False, page_context=None, spoken_mode=False))


def test_the_verdict_and_the_reply_of_the_chat_routes_turn_are_one_query(table, route):
    async def scenario():
        return [frame async for frame in chat._produce_turn(route.turn)]

    _the_chats_id, *reply = asyncio.run(scenario())

    assert route.said == [(BEFORE, BEFORE)] and reply == [BEFORE] * 3
    assert table.opened == 1


def test_the_turns_settings_are_loaded_off_the_event_loop(table, monkeypatch):
    load, loaded_on, loaded = snapshots._load_rows, [], threading.Event()

    def noted():
        loaded_on.append(threading.get_ident())
        rows = load()
        loaded.set()
        return rows

    monkeypatch.setattr(snapshots, "_load_rows", noted)

    @embeds_each_text_once
    async def turn(_chat):
        await asyncio.to_thread(loaded.wait, 10)  # a real turn awaits its history and its tools first
        yield _model()

    async def scenario():
        return threading.get_ident(), [frame async for frame in turn(object())]

    loop_thread, frames = asyncio.run(scenario())
    assert frames == [BEFORE]
    assert len(loaded_on) == 1 and loaded_on != [loop_thread]


def test_settings_that_could_not_be_loaded_ahead_are_loaded_by_the_first_read(table, monkeypatch):
    load, tries = snapshots._load_rows, []

    def fails_at_first():
        tries.append(True)
        if len(tries) == 1:
            raise RuntimeError("the database is away")
        return load()

    monkeypatch.setattr(snapshots, "_load_rows", fails_at_first)
    snapshot = snapshots.SettingsSnapshot()

    snapshot.load_ahead()

    assert snapshot.value(*PLACE) == BEFORE and len(tries) == 2


def test_a_turn_that_ends_does_not_wait_for_its_settings(table, monkeypatch):
    began, go_on = threading.Event(), threading.Event()

    def slow():
        began.set()
        go_on.wait(10)
        return {}

    monkeypatch.setattr(snapshots, "_load_rows", slow)
    snapshot = snapshots.SettingsSnapshot()
    loading = threading.Thread(target=snapshot.load_ahead)
    loading.start()
    assert began.wait(10)

    snapshot.close()  # returns while the load still runs

    assert loading.is_alive()
    go_on.set()
    loading.join(10)


def test_a_setting_saved_while_a_turn_runs_counts_in_the_next_turn(table):
    async def scenario():
        seen, between = [], []
        async for frame in _a_turn(object()):
            seen.append(frame[0])
            between.append((snapshots.current(), _model()))      # the reader of the frames is no part of the turn
            table.save(*PLACE, SAVED)
        return seen, between, [frame[0] async for frame in _a_turn(object())]

    this_turn, between, next_turn = asyncio.run(scenario())
    assert this_turn == [BEFORE] * 3
    assert between == [(None, BEFORE), (None, SAVED), (None, SAVED)]
    assert next_turn == [SAVED] * 3


@pytest.mark.parametrize("ends", ["read to its end", "closed early"])
def test_work_a_turn_leaves_behind_reads_the_database(table, ends):
    async def scenario():
        turn_over, left = asyncio.Event(), []

        async def afterwards():
            await turn_over.wait()
            return _model()

        @embeds_each_text_once
        async def turn(_chat):
            _model()
            left.append(asyncio.create_task(afterwards()))
            yield "first"
            yield "second"

        frames = turn(object())
        await anext(frames)
        if ends == "closed early":
            await frames.aclose()
        else:
            assert [frame async for frame in frames] == ["second"]
        table.save(*PLACE, SAVED)
        turn_over.set()
        return await left[0]

    assert asyncio.run(scenario()) == SAVED


def test_a_setting_saved_from_inside_the_turn_counts_at_its_next_read(table):
    @embeds_each_text_once
    async def turn(_chat):
        yield _model()
        table.save(*PLACE, SAVED)
        resolver.forget(*PLACE)
        yield _model()

    async def scenario():
        return [frame async for frame in turn(object())]

    assert asyncio.run(scenario()) == [BEFORE, SAVED]


def test_the_guard_reads_no_setting_when_the_turns_model_is_known(monkeypatch):
    """The default was read, a settings read, before the turn's own model was looked at."""
    asked, names = [], []

    class _Guard:
        last_fit = None

        async def check_and_compact(self, *, messages, model_name, tools, **_given):
            names.append(model_name)
            return messages, False, tools

    monkeypatch.setattr("core.context_guard.ContextGuard", _Guard)
    monkeypatch.setattr(type(config), "LLM_MODEL", property(lambda _config: asked.append(True) or "the default"))
    guard = inspect.unwrap(svc.StreamingChatService._guard_context)

    def guarded(llm_manager):
        asyncio.run(guard(NS(workspace_id=None, db=None), [], NS(llm_manager=llm_manager, agent_id=7), []))

    guarded(NS(config=NS(model="vendor/large")))
    assert (names, asked) == (["vendor/large"], [])
    guarded(NS(config=NS(model=None)))
    guarded(NS())
    assert names[1:] == ["the default", "the default"]
