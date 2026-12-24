"""A chat turn reads the system settings in one query (``consumers.chatbot.turn_embeddings``).

* Every settings read of a turn, over all its frames, is answered from one load, whether or not
  ``TURN_EMBED_ONCE`` is on.
* Whoever reads the frames sees no snapshot between them, and the next turn loads again, so a
  setting saved while a turn ran counts there.
* Work the turn leaves behind reads the database.
* A setting saved from inside the turn counts at the turn's next read (``resolver.forget``).

The table is a real one, in memory.
"""
from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace as NS

import pytest

import core.database.database as database
from config import config
from consumers.chatbot import service as svc
from consumers.chatbot.turn_embeddings import embeds_each_text_once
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
