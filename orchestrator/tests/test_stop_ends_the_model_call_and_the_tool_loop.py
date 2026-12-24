"""Stop ends everything the turn started.

Stop cancels the task that reads the turn. The model call and the tool loop run in tasks of their own, and they
used to carry on: more model calls, more tool calls, nothing on the screen and nothing saved. Now they end with the
turn. A tool call that has already gone out may finish, and nothing follows it.

The real ``_stream_llm_call`` and ``_stream_tool_loop``, with the model and the tools scripted. No database.
"""
from __future__ import annotations

import asyncio
import gc
import logging
from types import SimpleNamespace as NS

import pytest

from consumers.chatbot import turn_work
from consumers.chatbot.turn_errors import TurnFailed
from consumers.chatbot.turn_work import begins, ends_its_work_with_the_turn
from tests.helpers_early_lookups import until
from tests.test_prd256_fix_one_answer_on_screen import TOOLS, WS, _call, _chat_budgets, _service  # noqa: F401

ASKED = [{"role": "system", "content": "You are Auto."}, {"role": "user", "content": "Tidy the board."}]


class _Model:
    """A model that never answers: it says when it was asked and when its call was cancelled."""

    def __init__(self):
        self.asked, self.cancelled = 0, 0

    async def generate_response(self, messages, tools=None, on_delta=None):
        self.asked += 1
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


class _Tools:
    """The tool router: each call waits for ``gate``, then answers (or raises ``error``)."""

    def __init__(self, error=None):
        self.gate, self.error = asyncio.Event(), error
        self.sent, self.finished, self.cancelled = 0, 0, 0

    async def execute_and_format(self, **_given):
        self.sent += 1
        try:
            await self.gate.wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        self.finished += 1
        if self.error is not None:
            raise self.error
        return {"success": True, "llm_context": "done", "raw_result": {"status": "done"}}


def _two_calls():
    """A model reply that asks for two different actions."""
    calls = [{**_call(action), "id": action} for action in ("platform_update_task", "platform_create_task")]
    return NS(content="", tool_calls=calls, reasoning=None, streamed=False, finish_reason="tool_calls", usage=None)


async def _read(frames):
    async for _frame in frames:
        pass


def _loop(svc, model):
    runtime = NS(llm_manager=model, agent_id=322, workspace_id=WS, metadata=NS(name="Auto"))
    return svc._stream_tool_loop(_two_calls(), list(ASKED), runtime, {}, TOOLS, prefetched=[])


async def _stopped(reading):
    reading.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reading


async def _nothing_runs(svc):
    await until(lambda: not any(work.running for work in svc._turn_work))


def test_stop_cancels_the_model_call():
    async def scenario():
        svc, model = _service(True), _Model()
        reading = asyncio.create_task(_read(svc._stream_llm_call(model, list(ASKED), TOOLS)))
        await until(lambda: model.asked)
        await _stopped(reading)
        assert model.cancelled == 1                      # already, when the turn has ended

    asyncio.run(scenario())


def test_a_tool_call_that_is_out_finishes_and_nothing_follows_it():
    async def scenario():
        svc, model, tools = _service(True), _Model(), _Tools()
        svc.tool_router = tools
        reading = asyncio.create_task(_read(_loop(svc, model)))
        await until(lambda: tools.sent)
        await _stopped(reading)
        assert (tools.finished, tools.cancelled) == (0, 0)

        tools.gate.set()
        await _nothing_runs(svc)
        assert (tools.sent, tools.finished) == (1, 1)    # the second action was never sent
        assert model.asked == 0                          # and no further round was asked for

    asyncio.run(scenario())


def test_a_tool_call_that_fails_after_stop_starts_no_other(caplog):
    async def scenario():
        svc, model, tools = _service(True), _Model(), _Tools(error=RuntimeError("the app refused"))
        svc.tool_router = tools
        reading = asyncio.create_task(_read(_loop(svc, model)))
        await until(lambda: tools.sent)
        await _stopped(reading)
        tools.gate.set()
        await _nothing_runs(svc)
        assert (tools.sent, model.asked) == (1, 0)

    with caplog.at_level(logging.WARNING, logger=turn_work.logger.name):
        asyncio.run(scenario())
    assert any("failed after Stop" in record.getMessage() for record in caplog.records)


def test_a_tool_call_that_never_ends_is_cancelled_in_the_end(monkeypatch):
    monkeypatch.setattr(turn_work, "CALL_OUT_SECONDS", 0.02)

    async def scenario():
        svc, model, tools = _service(True), _Model(), _Tools()
        svc.tool_router = tools
        reading = asyncio.create_task(_read(_loop(svc, model)))
        await until(lambda: tools.sent)
        await _stopped(reading)
        await _nothing_runs(svc)
        assert (tools.sent, tools.cancelled, model.asked) == (1, 1, 0)

    asyncio.run(scenario())


def test_stop_between_two_rounds_cancels_the_next_model_call():
    async def scenario():
        svc, model, tools = _service(True), _Model(), _Tools()
        svc.tool_router = tools
        tools.gate.set()
        reading = asyncio.create_task(_read(_loop(svc, model)))
        await until(lambda: model.asked)
        await _stopped(reading)
        assert (tools.sent, model.asked, model.cancelled) == (2, 1, 1)

    asyncio.run(scenario())


def test_a_turn_closed_while_it_waits_for_its_reader_leaves_nothing_running():
    """Closed at a frame, a turn gets no cancellation: what it started is stopped all the same."""
    cancelled = []

    async def work():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    @ends_its_work_with_the_turn
    async def turn(chat):
        begins(chat, "a call", work())
        await asyncio.sleep(0)
        yield "a frame"

    async def scenario():
        chat = NS()
        frames = turn(chat)
        assert await anext(frames) == "a frame"
        await frames.aclose()
        assert cancelled == [True] and not chat._turn_work[0].running

    asyncio.run(scenario())


def test_the_chats_turn_is_one_that_ends_its_work():
    from consumers.chatbot.service import StreamingChatService

    names, turn = [], StreamingChatService.stream_response_with_agent
    while turn is not None:
        names.append(turn.__code__.co_qualname)
        turn = getattr(turn, "__wrapped__", None)
    assert "ends_its_work_with_the_turn.<locals>.wrapped" in names


def test_a_failure_nobody_waited_for_is_logged(caplog):
    async def breaks():
        raise RuntimeError("the pool is full")

    async def scenario():
        work = begins(NS(), "the tool loop", breaks())
        await until(lambda: not work.running)
        await work.stop()

    with caplog.at_level(logging.WARNING, logger=turn_work.logger.name):
        asyncio.run(scenario())
    assert [record.getMessage() for record in caplog.records] == ["[turn-work] the tool loop failed as the turn ended"]


def test_a_round_that_fails_is_not_logged_as_the_turn_ending(caplog):
    """The turn goes on and says what failed: only its own error line is written."""
    class _Refuses:
        async def generate_response(self, messages, tools=None, on_delta=None):
            raise RuntimeError("the provider refused")

    async def scenario():
        svc, tools = _service(True), _Tools()
        svc.tool_router = tools
        tools.gate.set()
        with pytest.raises(TurnFailed):
            await _read(_loop(svc, _Refuses()))

    with caplog.at_level(logging.WARNING):
        asyncio.run(scenario())
    assert any("Tool loop failed" in record.getMessage() for record in caplog.records)
    assert not [record for record in caplog.records if record.name == turn_work.logger.name]


def test_a_call_that_is_out_when_its_loop_closes_is_let_go():
    """A voice turn has an event loop of its own, which closes soon after it. The call must not be kept for good:
    what it holds (its database session) is given back."""
    given_back = []

    async def call():
        try:
            await asyncio.Event().wait()
        finally:
            given_back.append(True)

    async def turn():
        async def work():
            await begun.sends_out(call)

        begun = begins(NS(), "the tool loop", work())
        await until(lambda: begun._calls_out)
        await begun.stop()
        assert begun.running

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(turn())
    finally:
        loop.close()
    gc.collect()
    assert given_back == [True]
