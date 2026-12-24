"""What a voice turn left running finishes before the turn's loop stops.

An Auto Live turn runs on a thread and an event loop of its own (``api.voice_retell``). When the
caller hung up or spoke over Auto, that loop stopped two seconds later, whatever still ran on it:
an email being sent was dropped half way, and so was a memory still being stored after a reply.

* Work the turn left running finishes, however the turn ended, then the loop and its thread end.
* Work that never ends is cancelled after ``_WORK_LEFT_SECONDS``, and the thread still ends.
* The writer of tool signals waits for the next signal for as long as its loop runs. The thread does not
  wait for it as for work: the signals are written, then it ends.
* Once the turn is over its tool loop begins nothing new: a tool call already out finishes, on the turn's
  open session, and no model call or tool call follows it. A model call already out is cancelled.

The bridge, its thread and its loop are the real ones. The turn is a fake, or the real one around a fake
chat service that runs its tool loop in a task, as the real service does.
"""
from __future__ import annotations

import asyncio
import threading
from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

import api.chat as chat_api
import api.voice_retell as voice
import consumers.chatbot as chatbot
import modules.voice.call_binding as call_binding
from modules.tools.discovery.signal_recorder import ToolSignal, ToolSignalRecorder
from modules.voice.providers.retell import RetellLLMRequest

GRACE = 0.05
WORK = 0.4  # longer than the grace the loop used to stop after
WAIT = 5.0


@pytest.fixture(autouse=True)
def _a_short_grace(monkeypatch):
    monkeypatch.setattr(voice, "_WORKER_STOP_GRACE_SECONDS", GRACE)


def _a_turn_that_leaves(monkeypatch, work, *, parks: bool) -> NS:
    """The bridge's inner turn, faked: it starts ``work(seen)`` in a task and says one frame. It then
    waits, as a turn does on its tool call, or ends."""
    seen = NS(thread=None, task=None, finished=threading.Event(), cut=threading.Event())

    async def turn(req):
        seen.thread = threading.current_thread()
        seen.task = asyncio.create_task(work(seen))
        yield {"response_id": req.response_id, "content": "On it.", "content_complete": False}
        if parks:
            await asyncio.Event().wait()

    monkeypatch.setattr(voice, "_agent_retell_stream_inner", turn)
    return seen


def _one_frame_then_the_end(*, hangs_up: bool) -> None:
    """Hear one frame, then hang up, or listen until the turn ends."""
    req = RetellLLMRequest(
        response_id=1, user_text="send it", interaction_type="response_required",
        workspace_id="ws-9", agent_id=None, call_id="call_work_left",
    )

    async def call():
        stream = voice._agent_retell_stream(req)
        while not (frame := await stream.__anext__()).get("content"):
            pass  # where the turn landed: not a frame Auto speaks
        assert frame["content"] == "On it."
        if hangs_up:
            await stream.aclose()
        else:
            assert [frame async for frame in stream] == []

    asyncio.run(call())


def _ended(thread: threading.Thread) -> bool:
    thread.join(WAIT)
    return not thread.is_alive()


@pytest.mark.parametrize("hangs_up", [True, False])
def test_a_call_already_out_finishes_and_then_the_thread_ends(monkeypatch, hangs_up):
    async def an_email_being_sent(seen):
        await asyncio.sleep(WORK)
        seen.finished.set()

    seen = _a_turn_that_leaves(monkeypatch, an_email_being_sent, parks=hangs_up)

    _one_frame_then_the_end(hangs_up=hangs_up)

    assert seen.finished.wait(WAIT), "the loop stopped under a call that was already out"
    assert _ended(seen.thread)


def test_work_that_never_ends_is_cancelled_and_the_thread_ends(monkeypatch):
    monkeypatch.setattr(voice, "_WORK_LEFT_SECONDS", 0.1)

    async def never_ends(seen):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            seen.cut.set()
            raise

    seen = _a_turn_that_leaves(monkeypatch, never_ends, parks=True)

    _one_frame_then_the_end(hangs_up=True)

    assert seen.cut.wait(WAIT), "it is told to stop, so it can close what it holds"
    assert _ended(seen.thread)


# --------------------------------------------------------------------------- the writer of tool signals


@pytest.mark.parametrize("hangs_up", [True, False])
def test_the_thread_does_not_wait_for_the_writer_of_tool_signals(monkeypatch, caplog, hangs_up):
    monkeypatch.setattr(voice.config, "TOOL_SIGNAL_RECORDER_ENABLED", True)
    monkeypatch.setattr(voice.config, "TOOL_SIGNAL_FLUSH_INTERVAL_SECONDS", 0.2)
    recorder, written = ToolSignalRecorder(), []

    async def flush(batch):
        written.extend(signal.action_name for signal in batch)

    monkeypatch.setattr(recorder, "_flush", flush)

    async def a_tool_call(seen):
        recorder.record(ToolSignal(action_name="read_board", success=True))

    seen = _a_turn_that_leaves(monkeypatch, a_tool_call, parks=hangs_up)

    _one_frame_then_the_end(hangs_up=hangs_up)

    assert _ended(seen.thread), "the thread waited for a task that never ends"
    assert written == ["read_board"], "what the turn recorded is written before its loop stops"
    assert "voice_turn_work_cut" not in caplog.text


# --------------------------------------------------------------------------- the turn's tool loop


def _a_turn_with_a_tool_loop(monkeypatch, tool_loop) -> NS:
    """The real turn around a fake chat service, which runs ``tool_loop(service, seen)`` in a task and
    says "On it." once that sets ``seen.under_way``. ``seen.events`` is what happened, in order."""
    seen = NS(events=[], thread=None, under_way=None)

    class _Router:
        async def execute_and_format(self, *, tool_name):
            seen.events.append(f"{tool_name} begins")
            seen.under_way.set()
            await asyncio.sleep(WORK)
            seen.events.append(f"{tool_name} ends")

    class _Service:
        def __init__(self, db, workspace_id=None):
            self.tool_router = _Router()

        def _before_model_call(self):
            seen.events.append("model call")

        async def stream_response_with_agent(self, **kwargs):
            seen.thread, seen.under_way = threading.current_thread(), asyncio.Event()
            loop = asyncio.create_task(tool_loop(self, seen))
            await seen.under_way.wait()
            yield '0:"On it."'
            await asyncio.wait({loop})

    @contextmanager
    def session():
        try:
            yield MagicMock()
        finally:
            seen.events.append("session closed")

    binding = call_binding.CallBinding(chat_id="chat-9", user_id=7, workspace_id="ws-9", bound=True)
    monkeypatch.setattr(voice.config, "VOICE_LIVE_SPEECH_UNITS", False)
    monkeypatch.setattr(voice, "get_db_session", session)
    monkeypatch.setattr(voice, "SessionLocal", MagicMock)
    monkeypatch.setattr(voice, "named_call_agent", lambda db, workspace_id, agent_id: 1)
    monkeypatch.setattr(chat_api, "get_default_agent_id", lambda db, workspace_id: 1)
    monkeypatch.setattr(call_binding, "resolve_call_binding", lambda db, **kwargs: binding)
    monkeypatch.setattr(call_binding, "upsert_voice_user_message", lambda db, **kwargs: None)
    monkeypatch.setattr(chatbot, "ChatService", lambda db: NS(get_messages_by_chat_id=lambda chat_id: []))
    monkeypatch.setattr(chatbot, "StreamingChatService", _Service)
    return seen


@pytest.mark.parametrize("next_step", ["tool call", "model call"])
def test_nothing_new_begins_after_the_tool_call_already_out(monkeypatch, next_step):
    async def two_steps(service, seen):
        service._before_model_call()
        await service.tool_router.execute_and_format(tool_name="send_first")
        if next_step == "model call":
            service._before_model_call()
        await service.tool_router.execute_and_format(tool_name="send_second")

    seen = _a_turn_with_a_tool_loop(monkeypatch, two_steps)

    _one_frame_then_the_end(hangs_up=True)

    assert _ended(seen.thread)
    assert seen.events == ["model call", "send_first begins", "send_first ends", "session closed"]


def test_a_model_call_already_out_is_cancelled_when_the_turn_ends(monkeypatch):
    async def a_long_model_call(service, seen):
        service._before_model_call()
        seen.under_way.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            seen.events.append("model call cancelled")
            raise

    seen = _a_turn_with_a_tool_loop(monkeypatch, a_long_model_call)

    _one_frame_then_the_end(hangs_up=True)

    assert _ended(seen.thread)
    assert seen.events == ["model call", "model call cancelled", "session closed"]
