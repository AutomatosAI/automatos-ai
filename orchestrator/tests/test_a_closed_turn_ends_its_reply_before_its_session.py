"""A chat turn that is closed early ends its reply before it closes its database session.

A Stop closes the turn (``api.chat._produce_turn``) while it stands at one of its frames. The reply
inside it is a generator with clean-up of its own, which still uses the turn's session. Nothing closed
that generator, so its clean-up ran whenever Python got to it, after the session had been closed. A
spoken turn puts one more generator around the reply, and the chat service's own entry puts several
(the reply's id, the screen, the model, the timing, the settings): each closes the one inside it. No
model, no database.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, nullcontext
from types import SimpleNamespace as NS

import pytest

from api import chat
from api.chat_dispatch import TurnLane
from consumers.chatbot.service import StreamingChatService
from consumers.chatbot.streaming import get_streaming_handler


class _RealEntry(StreamingChatService):
    """The chat service with its own entry and everything that wraps a turn; only what they reach for is bare."""

    def __init__(self) -> None:
        self.db, self.workspace_id, self.chat_service = None, None, None
        self.widget_mode, self.widget_scopes, self.widget_team, self.widget_agent_lock = False, (), None, None
        self.streaming_handler = get_streaming_handler()

    def _hidden_action_scope(self, agent_id):
        return nullcontext()


def _the_turn_inside_every_wrapper():
    """The cell in which the innermost wrapper of the real turn holds the turn itself."""
    wrapper = StreamingChatService._stream_response_with_agent_scoped
    while hasattr(wrapper.__wrapped__, "__wrapped__"):
        wrapper = wrapper.__wrapped__
    return wrapper.__closure__[wrapper.__code__.co_freevars.index("turn")]


class _Service:
    """Its reply sends frames for as long as it is read, and takes a moment to clean up."""

    def __init__(self, happened) -> None:
        self.streaming_handler, self._happened = get_streaming_handler(), happened

    async def stream_response_with_agent(self, **_given):
        try:
            while True:
                yield self.streaming_handler.format_aisdk_text("The board is clear. ")
        finally:
            await asyncio.sleep(0)
            self._happened.append("reply ended")


@pytest.fixture
def happened(monkeypatch):
    """What happened, in order, on a turn over stand-ins."""
    happened = []

    @asynccontextmanager
    async def acquire(_key):
        yield

    async def no_apps(*_args, **_given):
        return False

    monkeypatch.setattr(chat, "SessionLocal", lambda: NS(close=lambda: happened.append("session closed")))
    monkeypatch.setattr(chat, "ChatService", lambda _db: None)
    monkeypatch.setattr(chat, "StreamingChatService", lambda _db, workspace_id=None: _Service(happened))
    monkeypatch.setattr(chat, "get_session_queue", lambda: NS(acquire=acquire))
    monkeypatch.setattr(chat, "turn_history", lambda *_args, **_given: [])
    monkeypatch.setattr(chat, "apps_skipped", no_apps)
    return happened


def _turn(spoken):
    return chat._Turn(workspace_id="ws", chat_id="c-1", user_id=7, message=None, message_id=None,
                      lane=TurnLane(agent_id=42), message_text="Anything blocked?", mission_mode=False,
                      plan_mode=False, is_super_admin=False, page_context=None, spoken_mode=spoken)


@pytest.mark.parametrize("spoken", [False, True], ids=["typed", "spoken"])
def test_a_turn_closed_at_a_frame_ends_its_reply_and_then_its_session(happened, spoken):
    async def scenario():
        frames = chat._produce_turn(_turn(spoken))
        assert "The board is clear." in await anext(frames)
        await frames.aclose()
        return list(happened)

    assert asyncio.run(scenario()) == ["reply ended", "session closed"]


@pytest.mark.parametrize("spoken", [False, True], ids=["typed", "spoken"])
def test_a_reply_inside_the_services_own_wrappers_ends_before_the_session_too(happened, monkeypatch, spoken):
    async def innermost(service, *_args, **_given):
        try:
            while True:
                yield service.streaming_handler.format_aisdk_text("The board is clear. ")
        finally:
            await asyncio.sleep(0)
            happened.append("reply ended")

    monkeypatch.setattr(_the_turn_inside_every_wrapper(), "cell_contents", innermost)
    monkeypatch.setattr(chat, "StreamingChatService", lambda _db, workspace_id=None: _RealEntry())

    async def scenario():
        frames = chat._produce_turn(_turn(spoken))
        assert "The board is clear." in await anext(frames)
        await frames.aclose()
        return list(happened)

    assert asyncio.run(scenario()) == ["reply ended", "session closed"]


def test_who_drives_a_turn_is_not_written_to_the_log_at_info(caplog):
    with caplog.at_level(logging.INFO, logger=chat.logger.name):
        assert chat._is_super_admin(NS(user=NS(id=7, system_role="super_admin"))) is True
        assert chat._is_super_admin(NS(user=NS(id=8, system_role="user"))) is False

    assert caplog.records == []
