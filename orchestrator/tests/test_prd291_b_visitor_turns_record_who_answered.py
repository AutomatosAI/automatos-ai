"""PRD-291 Wave 3 (US-310, D28): a widget conversation and a phone call record the agent that answered them.

A chat in the app already records its answering agent on the chat's ``last_context``
(``services.chat_answered_by``, US-306). A widget visitor's turn (``api.widgets.chat._turn_chunks``) and a
phone call's turn (``api.voice_retell._start_spoken_turn``) run the same streaming service, and now wrap its
reply the same way:

* **A widget turn** passes its frames through unchanged, then hands over one record with the conversation's
  workspace (the key's), its chat and the agent that answered.
* **An opener is not an answer.** A proactive opener (the agent speaks first, unasked, on page load) records
  nothing; the same turn from a visitor does.
* **A failed widget turn** (the streaming handler's own error line, then a normal end) records nothing.
* **A phone turn** passes its frames through unchanged, then hands over one record with the binding's
  workspace, its chat and the turn's agent.
* **A phone turn closed early** (the caller talks over the agent) closes the reply it wraps and records nothing.

DB-free: the streaming service and ``SessionLocal`` are stand-ins (``_Sessions`` records what each session it
makes was asked to write). ``best_effort.drain`` waits for the handed-over writes before an assertion.

Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

import api.voice_retell as voice
import api.widgets.chat as widget
import consumers.chatbot as chatbot
import modules.voice.call_binding as call_binding
from api.widgets.auth import WidgetAuthContext
from core import best_effort
from modules.voice.call_binding import CallBinding
from tests.test_prd291_a_chat_records_who_answered import DRAIN_S, FRAMES, HANDLER, _Sessions

WS = uuid.UUID("6a0f3c1e-2b4d-4e8f-9a1b-0291c0a70b01")
CHAT_ID = "6a0f3c1e-2b4d-4e8f-9a1b-0291c0a7b0c1"
WIDGET_AGENT, PHONE_AGENT = 52, 63
FAILED_FRAMES = (HANDLER.format_aisdk_text("Let me look."),
                 HANDLER.format_aisdk_error("The model could not answer.", code="model_error"))


def _replying(frames, closed=None):
    """A streaming service class whose reply is ``frames``; ``closed`` hears when the reply is closed."""

    class _Streams:
        _before_model_call = tool_router = None  # a phone call's bridge holds both; this reply calls neither

        def __init__(self, db, **kwargs):
            self.db = db

        async def stream_response_with_agent(self, **kwargs):
            try:
                for frame in frames:
                    yield frame
            finally:
                if closed is not None:
                    closed.append("reply closed")

    return _Streams


async def _drain(stream):
    return [frame async for frame in stream]


def _recorded(sessions):
    return [(record["ws"], record["chat"], record["agent"]) for record in sessions.records]


# --------------------------------------------------------------------------- a widget conversation


@pytest.fixture
def widget_sessions(monkeypatch):
    """``api.widgets.chat`` with its own ``SessionLocal`` (the turn's stream session and the record's) a
    recording stand-in."""
    sessions = _Sessions()
    monkeypatch.setattr(widget, "SessionLocal", sessions)
    return sessions


def _widget_turn(frames, *, proactive=False):
    auth = WidgetAuthContext(workspace_id=WS, api_key_id=uuid.uuid4(), permissions=["chat"])
    call = widget._TurnCall(chat_id=CHAT_ID, messages=[], agent_id=WIDGET_AGENT, user_id=1, team=None,
                            is_proactive=proactive)
    got = asyncio.run(_drain(widget._turn_chunks(_replying(frames), auth, call)))
    assert best_effort.drain(DRAIN_S)
    return got


def test_a_widget_turn_passes_its_frames_through_and_records_its_agent(widget_sessions):
    got = _widget_turn(FRAMES)

    assert tuple(got) == FRAMES
    assert _recorded(widget_sessions) == [(str(WS), CHAT_ID, WIDGET_AGENT)]


def test_an_opener_records_nothing_and_a_visitors_turn_does(widget_sessions):
    """``is_proactive``: a known opener trigger with a page context (``_run_vertical_plugin``). The opener's
    frames still all go out; only a visitor's turn is an answer."""
    opener = _widget_turn(FRAMES, proactive=True)

    assert tuple(opener) == FRAMES and widget_sessions.records == []

    _widget_turn(FRAMES, proactive=False)

    assert _recorded(widget_sessions) == [(str(WS), CHAT_ID, WIDGET_AGENT)]


def test_a_widget_turn_that_sent_the_handlers_error_line_records_nothing(widget_sessions):
    """The streaming service catches its own failure, sends one error line and ends normally (widget mode
    too); the wrap sees the raw line before the widget's SSE translation drops it."""
    failed = _widget_turn(FAILED_FRAMES)

    assert tuple(failed) == FAILED_FRAMES and widget_sessions.records == []

    _widget_turn(FRAMES)  # the same turn without the error line is recorded

    assert _recorded(widget_sessions) == [(str(WS), CHAT_ID, WIDGET_AGENT)]


# --------------------------------------------------------------------------- a phone call


@pytest.fixture
def phone(monkeypatch):
    """``api.voice_retell._start_spoken_turn`` with its collaborators stood in: no saved history, the call
    names ``PHONE_AGENT``, and ``SessionLocal`` records what the turn's record writes."""
    sessions = _Sessions()

    class _Chats:
        def __init__(self, db):
            self.db = db

        def get_messages_by_chat_id(self, chat_id):
            return []

    monkeypatch.setattr(chatbot, "ChatService", _Chats)
    monkeypatch.setattr(call_binding, "upsert_voice_user_message", lambda db, **kwargs: None)
    monkeypatch.setattr(voice, "named_call_agent", lambda db, workspace_id, agent_id: PHONE_AGENT)
    monkeypatch.setattr(voice, "SessionLocal", sessions)
    binding = CallBinding(chat_id=CHAT_ID, user_id=7, workspace_id=str(WS), bound=True)

    def start(frames, closed=None):
        monkeypatch.setattr(chatbot, "StreamingChatService", _replying(frames, closed))
        ask = NS(user_text="Is the board clear?", agent_id=None)
        return voice._start_spoken_turn(MagicMock(), ask, binding, voice._TurnWork())

    return NS(sessions=sessions, start=start)


def test_a_phone_turn_passes_its_frames_through_and_records_its_agent(phone):
    got = asyncio.run(_drain(phone.start(FRAMES)))

    assert best_effort.drain(DRAIN_S)
    assert tuple(got) == FRAMES
    assert _recorded(phone.sessions) == [(str(WS), CHAT_ID, PHONE_AGENT)]


def test_a_phone_turn_closed_early_closes_its_reply_and_records_nothing(phone):
    """The caller talks over the agent: the turn's stream is closed after its first frame."""
    closed = []

    async def stop_after_the_first_frame():
        stream = phone.start(FRAMES, closed)
        first = await stream.__anext__()
        await stream.aclose()
        return first, list(closed)  # what had run by the time aclose() returned

    first, closed_by_then = asyncio.run(stop_after_the_first_frame())

    assert best_effort.drain(DRAIN_S)
    assert first == FRAMES[0] and closed_by_then == ["reply closed"]
    assert phone.sessions.records == []

    asyncio.run(_drain(phone.start(FRAMES)))  # the same turn heard to its end is recorded
    assert best_effort.drain(DRAIN_S)
    assert _recorded(phone.sessions) == [(str(WS), CHAT_ID, PHONE_AGENT)]
