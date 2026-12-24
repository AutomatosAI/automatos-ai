"""AutoBrain's model call no longer stands before everything else a turn does.

A typed turn with no agent chosen was classified inside the request: nothing was sent, and nothing else was
done, until the classifier's model had answered. The route now answers once the person's message is saved,
and the turn asks for the verdict under the chat's lock (``api.chat_turn_verdict``), with Auto's activation
running beside it. Through the real ``_produce_turn``:

* the chat's id is the first frame, sent before the verdict is asked for, so Stop can reach a new chat;
* the activation runs while the classifier waits, and the turn starts once both are done;
* the conversation is read once, and the classifier is told its length and the message before this one;
* the verdict the response's headers carried is a frame, ``auto-verdict``;
* what the classifier notes for the turn in a context variable is still there when the turn runs;
* Stop during the verdict ends the classifier and the activation, and closes both sessions;
* an activation that fails early leaves the turn a clean session and is not the turn's failure;
* a failure before the reply (the conversation's read, the verdict) is told in one plain sentence;
* a chosen agent's turn asks nothing of this and sends no extra frame.

Through the real route: a refusal still has its status code and starts no turn, the message is saved before
the agent is looked for, and none of the request's database work runs on the event loop.

DB-free: no database, model, Redis or socket.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from contextlib import asynccontextmanager
from contextvars import ContextVar
from types import SimpleNamespace as NS

import pytest
from fastapi import HTTPException

from api import chat, chat_turn_verdict
from api.chat_dispatch import TurnLane
from api.chat_models import ChatRequest
from consumers.chatbot.auto import Action, Complexity, ComplexityAssessment
from consumers.chatbot.streaming import StreamingHandler
from consumers.chatbot.turn_errors import UNFINISHED
from services.chat_turns import TurnRegistry, run_detached_turn

WS = "6a0f3c1e-2b4d-4e8f-9a1b-0e2d1c700001"
CHAT_ID = "6a0f3c1e-2b4d-4e8f-9a1b-0e2d1c70c4a7"
AUTO = 11
CHOSEN = 23
ASKED = "Compare the two suppliers"
EARLIER = "Which suppliers do we have?"
SOON_S = 2
HISTORY = tuple({"role": role, "parts": [{"type": "text", "text": said}]}
                for role, said in (("user", EARLIER), ("assistant", "Two."), ("user", ASKED)))
VERDICT = ComplexityAssessment(complexity=Complexity.CELL, action=Action.RESPOND, reasoning="the model said so",
                               confidence=0.876, needs_memory=True, tool_hints=["email"])
_NOTE: ContextVar[str] = ContextVar("a_note_for_the_turn", default="none")


class _Session:
    def __init__(self) -> None:
        self.rolled_back, self.closed = 0, False

    def rollback(self) -> None:
        self.rolled_back += 1

    def close(self) -> None:
        self.closed = True


class _Factory:
    """The agent factory: ``activate`` is what its activation does."""

    def __init__(self) -> None:
        self.asked, self.done, self.cancelled = [], asyncio.Event(), False

    async def activate(self):
        return NS(agent_id=AUTO)

    async def activate_agent(self, agent_id, workspace_id=None):
        self.asked.append((agent_id, workspace_id))
        try:
            ready = await self.activate()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        self.done.set()
        return ready


@pytest.fixture
def world(monkeypatch):
    """The turn's collaborators. ``classify`` is what AutoBrain's lane does; everything asked is kept."""
    seen = NS(sessions=[], reads=0, classified=[], turns=[], factory=_Factory(), notes=[])

    async def classify(**kwargs):
        return TurnLane(agent_id=AUTO, assessment=VERDICT)

    seen.classify = classify

    class _Service:
        def __init__(self, db, workspace_id=None):
            self.db, self.workspace_id = db, workspace_id
            self.streaming_handler, self.agent_factory = StreamingHandler(), seen.factory

        async def stream_response_with_agent(self, **kwargs):
            seen.turns.append(kwargs)
            seen.notes.append(_NOTE.get())
            yield self.streaming_handler.format_aisdk_text("Done.")

    class _Queue:
        @asynccontextmanager
        async def acquire(self, key):
            yield

    def open_session():
        seen.sessions.append(_Session())
        return seen.sessions[-1]

    def read(*args, **kwargs):
        seen.reads += 1
        return list(HISTORY)

    async def lane(db, workspace_id, **kwargs):
        seen.classified.append((db, workspace_id, kwargs))
        return await seen.classify(**kwargs)

    monkeypatch.setattr(chat, "StreamingChatService", _Service)
    monkeypatch.setattr(chat, "SessionLocal", open_session)
    monkeypatch.setattr(chat, "get_session_queue", lambda: _Queue())
    monkeypatch.setattr(chat, "ChatService", lambda db: NS(db=db))
    monkeypatch.setattr(chat, "turn_history", read)
    monkeypatch.setattr(chat, "answered_by", lambda reply, *who: reply)  # its record is another test's
    monkeypatch.setattr(chat_turn_verdict, "auto_lane", lane)
    return seen


def _turn(**over) -> chat._Turn:
    given = {"workspace_id": WS, "chat_id": CHAT_ID, "user_id": 7, "message": None, "message_id": "m-3",
             "lane": TurnLane(agent_id=AUTO, awaits_verdict=True), "message_text": ASKED, "mission_mode": False,
             "plan_mode": False, "is_super_admin": False, "page_context": None, "spoken_mode": False}
    return chat._Turn(**{**given, **over})


async def _frames_of(turn) -> list:
    return [json.loads(frame[2:]) async for frame in chat._produce_turn(turn)]


def _run(turn) -> list:
    return asyncio.run(asyncio.wait_for(_frames_of(turn), SOON_S))


# --------------------------------------------------------------------------- the turn


def test_the_chats_id_is_sent_before_the_verdict_is_asked_for(world):
    async def first_frame():
        frames = chat._produce_turn(_turn())
        first = json.loads((await frames.__anext__())[2:])
        asked = list(world.classified)
        await frames.aclose()
        return first, asked

    first, asked = asyncio.run(first_frame())

    assert (first["type"], first["chatId"]) == ("chat-id", CHAT_ID)
    assert asked == []


def test_the_agent_is_activated_while_the_classifier_waits_for_its_model(world):
    async def classify(**kwargs):
        await world.factory.done.wait()  # one after the other, this never ends
        return TurnLane(agent_id=AUTO, assessment=VERDICT)

    world.classify = classify

    _run(_turn())

    assert world.factory.asked == [(AUTO, WS)]
    assert len(world.turns) == 1


def test_the_turn_starts_once_the_activation_has_ended_too(world):
    async def slow():
        await asyncio.sleep(0.05)
        assert world.turns == []
        return NS(agent_id=AUTO)

    world.factory.activate = slow

    _run(_turn())

    assert world.factory.done.is_set() and len(world.turns) == 1


def test_the_conversation_is_read_once_and_the_classifier_is_told_of_it(world):
    _run(_turn())

    (_, workspace_id, asked), = world.classified
    assert world.reads == 1
    assert (workspace_id, asked["auto_agent_id"], asked["message_text"]) == (WS, AUTO, ASKED)
    assert (asked["history_length"], asked["before"]) == (len(HISTORY), EARLIER)
    assert world.turns[0]["messages"] == list(HISTORY)


def test_the_verdict_is_a_frame_with_what_the_headers_said(world):
    frames = _run(_turn())

    verdict, = [frame for frame in frames if isinstance(frame, dict) and frame.get("type") == "auto-verdict"]
    assert verdict["data"] == {"complexity": "cell", "action": "respond", "confidence": 0.88, "needs_memory": True,
                               "tool_hints": ["email"]}
    assert world.turns[0]["complexity_assessment"] is VERDICT


def test_a_turn_with_no_verdict_sends_no_verdict_frame(world):
    async def classify(**kwargs):
        return TurnLane(agent_id=AUTO)

    world.classify = classify

    frames = _run(_turn())

    assert [frame["type"] for frame in frames if isinstance(frame, dict)] == ["chat-id"]


def test_what_the_classifier_notes_for_the_turn_reaches_the_turn(world):
    async def classify(**kwargs):
        _NOTE.set("hand card 12 to Sam")
        return TurnLane(agent_id=AUTO, assessment=VERDICT)

    world.classify = classify

    _run(_turn())

    assert world.notes == ["hand card 12 to Sam"]


def test_the_model_for_dashboards_named_by_the_route_is_kept(world):
    model = NS(name="the model for dashboards")

    _run(_turn(lane=TurnLane(agent_id=AUTO, awaits_verdict=True, dashboards_model=model)))

    assert world.turns[0]["dashboards_model"] is model


def test_the_classifier_reads_on_a_session_of_its_own_and_both_are_closed(world):
    _run(_turn())

    turns, classifiers = world.sessions
    assert world.classified[0][0] is classifiers
    assert turns.closed and classifiers.closed
    assert turns.rolled_back == 0


def test_a_stop_during_the_verdict_ends_the_classifier_and_the_activation(world):
    classifying = NS(started=None, cancelled=False)

    async def classify(**kwargs):
        classifying.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            classifying.cancelled = True
            raise

    async def activate():
        await asyncio.Event().wait()

    world.classify, world.factory.activate = classify, activate

    async def scenario():
        classifying.started = asyncio.Event()
        turn = asyncio.create_task(_frames_of(_turn()))
        await asyncio.wait_for(classifying.started.wait(), SOON_S)
        await asyncio.sleep(0)  # the activation is under way too
        turn.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(turn, SOON_S)
        return turn.cancelled()

    assert asyncio.run(scenario()) is True
    assert classifying.cancelled and world.factory.cancelled
    assert world.turns == []
    assert [session.closed for session in world.sessions] == [True, True]


@pytest.mark.parametrize("fails", ["raises", "finds no agent"])
def test_an_early_activation_that_fails_leaves_the_turn_a_clean_session(world, fails):
    async def activate():
        if fails == "raises":
            raise RuntimeError("the agent's row could not be read")
        return None

    world.factory.activate = activate

    _run(_turn())

    assert world.sessions[0].rolled_back == 1
    assert len(world.turns) == 1, "the turn activates the agent itself, and says there what went wrong"


@pytest.mark.parametrize("fails", ["the conversation's read", "the verdict"])
def test_a_failure_before_the_reply_is_told_in_plain_words(world, monkeypatch, fails):
    refused = "relation does not exist [SQL: SELECT agents.name FROM agents]"

    def read(*args, **kwargs):
        raise RuntimeError(refused)

    async def classify(**kwargs):
        raise RuntimeError(refused)

    if fails == "the verdict":
        world.classify = classify
    else:
        monkeypatch.setattr(chat, "turn_history", read)
    registry, ended = TurnRegistry(), []
    registry._redis_resolved = True  # no Redis

    async def on_complete(**how):
        ended.append(how)

    async def scenario():
        stream = run_detached_turn(chat_id=CHAT_ID, produce=lambda: chat._produce_turn(_turn()),
                                   on_complete=on_complete, registry=registry)
        frames = [frame async for frame in stream]
        await asyncio.sleep(0.02)  # the hook runs just after the stream's end
        return frames

    frames = asyncio.run(asyncio.wait_for(scenario(), SOON_S))

    assert json.loads(frames[-1].removeprefix("e:")) == {"message": str(UNFINISHED.message)}
    assert "SELECT" not in "".join(frames)
    assert [(how["completed"], how["cancelled"]) for how in ended] == [(False, False)]
    assert world.turns == [] and all(session.closed for session in world.sessions)


def test_a_chosen_agents_turn_asks_for_no_verdict_and_sends_no_extra_frame(world):
    frames = _run(_turn(lane=TurnLane(agent_id=CHOSEN), agent_chosen=True))

    assert frames == ["Done."]
    assert (world.classified, world.factory.asked, world.reads) == ([], [], 1)


# --------------------------------------------------------------------------- the route


@pytest.fixture
def route(monkeypatch):
    """``POST /api/chat`` up to the start of its turn. Each step is kept with the thread it ran on."""
    seen = NS(steps=[], started=0)

    def step(name, answer):
        def ran(*args, **kwargs):
            seen.steps.append((name, threading.get_ident()))
            return answer
        return ran

    async def detached(*, chat_id, produce, on_complete=None):
        seen.started += 1
        yield ""

    monkeypatch.setattr(chat, "ChatService", lambda db: NS(save_message=step("saved", NS(id="m-3"))))
    monkeypatch.setattr(chat, "get_user_id", step("person", 7))
    monkeypatch.setattr(chat, "_open_chat", step("opened", CHAT_ID))
    monkeypatch.setattr(chat, "get_default_agent_id", step("auto", AUTO))
    monkeypatch.setattr(chat, "run_detached_turn", detached)
    seen.step = step
    return seen


async def _posted(**over):
    ctx = NS(workspace_id=WS, user=NS(id="owner@verdict.test", system_role="user"))
    body = {"message": {"role": "user", "parts": [{"type": "text", "text": ASKED}]}, **over}
    return await chat.stream_chat(request=ChatRequest(**body), ctx=ctx, db=_Session())


def test_the_route_answers_before_any_verdict_and_off_the_event_loop(route, monkeypatch):
    async def never(*args, **kwargs):
        raise AssertionError("the route asked AutoBrain")

    monkeypatch.setattr(chat_turn_verdict, "auto_lane", never)

    async def scenario():
        return await _posted(), threading.get_ident()

    response, loops_thread = asyncio.run(scenario())

    assert response.status_code == 200
    assert not [name for name in response.headers if name.startswith("x-auto-")]
    assert [name for name, _ in route.steps] == ["person", "opened", "saved", "auto"]
    assert loops_thread not in {thread for _, thread in route.steps}


@pytest.mark.parametrize("status", [404, 409])
def test_a_refused_agent_keeps_its_status_and_starts_no_turn(route, monkeypatch, status):
    def refuse(*args, **kwargs):
        raise HTTPException(status_code=status, detail="refused")

    monkeypatch.setattr(chat, "_explicitly_chosen_agent", refuse)

    with pytest.raises(HTTPException) as refused:
        asyncio.run(_posted(agentId=CHOSEN))

    assert (refused.value.status_code, refused.value.detail) == (status, "refused")
    assert [name for name, _ in route.steps][-1] == "saved", "the person's message is kept"
    assert route.started == 0


def test_another_persons_chat_is_refused_before_anything_is_saved(route, monkeypatch):
    def refuse(*args, **kwargs):
        raise HTTPException(status_code=403, detail="refused")

    monkeypatch.setattr(chat, "_open_chat", refuse)

    with pytest.raises(HTTPException) as refused:
        asyncio.run(_posted(id=CHAT_ID))

    assert refused.value.status_code == 403
    assert "saved" not in [name for name, _ in route.steps] and route.started == 0
