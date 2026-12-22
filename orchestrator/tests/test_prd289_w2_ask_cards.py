"""PRD-289 Wave 2 (§5.5, §5.6, US-204): a card raised in an asked agent's turn.

An asked turn is run by the job, with nobody streaming it. A tool call in it that needs a person's yes raises a
card, as in any room turn:

* the card is addressed to the person whose message started the chain, alone: raised in the room, for that person
  (``driving_user_id``), so only they read it in full and only they may answer it; never another member, and
  never the asking agent;
* the turn does not wait for the answer: it ends (its reply saved, the ask answered) while the card is still
  pending, so it holds neither the room's lock nor the job's slot for the card;
* the card's call, when granted, resumes under the room's mark for that person (``runs_in_its_room``), keyed as it
  was raised, so the retry lands on this card.

Real Postgres, the room ``world``, the agent stand-in (the card is raised with the caller context the streaming
service builds: ``conversation_id`` the room, ``driving_user_id`` the turn's person). Not run locally: CI is the
first run.
"""
from __future__ import annotations

import asyncio

import pytest

from consumers.chatbot.service import build_tool_caller_context
from core.models.agent_asks import ASK_ANSWERED
from core.models.approval_grants import ApprovalGrant
from core.security.room_turn import current_room_turn
from core.session_queue import SessionQueue
from modules.tools.execution.tool_grants import attach_ask_grant, tool_call_subject_id
from services.chat_turns import TurnRegistry
from services.rooms import ask_jobs
from services.rooms import turns as room_turns
from services.rooms.approvals import asker_of, may_answer, room_of, runs_in_its_room, seen_in_full
from services.rooms.in_flight import room_in_flight
from tests.helpers_prd289_asks import BODY, ask_tables, asks, call, mark, posted, the_ask  # noqa: F401
from tests.helpers_prd289_rooms import db_session, rooms_on, world  # noqa: F401
from tests.helpers_prd289_turns import FakeAgent, turns  # noqa: F401

FIXTURES = (db_session, rooms_on, world, turns, asks, ask_tables)
GATED = "platform_create_task"
CALL = {"title": "Launch checklist"}


class _LocalOnly(TurnRegistry):
    def _client(self):
        return None


@pytest.fixture(autouse=True)
def local_room(monkeypatch):
    local = _LocalOnly()
    for where in ("services.chat_turns", "services.rooms.turns"):
        monkeypatch.setattr(f"{where}.get_turn_registry", lambda: local)
    monkeypatch.setattr(room_turns, "get_session_queue", lambda queue=SessionQueue(): queue)


class _RaisesACard(FakeAgent):
    """Ada's turn makes a call that needs a yes before it answers, with the caller context the streaming service
    builds for a room's turn; every other agent as ``FakeAgent``."""

    raised = []

    async def stream_response_with_agent(self, *, chat_id, agent_id, user_id, **kwargs):
        if agent_id == self.carder:
            context = build_tool_caller_context(user_query=None, conversation_id=chat_id, turn_id="t1",
                                                driving_clerk=None, prior_action=None, driving_user_id=user_id)
            self.raised.append(attach_ask_grant(
                self.db, self.workspace_id, action=GATED, params={**CALL, "_agent_id": agent_id},
                ask={"success": False, "requires_confirmation": True}, permission_level="write",
                caller_context=context))
        async for chunk in super().stream_response_with_agent(chat_id=chat_id, agent_id=agent_id, user_id=user_id,
                                                              **kwargs):
            yield chunk


@pytest.fixture
def carded(world, asks, monkeypatch):
    """Scout's ask of Ada (no wait), delivered; Ada's turn raised a card. The ask and the card."""
    _RaisesACard.carder, _RaisesACard.raised = asks.ada, []
    monkeypatch.setattr("services.rooms.turns.streaming_service",
                        lambda db, workspace_id: _RaisesACard(db, workspace_id, asks.calls, asks.script))
    made = call(world, "ask_agent", mark(world, world.scout, posted(world)), to="Ada", body=BODY)
    asyncio.run(ask_jobs.deliver(made["ask_id"]))
    [answer] = _RaisesACard.raised
    world.db.expire_all()
    return the_ask(world, made["ask_id"]), world.db.get(ApprovalGrant, answer["grant_id"])


def test_a_card_in_an_asked_turn_is_the_chains_person_alone(world, asks, carded):
    _, card = carded
    room = room_of(world.db, card)

    assert room is not None and room.id == world.room.id
    assert asker_of(card) == world.ed.pk and card.agent_id == asks.ada
    assert seen_in_full(card, room, world.ed.pk) and not seen_in_full(card, room, world.vic.pk)
    assert may_answer(world.db, card, world.ed.pk)
    assert not any(may_answer(world.db, card, someone.pk) for someone in (world.vic, world.watcher))


def test_the_asked_turn_does_not_wait_for_the_cards_answer(world, asks, carded):
    ask, card = carded

    assert card.status == "pending"
    assert (ask.state, ask.reply_message_id is not None) == (ASK_ANSWERED, True), "the turn ended with its reply"
    assert not room_in_flight(str(world.room.id)), "the room's lock was let go with the card still pending"


def test_the_cards_call_resumes_under_the_rooms_mark_for_the_chains_person(world, asks, carded):
    _, card = carded
    seen = []

    async def resume(db, grant):
        seen.append((current_room_turn(), tool_call_subject_id(world.home, GATED, CALL)))

    asyncio.run(runs_in_its_room(resume)(world.db, card))

    [(turn, key)] = seen
    assert (turn.room_id, turn.asker_id, turn.agent_id, turn.later) == (str(world.room.id), world.ed.pk, asks.ada,
                                                                       False)
    assert key == card.subject_id, "the retry lands on this card"
