"""PRD-303 §5.4, §5.5: what a product's stream carries when a turn says more than its reply, or fails.

* **Text that is not the reply** (narration before a tool call, a draft its retry replaced): the people's
  ``narration`` frame reaches a product as ``room-turn-withdraw``, the agent by its public id and the exact text
  to take off the screen; no ``narration`` frame leaves core.
* **Errors in fixed words**: every ``e:`` line a product receives says ``PRODUCT_TURN_ERROR``; its ``code`` is
  kept only when it is one of ``PUBLIC_ERROR_CODES``. The words of the error (a provider's, a model's, an
  address) stay in core: a refusal, a turn that raised, and a failure of the turns themselves (which the people's
  stream reports in its own words) alike.
* **Lean, read again when the turn starts**: an agent that stops being a lean agent after a product's post was
  checked does not answer it: an end user's post gets the agent's note and the room's refusal code, the agent's
  call not made; an agent post is 503 and posts nothing.

Real Postgres and the real routers; the agent is the PRD-289 stand-in (``tests/helpers_prd289_turns.py``).
Not run locally: CI is the first run.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

import pytest
from sqlalchemy import text

from consumers.chatbot.streaming import get_streaming_handler
from services.rooms.product_stream import PRODUCT_TURN_ERROR, PUBLIC_ERROR_CODES
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import RAISE, FakeAgent, Kept, data_frames, frames
from tests.helpers_prd303_rooms import (  # noqa: F401 - fixtures used by name
    ROUTE, make_product_room, product, products_on,
)

FIXTURES = (db_session, rooms_on, world, products_on, product)
INTERNAL_WORDS = "provider-x returned 401 for model m-7 at 10.0.0.5"
NARRATED = "Let me look that up. "
DRAFT = "A draft the retry replaced."


class _SaysFirst(FakeAgent):
    """The PRD-289 stand-in, sending ``first`` (frames) before its own answer."""

    def __init__(self, db, workspace_id, calls, script, first):
        super().__init__(db, workspace_id, calls, script)
        self._first = first

    async def stream_response_with_agent(self, **kwargs):
        for frame in self._first:
            yield frame
        async for chunk in super().stream_response_with_agent(**kwargs):
            yield chunk


@pytest.fixture
def says(world, product, monkeypatch):
    """The turns' session is the test's; each agent sends ``says.first`` before its answer."""
    from types import SimpleNamespace as NS

    state = NS(calls=[], script={}, first=[])
    monkeypatch.setattr("services.rooms.turns.SessionLocal", lambda: Kept(world.db))
    monkeypatch.setattr("services.rooms.turns.streaming_service",
                        lambda db, workspace_id: _SaysFirst(db, workspace_id, state.calls, state.script, state.first))
    return state


def _post(product, room):
    return product.client.post(f"{ROUTE}/{room['id']}/messages",
                               json={"endUserId": "player-7", "content": "how am I doing?",
                                     "mentions": [{"type": "agent", "id": product.coach.public_id}]})


def _errors(body):
    return [payload for prefix, payload in frames(body) if prefix == "e"]


def _agents_rows(db, room):
    return db.execute(text("SELECT id FROM messages WHERE chat_id = CAST(:c AS uuid) AND author_agent_id IS NOT NULL"),
                      {"c": room["id"]}).all()


# --------------------------------------------------------------------------- text that is not the reply


def test_narration_and_a_retracted_draft_reach_a_product_as_withdraw_frames(product, says):
    handler = get_streaming_handler()
    says.first.extend([handler.format_aisdk_text(NARRATED), handler.narration_frame(NARRATED),
                       handler.format_aisdk_text(DRAFT), handler.narration_frame(DRAFT, retracted=True),
                       handler.narration_frame("")])
    room = make_product_room(product)

    answer = _post(product, room)

    withdrawn = data_frames(answer.text, "room-turn-withdraw")
    assert [frame["data"] for frame in withdrawn] == [{"agentId": product.coach.public_id, "text": NARRATED},
                                                      {"agentId": product.coach.public_id, "text": DRAFT}]
    assert data_frames(answer.text, "narration") == []
    assert [payload["type"] for prefix, payload in frames(answer.text) if prefix == "d"] == [
        "room-turn", "room-turn-withdraw", "room-turn-withdraw", "room-turn-end"]


# --------------------------------------------------------------------------- errors in fixed words


@pytest.mark.parametrize("code, shown_code", [("provider_failed", "provider_failed"), ("no_api_key", None),
                                              ("a_code_of_its_own", None)])
def test_an_errors_words_stay_in_core_and_only_a_public_code_is_kept(product, says, code, shown_code):
    says.first.append(get_streaming_handler().format_aisdk_error(INTERNAL_WORDS, code=code))
    room = make_product_room(product)

    answer = _post(product, room)

    expected = {"message": PRODUCT_TURN_ERROR, **({"code": shown_code} if shown_code else {})}
    assert _errors(answer.text) == [expected]
    assert INTERNAL_WORDS not in answer.text


def test_a_turn_that_raised_reaches_the_product_as_the_fixed_error(world, product, says):
    says.script[product.coach.id] = RAISE
    room = make_product_room(product)

    answer = _post(product, room)

    errors = _errors(answer.text)
    assert errors and all(error["message"] == PRODUCT_TURN_ERROR for error in errors)
    assert all(error.get("code") in PUBLIC_ERROR_CODES for error in errors if "code" in error)
    assert "the model is down" not in answer.text


def test_a_failure_of_the_turns_themselves_reaches_the_product_as_the_fixed_error(product, says, monkeypatch):
    async def _broken(plan, progress, shown=None):
        raise RuntimeError(INTERNAL_WORDS)
        yield  # pragma: no cover - an async generator that fails at once

    monkeypatch.setattr("api.rooms_turns.produce", _broken)
    room = make_product_room(product)

    answer = _post(product, room)

    assert answer.status_code == 200
    assert _errors(answer.text) == [{"message": PRODUCT_TURN_ERROR, "code": "turn_failed"}]
    assert INTERNAL_WORDS not in answer.text


# --------------------------------------------------------------------------- lean, read again at the turn


def _not_lean_when_its_turn_starts(world, agent_id, monkeypatch):
    """The agent stops being a lean agent after the post was checked, just before its turn takes the room."""
    from services.rooms import turns as room_turns

    real = room_turns.holding_the_room

    @asynccontextmanager
    async def _changed_first(plan):
        world.db.execute(text("UPDATE agents SET configuration = '{}' WHERE id = :id"), {"id": agent_id})
        settle(world.db)
        async with real(plan):
            yield

    monkeypatch.setattr(room_turns, "holding_the_room", _changed_first)


def test_an_end_users_post_is_not_answered_by_an_agent_no_longer_lean(world, product, says, monkeypatch):
    room = make_product_room(product)
    _not_lean_when_its_turn_starts(world, product.coach.id, monkeypatch)

    answer = _post(product, room)

    assert answer.status_code == 200 and says.calls == []
    assert _errors(answer.text) == [{"message": PRODUCT_TURN_ERROR, "code": "room_agent_unavailable"}]
    (note,) = _agents_rows(world.db, room)
    (end,) = data_frames(answer.text, "room-turn-end")
    assert end["data"] == {"agentId": product.coach.public_id, "messageId": str(note.id)}


def test_an_agent_post_by_an_agent_no_longer_lean_posts_nothing(world, product, says, monkeypatch):
    room = make_product_room(product)
    _not_lean_when_its_turn_starts(world, product.coach.id, monkeypatch)

    posted = product.client.post(f"{ROUTE}/{room['id']}/agent-posts", headers={"Idempotency-Key": "lean-1"},
                                 json={"agentId": product.coach.public_id, "instruction": "Cheer the room on."})

    assert posted.status_code == 503 and says.calls == []
    assert _agents_rows(world.db, room) == []
