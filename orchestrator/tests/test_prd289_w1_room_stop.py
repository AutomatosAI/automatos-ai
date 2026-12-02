"""PRD-289 Wave 1 (US-105, §5.3): Stop reaches the post it names, and a post waits for one turn at most.

* Each post's turns run under their own key in the turn registry (the room's id and the message's). When two
  posts overlap, Stop on the first stops the first, and the second still answers.
* Stop (``POST /api/rooms/{id}/cancel``) takes ``{"messageId"}`` and nothing else: a message of this room,
  stopped by its author or the room's owner. With nothing of that post in flight it answers false and asks
  the registry to cancel nothing, so no cancel marker is left to stop a later post.
* An agent's turn holds the room's lock for that turn alone, the room marked answering while it does: a
  waiting post's agent answers after one turn, not after the whole first post. When the wait for the lock
  times out, the stream says the room is busy, with a code, and each agent that got no turn leaves its note.
* A person's or an agent's id in a request body is at most ``ID_MAX``. ``GET /api/rooms/search`` takes
  ``days`` (1 to 365, 30 by default) and passes it on.

Real Postgres and the real routers (``tests/helpers_prd289_rooms.py``); the agent is a stand-in
(``tests/helpers_prd289_turns.py``). The turn registry is process-local (no Redis). Notes saved after a
stopped post run on the loop's thread, as the test's one session needs.
"""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import anyio
import pytest
from pydantic import ValidationError

from api.rooms_models import ID_MAX, CancelTurnRequest, MemberRef, PostMessageRequest
from api.rooms_turns import stop_turns, turns_stream
from consumers.chatbot.turn_errors import CODE_TURN_STOPPED
from core.session_queue import SessionQueue
from services.chat_turns import TurnRegistry
from services.rooms import turns as room_turns
from services.rooms.in_flight import post_key, room_in_flight
from services.rooms.messages import save_room_message
from tests.helpers_prd289_rooms import as_, db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import (  # noqa: F401 - fixtures used by name
    FakeAgent, agents_rows, frames, mentions_of, more_agents, turns,
)

FIXTURES = (db_session, rooms_on, world, turns)
WAIT_S = 10


class _LocalOnly(TurnRegistry):
    """The turn registry, process-local: no Redis marker is read or written."""

    def _client(self):
        return None


@pytest.fixture
def registry(monkeypatch):
    local = _LocalOnly()
    for where in ("services.chat_turns", "api.rooms_turns", "services.rooms.turns"):
        monkeypatch.setattr(f"{where}.get_turn_registry", lambda: local)
    monkeypatch.setattr(room_turns, "get_session_queue", lambda queue=SessionQueue(): queue)
    return local


def _asked(world, who="ed"):
    return as_(world, who).post(f"/api/rooms/{world.room.id}/messages", json={"content": "go"}).json()["id"]


def _plan(world, asked, *calls):
    return room_turns.RoomTurnPlan(str(world.home), str(world.room.id), asked, world.ed.pk, False,
                                   tuple(room_turns.AgentCall(agent_id, name) for agent_id, name in calls))


def _waits_for_stop(world, turns, monkeypatch, waits, started):
    """Agents as ``FakeAgent``, but ``waits`` holds its turn (and the room) until its post is stopped."""
    class _Waits(FakeAgent):
        async def stream_response_with_agent(self, **kwargs):
            if kwargs["agent_id"] == waits:
                started.set()
                await asyncio.Event().wait()
            async for chunk in super().stream_response_with_agent(**kwargs):
                yield chunk

    monkeypatch.setattr(room_turns, "streaming_service", lambda db, ws: _Waits(db, ws, turns.calls, turns.script))

    async def _inline(function, *args, **kwargs):
        return function(*args, **kwargs)

    monkeypatch.setattr(room_turns.asyncio, "to_thread", _inline)


async def _drain(response, said):
    async for chunk in response.body_iterator:
        said.append(chunk)


async def _until(check):
    for _ in range(int(WAIT_S / 0.01)):
        if await check():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("never came true")


# ── Stop reaches the post it names ────────────────────────────────────────────

def test_stop_on_the_first_of_two_overlapping_posts_stops_it_and_the_second_still_answers(
        world, turns, registry, monkeypatch):
    ada, = more_agents(world, "Ada")
    first, second = _asked(world), _asked(world)
    started = asyncio.Event()
    _waits_for_stop(world, turns, monkeypatch, ada, started)

    async def _overlap():
        said_first, said_second = [], []
        running = asyncio.create_task(_drain(turns_stream(_plan(world, first, (ada, "Ada"))), said_first))
        await asyncio.wait_for(started.wait(), WAIT_S)
        waiting = asyncio.create_task(_drain(turns_stream(_plan(world, second, (world.scout, "Scout"))), said_second))
        await _until(lambda: registry.is_in_flight(post_key(world.room.id, second)))
        stopped = await anyio.to_thread.run_sync(stop_turns, post_key(world.room.id, first))
        await asyncio.wait_for(asyncio.gather(running, waiting), WAIT_S)
        return stopped, "".join(said_second)

    stopped, said_second = asyncio.run(_overlap())

    assert stopped is True
    assert f"answer from {world.scout}" in said_second
    rows = {row.author_agent_id: row for row in agents_rows(world)}
    assert (str(rows[ada].reply_to_message_id), rows[ada].source["code"]) == (first, CODE_TURN_STOPPED)
    assert str(rows[world.scout].reply_to_message_id) == second
    assert [call["agent_id"] for call in turns.calls] == [world.scout]


def test_stop_naming_a_post_not_in_flight_answers_false_and_cancels_nothing(world, turns, registry, monkeypatch):
    finished, running = _asked(world), _asked(world)
    started = asyncio.Event()
    _waits_for_stop(world, turns, monkeypatch, world.scout, started)

    async def _stop_the_finished_one():
        task = asyncio.create_task(_drain(turns_stream(_plan(world, running, (world.scout, "Scout"))), []))
        await asyncio.wait_for(started.wait(), WAIT_S)
        stopped = await anyio.to_thread.run_sync(stop_turns, post_key(world.room.id, finished))
        still = await registry.is_in_flight(post_key(world.room.id, running))
        await anyio.to_thread.run_sync(stop_turns, post_key(world.room.id, running))
        await asyncio.wait_for(task, WAIT_S)
        return stopped, still

    assert asyncio.run(_stop_the_finished_one()) == (False, True)


def test_stop_takes_a_message_of_this_room_and_nothing_else(world, turns, registry):
    elsewhere = str(save_room_message(world.db, world.other_room, [{"type": "text", "text": "hi"}],
                                      author_user_id=world.outsider.pk).id)
    settle(world.db)
    stop = f"/api/rooms/{world.room.id}/cancel"

    other_rooms = as_(world, "ed").post(stop, json={"messageId": elsewhere})
    extra = as_(world, "ed").post(stop, json={"messageId": _asked(world), "roomId": str(world.room.id)})
    nothing = as_(world, "ed").post(stop, json={})

    assert (other_rooms.status_code, extra.status_code, nothing.status_code) == (404, 422, 422)
    with pytest.raises(ValidationError):
        CancelTurnRequest(messageId="not-an-id")


# ── one turn at a time, a turn at a time ──────────────────────────────────────

def test_a_waiting_posts_agent_answers_after_one_turn_not_after_the_whole_first_post(world, turns, registry):
    ada, bo = more_agents(world, "Ada", "Bo")
    first, second = _asked(world), _asked(world)

    async def _drain_produce(plan):
        async for _ in room_turns.produce(plan, room_turns.Progress()):
            await asyncio.sleep(0)

    async def _both():
        await asyncio.gather(_drain_produce(_plan(world, first, (world.scout, "Scout"), (ada, "Ada"))),
                             _drain_produce(_plan(world, second, (bo, "Bo"))))

    asyncio.run(_both())

    assert [call["agent_id"] for call in turns.calls] == [world.scout, bo, ada]


def test_while_a_turn_holds_the_room_the_room_is_answering(world, turns, registry):
    seen = []
    turns.script[world.scout] = lambda db: seen.append(room_in_flight(world.room.id))

    as_(world, "ed").post(f"/api/rooms/{world.room.id}/messages",
                          json={"content": "go", "mentions": mentions_of(world.scout)})

    assert seen == [True] and room_in_flight(world.room.id) is False


class _BusyAfter:
    """A session queue that grants the room's lock ``free`` times, then times out."""

    def __init__(self, free):
        self.free = free

    @asynccontextmanager
    async def acquire(self, key):
        if self.free <= 0:
            raise asyncio.TimeoutError
        self.free -= 1
        yield


def test_a_lock_that_times_out_says_the_room_is_busy_and_the_agents_with_no_turn_leave_notes(
        world, turns, registry, monkeypatch):
    ada, bo = more_agents(world, "Ada", "Bo")
    monkeypatch.setattr(room_turns, "get_session_queue", lambda queue=_BusyAfter(1): queue)

    body = as_(world, "ed").post(f"/api/rooms/{world.room.id}/messages",
                                 json={"content": "go", "mentions": mentions_of(world.scout, ada, bo)}).text

    errors = [payload for prefix, payload in frames(body) if prefix == "e"]
    assert errors == [{"message": room_turns.ROOM_BUSY, "code": room_turns.CODE_ROOM_BUSY}]
    assert [call["agent_id"] for call in turns.calls] == [world.scout]
    rows = agents_rows(world)
    assert [row.author_agent_id for row in rows] == [world.scout, ada, bo]
    assert [(row.source or {}).get("code") for row in rows[1:]] == [room_turns.CODE_ROOM_BUSY] * 2
    assert "Ada did not reply: the room was busy" in json.dumps(rows[1].parts)


# ── request bounds ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("model, body", [
    (MemberRef, lambda id_: {"type": "user", "id": id_}),
    (PostMessageRequest, lambda id_: {"content": "hi", "mentions": [{"type": "agent", "id": id_}]}),
], ids=["a member", "a mention"])
def test_an_id_past_an_integer_column_is_refused(model, body):
    assert model.model_validate(body(ID_MAX))
    with pytest.raises(ValidationError):
        model.model_validate(body(ID_MAX + 1))


def test_search_passes_its_window_in_days_on(world, monkeypatch):
    asked = []

    def _search(db, workspace_id, user_id, words, limit, days=None):
        asked.append(days)
        return {"messages": []}

    monkeypatch.setattr("services.rooms.reads.search_messages", _search)
    search = "/api/rooms/search?q=launch"

    answers = [as_(world, "ed").get(search + suffix).status_code for suffix in ("", "&days=7", "&days=365")]
    refused = [as_(world, "ed").get(search + suffix).status_code for suffix in ("&days=0", "&days=366")]

    assert (answers, refused, asked) == ([200] * 3, [422] * 2, [30, 7, 365])
