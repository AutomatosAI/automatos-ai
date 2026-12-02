"""PRD-289 Wave 1 (US-105): what the Studio room page reads from a post that mentions agents.

* ``X-Room-Message-Id`` is readable by a browser on another origin: CORS exposes it (``main.py``).
* Each agent's frames start with its ``room-turn`` frame, ``{agentId: <number>, agentName, replyTo: <the
  person's message id>}``; nothing an agent says comes before its frame, so no text precedes the first.
* A failed turn ends its agent's pending reply with an error frame before the next agent's ``room-turn``.
* The saved reply, and a failure note, read back from ``GET /api/rooms/{id}/messages`` as the agent's
  (``author: {type: "agent", id}``) with ``replyTo`` the person's message: the pair the page swaps its
  pending reply for.

Real Postgres and the real routers (``tests/helpers_prd289_rooms.py``); the agent is a stand-in
(``tests/helpers_prd289_turns.py``).
"""
from __future__ import annotations

from api.rooms_turns import MESSAGE_ID_HEADER
from tests.helpers_prd289_rooms import as_, db_session, rooms_on, world  # noqa: F401
from tests.helpers_prd289_turns import RAISE, frames, mentions_of, more_agents, turns  # noqa: F401

FIXTURES = (db_session, rooms_on, world, turns)


def _post(world, *agent_ids):
    return as_(world, "ed").post(f"/api/rooms/{world.room.id}/messages",
                                 json={"content": "status?", "mentions": mentions_of(*agent_ids)})


def _is_room_turn(prefix, payload) -> bool:
    return prefix == "d" and isinstance(payload, dict) and payload.get("type") == "room-turn"


def test_a_browser_on_another_origin_may_read_the_message_id_header():
    from main import app

    cors = [m for m in app.user_middleware if m.cls.__name__ == "CORSMiddleware"]
    assert cors and all(MESSAGE_ID_HEADER in m.kwargs["expose_headers"] for m in cors)


def test_each_agent_starts_with_its_room_turn_frame_and_its_id_is_a_number(world, turns):
    second, = more_agents(world, "Ada")

    answer = _post(world, world.scout, second)

    shown = frames(answer.text)
    assert _is_room_turn(*shown[0])
    starts = [payload["data"] for prefix, payload in shown if _is_room_turn(prefix, payload)]
    assert [type(s["agentId"]) for s in starts] == [int, int]
    assert [s["agentId"] for s in starts] == [world.scout, second]
    assert {s["replyTo"] for s in starts} == {answer.headers[MESSAGE_ID_HEADER]}


def test_a_failed_turn_ends_with_an_error_frame_before_the_next_agents_frame(world, turns):
    second, = more_agents(world, "Ada")
    turns.script[world.scout] = RAISE

    shown = frames(_post(world, world.scout, second).text)

    kinds = ["room-turn" if _is_room_turn(p, f) else p for p, f in shown]
    assert kinds.index("e") < kinds.index("room-turn", 1)


def test_the_reply_and_the_note_read_back_as_the_agents_answers_to_the_message(world, turns):
    second, = more_agents(world, "Ada")
    turns.script[world.scout] = RAISE
    asked = _post(world, world.scout, second).headers[MESSAGE_ID_HEADER]

    listed = as_(world, "vic").get(f"/api/rooms/{world.room.id}/messages").json()["messages"]

    answers = [(m["author"], m["replyTo"]) for m in listed if (m["author"] or {}).get("type") == "agent"]
    assert [(a["id"], reply_to) for a, reply_to in answers] == [(world.scout, asked), (second, asked)]


class _Idle:
    """The turn registry with nothing in flight, recording every cancel it is asked for."""

    def __init__(self):
        self.cancelled = []

    async def is_in_flight(self, key):
        return False

    async def request_cancel(self, key):
        self.cancelled.append(key)
        return True


def test_stop_and_the_room_answer_with_booleans(world, monkeypatch):
    registry = _Idle()
    monkeypatch.setattr("api.rooms_turns.get_turn_registry", lambda: registry)
    asked = as_(world, "ed").post(f"/api/rooms/{world.room.id}/messages", json={"content": "go"}).json()["id"]

    room = as_(world, "ed").get(f"/api/rooms/{world.room.id}").json()
    stopped = as_(world, "ed").post(f"/api/rooms/{world.room.id}/cancel", json={"messageId": asked}).json()

    assert room["turnInFlight"] is False and stopped == {"cancelled": False}
    assert registry.cancelled == []
