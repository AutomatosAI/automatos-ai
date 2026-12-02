"""PRD-289 Wave 1 (US-105, §5.3): an agent answers a mention.

* A post that mentions agents (as data) is answered with their turns as a stream: 200,
  ``text/plain; charset=utf-8``, ``X-Room-Message-Id`` naming the saved message, and before each agent's
  frames a ``room-turn`` frame ``{agentId, agentName, replyTo}``, in the order mentioned. Each reply's id
  is announced on its ``chat-id`` frame and the reply is saved under it, as the agent, answering the
  person's message. Each turn runs for the asker, in the room (its mark), with the room as its chat.
* Refused, with nothing saved: a fourth agent, a mention by a caller who may not run agents (a workspace
  viewer), an agent that can't answer (inactive, a session agent).
* ``@name`` in the text, with no mention data, starts nothing.
* Every reply emits the room's event. A failed turn leaves the agent's note and the next agent still
  answers; an agent removed, or made inactive, before its turn does not answer and the room gets its note.
* One turn at a time in a room (the room's session queue). ``turnInFlight`` on the room. Stop
  (``POST /api/rooms/{id}/cancel`` with ``{messageId}``): the registry is asked to cancel that post's
  turns, for its asker or the room's owner; the agents that had not answered leave the ``STOPPED`` note.

Real Postgres and the real routers (``tests/helpers_prd289_rooms.py``); the agent is a stand-in with the
streaming service's entry point (``tests/helpers_prd289_turns.py``).
"""
from __future__ import annotations

import asyncio
import uuid

import pytest
from sqlalchemy import text

from api.rooms_turns import MESSAGE_ID_HEADER, NO_AGENTS_FOR_YOU, ONLY_ITS_ASKER_OR_OWNER
from consumers.chatbot.turn_errors import CODE_TURN_FAILED, CODE_TURN_STOPPED, TURN_ERROR_ORIGIN
from core.session_queue import SessionQueue
from services.rooms import turns as room_turns
from services.rooms.in_flight import post_key
from services.rooms.mentions import CANNOT_ANSWER, TOO_MANY_AGENTS
from tests.helpers_prd289_rooms import as_, count, db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import (  # noqa: F401 - fixtures used by name
    NOTE, RAISE, agents_rows, data_frames, frames, mentions_of, more_agents, persons_message_id,
    remove_agent, turns,
)

FIXTURES = (db_session, rooms_on, world, turns)


def _post(world, who, **body):
    return as_(world, who).post(f"/api/rooms/{world.room.id}/messages", json=body)


def _count(world) -> int:
    return count(world.db, "SELECT count(*) FROM messages WHERE chat_id = :c", c=world.room.id)


# --------------------------------------------------------------------------- the stream


def test_three_agents_answer_in_the_order_mentioned_on_the_chat_stream(world, turns):
    second, third = more_agents(world, "Ada", "Bo")
    order = [third, world.scout, second]

    answer = _post(world, "ed", content="status, everyone?", mentions=mentions_of(*order))

    asked = persons_message_id(world)
    assert answer.status_code == 200, answer.text
    assert answer.headers["content-type"] == "text/plain; charset=utf-8"
    assert answer.headers[MESSAGE_ID_HEADER] == asked
    starts = data_frames(answer.text, "room-turn")
    assert [f["data"] for f in starts] == [{"agentId": third, "agentName": "Bo", "replyTo": asked},
                                          {"agentId": world.scout, "agentName": "Scout", "replyTo": asked},
                                          {"agentId": second, "agentName": "Ada", "replyTo": asked}]
    replies = agents_rows(world)
    assert [r.author_agent_id for r in replies] == order
    assert {(str(r.reply_to_message_id), r.role, r.author_user_id) for r in replies} == {(asked, "assistant", None)}
    said_ids = [f["messageId"] for f in data_frames(answer.text, "chat-id")]
    assert said_ids == [str(r.id) for r in replies]


def test_each_agents_frames_follow_its_room_turn_frame(world, turns):
    second, = more_agents(world, "Ada")

    body = _post(world, "ed", content="go", mentions=mentions_of(world.scout, second)).text

    kinds = [(p, f.get("type") if isinstance(f, dict) else "text") for p, f in frames(body)]
    one = [("d", "room-turn"), ("d", "chat-id"), ("0", "text"), ("d", "finish")]
    assert kinds == one + one


def test_each_turn_runs_for_the_asker_in_the_room(world, turns):
    _post(world, "ed", content="hi", mentions=mentions_of(world.scout))

    call, = turns.calls
    assert (call["chat_id"], call["agent_id"], call["user_id"], call["is_super_admin"]) == (
        str(world.room.id), world.scout, world.ed.pk, False)
    mark = call["mark"]
    assert (mark.room_id, mark.workspace_id, mark.asker_id, mark.agent_id) == (
        str(world.room.id), str(world.home), world.ed.pk, world.scout)


def test_text_naming_an_agent_without_mention_data_starts_nothing(world, turns):
    answer = _post(world, "ed", content="@Scout please look")

    assert answer.status_code == 201 and answer.json()["mentions"] == []
    assert turns.calls == [] and agents_rows(world) == []


# --------------------------------------------------------------------------- refused, nothing saved


def test_a_fourth_agent_is_refused_and_nothing_is_saved(world, turns):
    others = more_agents(world, "Ada", "Bo", "Cy")

    answer = _post(world, "ed", content="all of you", mentions=mentions_of(world.scout, *others))

    assert (answer.status_code, answer.json()["detail"]) == (422, TOO_MANY_AGENTS.format(limit=3))
    assert _count(world) == 0 and turns.calls == []


def test_a_mention_by_someone_who_may_not_run_agents_is_refused_and_nothing_is_saved(world, turns):
    answer = _post(world, "vic", content="scout?", mentions=mentions_of(world.scout))

    assert (answer.status_code, answer.json()["detail"]) == (403, NO_AGENTS_FOR_YOU)
    assert _count(world) == 0 and turns.calls == []


@pytest.mark.parametrize("change", [
    "UPDATE agents SET status = 'inactive' WHERE id = :a",
    "UPDATE agents SET configuration = CAST('{\"runtime\": \"cli\"}' AS jsonb) WHERE id = :a",
], ids=["inactive", "session agent"])
def test_an_agent_that_cannot_answer_is_refused_and_nothing_is_saved(world, turns, change):
    world.db.execute(text(change), {"a": world.scout})
    settle(world.db)

    answer = _post(world, "ed", content="scout?", mentions=mentions_of(world.scout))

    assert (answer.status_code, answer.json()["detail"]) == (422, CANNOT_ANSWER)
    assert _count(world) == 0 and turns.calls == []


# --------------------------------------------------------------------------- replies, failures, notes


def test_every_reply_emits_the_room_event(world, turns, monkeypatch):
    emitted = []
    monkeypatch.setattr("services.board_events.notify_room_event",
                        lambda db, **event: emitted.append((str(event["chat_id"]), str(event["message_id"]))))
    second, = more_agents(world, "Ada")

    _post(world, "ed", content="go", mentions=mentions_of(world.scout, second))

    assert emitted == [(str(world.room.id), str(r.id)) for r in agents_rows(world)] and len(emitted) == 2


@pytest.mark.parametrize("step", [RAISE, NOTE], ids=["failure outside the service", "the service's own note"])
def test_a_failed_turn_leaves_its_note_and_the_next_agent_answers(world, turns, step):
    second, = more_agents(world, "Ada")
    turns.script[world.scout] = step

    body = _post(world, "ed", content="go", mentions=mentions_of(world.scout, second)).text

    note, reply = agents_rows(world)
    assert (note.author_agent_id, note.source["origin"]) == (world.scout, TURN_ERROR_ORIGIN)
    assert str(note.reply_to_message_id) == persons_message_id(world)
    assert (reply.author_agent_id, reply.source) == (second, None)
    assert [p for p, _ in frames(body)].count("e") == 1
    assert [c["agent_id"] for c in turns.calls] == [world.scout, second]


@pytest.mark.parametrize("how", ["left the room", "made inactive"])
def test_an_agent_changed_before_its_turn_does_not_answer_and_leaves_a_note(world, turns, how):
    second, = more_agents(world, "Ada")
    if how == "left the room":
        turns.script[world.scout] = remove_agent(second, world.room.id)
    else:
        turns.script[world.scout] = lambda db: (db.execute(text("UPDATE agents SET status = 'inactive' WHERE id = :a"),
                                                           {"a": second}), db.commit())

    body = _post(world, "ed", content="go", mentions=mentions_of(world.scout, second)).text

    assert [c["agent_id"] for c in turns.calls] == [world.scout]
    reply, note = agents_rows(world)
    assert (reply.author_agent_id, note.author_agent_id) == (world.scout, second)
    assert note.source["code"] == room_turns.CODE_AGENT_NOT_IN_ROOM
    assert [p for p, f in frames(body) if p == "e"] == ["e"]


def test_stopped_turns_leave_the_stopped_note_for_each_agent_not_answered(world, turns):
    second, third = more_agents(world, "Ada", "Bo")
    asked = as_(world, "ed").post(f"/api/rooms/{world.room.id}/messages", json={"content": "go"}).json()["id"]
    plan = room_turns.RoomTurnPlan(
        workspace_id=str(world.home), room_id=str(world.room.id), message_id=asked, asker_id=world.ed.pk,
        asker_is_super_admin=False, agents=tuple(room_turns.AgentCall(a, n) for a, n in
                                                 ((world.scout, "Scout"), (second, "Ada"), (third, "Bo"))))
    progress = room_turns.Progress()
    progress.answered(world.scout)

    asyncio.run(room_turns.after_the_turns(plan, progress)(completed=False, cancelled=True, client_gone=False))

    notes = agents_rows(world)
    assert [n.author_agent_id for n in notes] == [second, third]
    assert {n.source["code"] for n in notes} == {CODE_TURN_STOPPED}
    asyncio.run(room_turns.after_the_turns(plan, room_turns.Progress())(completed=False, cancelled=False,
                                                                        client_gone=False))
    assert {n.source["code"] for n in agents_rows(world)[2:]} == {CODE_TURN_FAILED}


# --------------------------------------------------------------------------- one at a time, in flight, Stop


def test_one_turn_runs_at_a_time_in_a_room(world, turns, monkeypatch):
    queue, keys, events = SessionQueue(), [], []
    real_acquire = queue.acquire

    def _acquire(key):
        keys.append(key)
        return real_acquire(key)

    monkeypatch.setattr(queue, "acquire", _acquire)
    monkeypatch.setattr(room_turns, "get_session_queue", lambda: queue)
    asked = as_(world, "ed").post(f"/api/rooms/{world.room.id}/messages", json={"content": "go"}).json()["id"]

    def plan(name):
        return room_turns.RoomTurnPlan(str(world.home), str(world.room.id), asked, world.ed.pk, False,
                                       (room_turns.AgentCall(world.scout, name),))

    async def _drain(name):
        async for frame in room_turns.produce(plan(name), room_turns.Progress()):
            events.append((name, frame[:2]))
            await asyncio.sleep(0)

    async def _both():
        await asyncio.gather(_drain("first"), _drain("second"))

    asyncio.run(_both())

    assert keys == [f"{world.home}:{world.room.id}"] * 2
    names = [name for name, _ in events]
    first_run = names[:names.count(names[0])]
    assert set(first_run) == {names[0]} and set(names[len(first_run):]) == {names[-1]} != {names[0]}
    assert len(turns.calls) == 2


class _Registry:
    def __init__(self, running):
        self.running, self.cancelled = running, []

    async def is_in_flight(self, chat_id):
        return chat_id in self.running

    async def request_cancel(self, chat_id):
        self.cancelled.append(chat_id)
        return chat_id in self.running


def test_the_room_says_whether_a_turn_is_in_flight(world, monkeypatch):
    registry = _Registry({str(world.room.id)})
    monkeypatch.setattr("api.rooms_turns.get_turn_registry", lambda: registry)

    assert as_(world, "vic").get(f"/api/rooms/{world.room.id}").json()["turnInFlight"] is True
    registry.running = set()
    assert as_(world, "vic").get(f"/api/rooms/{world.room.id}").json()["turnInFlight"] is False


def _stop(world, who, message_id, room_id=None):
    return as_(world, who).post(f"/api/rooms/{room_id or world.room.id}/cancel", json={"messageId": str(message_id)})


def test_stop_cancels_one_post_for_its_asker_or_the_rooms_owner(world, monkeypatch):
    vics = _post(world, "vic", content="go").json()["id"]
    eds = _post(world, "ed", content="and go").json()["id"]
    registry = _Registry({post_key(world.room.id, vics), post_key(world.room.id, eds)})
    monkeypatch.setattr("api.rooms_turns.get_turn_registry", lambda: registry)

    by_asker, by_owner = _stop(world, "vic", vics), _stop(world, "ed", vics)
    by_member = _stop(world, "vic", eds)
    viewer, outsider = _stop(world, "watcher", vics), _stop(world, "outsider", vics)
    missing = _stop(world, "ed", vics, room_id=uuid.uuid4())

    assert [(a.status_code, a.json()) for a in (by_asker, by_owner)] == [(200, {"cancelled": True})] * 2
    assert (by_member.status_code, by_member.json()["detail"]) == (403, ONLY_ITS_ASKER_OR_OWNER)
    assert (viewer.status_code, outsider.status_code, missing.status_code) == (403, 404, 404)
    assert registry.cancelled == [post_key(world.room.id, vics)] * 2

