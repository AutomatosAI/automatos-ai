"""The people a room is taken from hear of it: everyone in a deleted room, and a person removed from one.

A room's event reaches its members, read when it arrives, and by then these people are members no more. So the event
names them, and delivery sends it to a named person who is still in the workspace:

* deleting a room names everyone who was in it; removing a person, or leaving, names that person; an agent's
  removal names nobody;
* a named person receives that event; a person it does not name, and a named one no longer active in the workspace,
  receive nothing;
* the stream of a person who was removed sends them that event, and none of the room's later ones;
* the names stay on the server: a stream's frame never carries them.

Real Postgres, the real routers (``tests/helpers_prd289_rooms.py``).
"""
from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List

import pytest
from sqlalchemy import event

from services import board_events
from services.board_events import ROOM_CHANGED, frame_for_payload
from services.rooms import delivery, departures, members
from services.rooms.delivery import RoomListener, may_receive_room_event
from services.rooms.departures import LOST_BY, lost_by
from tests.helpers_prd289_rooms import as_, clerk_ctx, db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import Kept

FIXTURES = (db_session, rooms_on, world)
WAIT_S = 5.0


@contextmanager
def _room_events(world) -> Iterator[List[Dict[str, Any]]]:
    """The payloads of the room events sent on the test's connection while the block runs."""
    sent: List[Dict[str, Any]] = []

    def _seen(conn, cursor, statement, parameters, context, executemany):
        if "pg_notify" in statement:
            payload = json.loads(parameters["payload"])
            if payload.get("event") == ROOM_CHANGED:
                sent.append(payload)

    bind = world.db.get_bind()
    event.listen(bind, "before_cursor_execute", _seen)
    try:
        yield sent
    finally:
        event.remove(bind, "before_cursor_execute", _seen)


def _room_payload(world, named: List[int]) -> str:
    return json.dumps({"workspace_id": str(world.home), "chat_id": str(world.room.id), "message_id": None,
                       "event": ROOM_CHANGED, LOST_BY: named})


def _listener(world, someone, monkeypatch) -> RoomListener:
    """``someone``'s stream as its listener; the reads made for it run on the test's session."""
    monkeypatch.setattr(delivery, "_open_session", lambda: Kept(world.db))
    return RoomListener(workspace_id=str(world.home), user_id=someone.pk, ctx=clerk_ctx(world.home, someone))


def _receives(world, someone, named, monkeypatch) -> bool:
    listener = _listener(world, someone, monkeypatch)
    return asyncio.run(may_receive_room_event(listener, str(world.room.id), lost_by=frozenset(named)))


def test_deleting_a_room_names_everyone_who_was_in_it(world):
    room_id, people = str(world.room.id), {world.ed.pk, world.vic.pk, world.watcher.pk, world.departed.pk}

    with _room_events(world) as sent:
        answer = as_(world, "ed").delete(f"/api/rooms/{room_id}")

    assert answer.status_code in (200, 204), answer.text
    [told] = [one for one in sent if one["chat_id"] == room_id]
    assert (set(told[LOST_BY]), told["workspace_id"], told["message_id"]) == (people, str(world.home), None)


@pytest.mark.parametrize("who, kind, named", [("vic", "user", True), ("scout", "agent", False)],
                         ids=["a person", "an agent"])
def test_removing_a_member_names_the_person_and_never_an_agent(world, who, kind, named):
    member = getattr(world, who)
    member_id = member.pk if kind == "user" else member

    with _room_events(world) as sent:
        answer = as_(world, "ed").delete(f"/api/rooms/{world.room.id}/members", params={"type": kind, "id": member_id})

    assert answer.status_code in (200, 204), answer.text
    assert [one[LOST_BY] for one in sent] == [[member_id] if named else []]


def test_a_large_rooms_people_are_named_over_several_events(world, monkeypatch):
    monkeypatch.setattr(departures, "PEOPLE_PER_EVENT", 2)

    with _room_events(world) as sent:
        departures.tell_who_lost_the_room(world.db, world.room, [1, 2, 3])

    assert [one[LOST_BY] for one in sent] == [[1, 2], [3]]


def test_a_named_person_receives_the_event_with_no_membership_left(world, monkeypatch):
    members.mark_left(world.db, world.room.id, user_id=world.vic.pk)
    settle(world.db)

    assert _receives(world, world.vic, [world.vic.pk], monkeypatch) is True
    assert _receives(world, world.vic, [], monkeypatch) is False, "the room's next event is not theirs"


def test_a_person_the_event_does_not_name_or_who_left_the_workspace_receives_nothing(world, monkeypatch):
    assert _receives(world, world.outsider, [world.vic.pk], monkeypatch) is False
    assert _receives(world, world.departed, [world.departed.pk], monkeypatch) is False


def test_the_stream_of_a_removed_person_sends_the_event_that_names_them_and_no_later_one(world, monkeypatch):
    members.mark_left(world.db, world.room.id, user_id=world.vic.pk)
    settle(world.db)
    listener, home = _listener(world, world.vic, monkeypatch), str(world.home)
    told = [_room_payload(world, [world.vic.pk]), _room_payload(world, []),
            json.dumps({"workspace_id": home, "task_id": 9, "status": "done", "event": "task_changed"})]

    class _Channel:
        """The process's listener stand-in: the stream's queue already holds ``told``."""

        def __init__(self, queue, loop) -> None:
            for payload in told:
                queue.put_nowait(payload)

        def start(self) -> None:
            return None

        stop = start

    monkeypatch.setattr(board_events, "_SSEListener", _Channel)

    async def _sent() -> List[str]:
        stream = board_events.board_event_stream(home, heartbeat_seconds=WAIT_S, listening_as=listener)
        frames = [await asyncio.wait_for(anext(stream), WAIT_S) for _ in range(3)]
        await stream.aclose()
        return frames

    _connected, room_frame, board_frame = asyncio.run(_sent())

    assert room_frame.startswith(f"event: {ROOM_CHANGED}\n") and str(world.room.id) in room_frame
    assert board_frame.startswith("event: board_changed\n") and '"task_id": 9' in board_frame


def test_the_frame_a_stream_sends_never_carries_the_names(world):
    frame = frame_for_payload(_room_payload(world, [world.vic.pk]), str(world.home), lambda _chat: True)

    assert LOST_BY not in frame and str(world.room.id) in frame


@pytest.mark.parametrize("payload, named", [
    (json.dumps({LOST_BY: [3, 4]}), {3, 4}),
    (json.dumps({LOST_BY: "3"}), set()),
    (json.dumps({"chat_id": "c"}), set()),
    (json.dumps([3]), set()),
    ("not json", set()),
])
def test_the_names_are_read_from_a_well_formed_event_only(payload, named):
    assert lost_by(payload) == named
