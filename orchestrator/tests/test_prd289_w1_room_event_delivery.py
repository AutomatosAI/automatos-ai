"""PRD-289 Wave 1 (US-107, §5.7, B8): a room's events reach its members only.

The board stream is one per signed-in tab or phone, filtered by workspace. A ``room_changed`` event
is sent to a listener only when the server, at that moment, reads that the listener is a person with
an ACTIVE membership of the room in this workspace, still active in the workspace, with rooms on
(``services.rooms.delivery``). Proven here:

* a member's stream gets the frame, named ``room_changed``, with exactly
  ``{workspace_id, chat_id, message_id, event}``; two members' streams each get it, whoever caused it;
* nothing for a workspace member not in the room, a member who left, a member no longer active in the
  workspace, an SDK key or the env API key, another workspace's listener, or with ``ROOMS_ENABLED`` off;
* the read is fresh for each event: a member removed mid-stream stops receiving at once;
* an error in the membership read drops the event, and the stream goes on;
* the read runs on a session opened and closed for that event alone: none is held between events;
* ``board_changed``, ``chat_changed`` and ``suggestion_changed`` are unchanged.

Two layers: pure (the LISTEN thread replaced by a queue the test fills, the session faked), and real
Postgres (the schema ``create_all`` built, inside a transaction rolled back at the end) for the
membership read itself.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text

from config import config
from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM, MEMBER_ROLE_OWNER, ROOM_KIND_CHANNEL
from services import board_events
from services.board_events import ROOM_CHANGED, SUGGESTION_CHANGED, frame_for_payload
from services.rooms import delivery, members
from services.rooms.delivery import RoomListener, listener_for, may_receive_room_event, receives_room_event

FOUR_FIELDS = {"workspace_id", "chat_id", "message_id", "event"}
WAIT = 5.0


def _room_payload(ws, chat, message="m-1", **extra) -> str:
    return json.dumps({"workspace_id": str(ws), "chat_id": str(chat), "message_id": message,
                       "event": ROOM_CHANGED, **extra})


def _board_payload(ws, task_id=9) -> str:
    return json.dumps({"workspace_id": str(ws), "task_id": task_id, "status": "done", "event": "task_changed"})


def _parsed(frame: str):
    head, body = frame.split("\ndata: ", 1)
    return head[len("event: "):], json.loads(body)


def _device(workspace, user_id) -> NS:
    """A paired device's context: its person by ``users.id`` (core.auth.device)."""
    return NS(workspace_id=workspace, user=NS(id=user_id, system_role="user", clerk_user_id=None),
              auth_type="device")


@pytest.fixture
def rooms_on(monkeypatch):
    monkeypatch.setattr(config, "ROOMS_ENABLED", True)


@pytest.fixture
def channels(monkeypatch):
    """The LISTEN thread replaced: each stream's queue is handed to the test, which puts payloads on it."""
    made = []

    class _Channel:
        def __init__(self, queue, loop):
            self.queue = queue
            made.append(self)

        def start(self):
            return None

        def stop(self):
            return None

    monkeypatch.setattr(board_events, "_SSEListener", _Channel)
    return made


@pytest.fixture
def sessions(monkeypatch):
    """Every session the per-event read opens, recorded; each fake knows whether it was closed."""
    opened = []

    def _open():
        session = MagicMock(name=f"session-{len(opened)}")
        session.closed = False
        session.close.side_effect = lambda: setattr(session, "closed", True)
        opened.append(session)
        return session

    monkeypatch.setattr(delivery, "_open_session", _open)
    return opened


async def _opened(ws, listener, channels):
    stream = board_events.board_event_stream(str(ws), heartbeat_seconds=30.0, listening_as=listener)
    first = await asyncio.wait_for(stream.__anext__(), timeout=WAIT)
    assert first.startswith("event: board_changed")
    return stream, channels[-1]


async def _next(stream) -> str:
    return await asyncio.wait_for(stream.__anext__(), timeout=WAIT)


def _a_member(ws) -> RoomListener:
    return RoomListener(workspace_id=str(ws), user_id=7, ctx=_device(ws, 7))


# --------------------------------------------------------------------------- the frame (pure)


def test_a_members_frame_is_named_room_changed_and_carries_exactly_four_fields():
    ws, chat = str(uuid.uuid4()), str(uuid.uuid4())
    frame = frame_for_payload(_room_payload(ws, chat, user_id=3, text="never sent"), ws, lambda _c: True)

    event, data = _parsed(frame)
    assert event == ROOM_CHANGED
    assert set(data) == FOUR_FIELDS
    assert data == {"workspace_id": ws, "chat_id": chat, "message_id": "m-1", "event": ROOM_CHANGED}


def test_the_predicate_is_asked_about_the_room_the_event_names():
    ws, chat = str(uuid.uuid4()), str(uuid.uuid4())
    asked = []
    assert frame_for_payload(_room_payload(ws, chat), ws, lambda c: asked.append(c) or False) is None
    assert asked == [chat]


def test_another_workspaces_room_event_is_never_sent_and_the_predicate_never_asked():
    asked = []
    other = _room_payload(uuid.uuid4(), uuid.uuid4())
    assert frame_for_payload(other, str(uuid.uuid4()), lambda c: asked.append(c) or True) is None
    assert asked == []


def test_the_other_three_kinds_are_unchanged_whatever_the_predicate():
    ws = str(uuid.uuid4())
    chat = json.dumps({"workspace_id": ws, "chat_id": "c-1", "user_id": 3, "event": "chat_changed"})
    suggestion = json.dumps({"workspace_id": ws, "suggestion_id": "s-1", "user_id": 3, "status": "made",
                             "event": SUGGESTION_CHANGED})
    board = _board_payload(ws)
    for payload, name in ((chat, "chat_changed"), (suggestion, SUGGESTION_CHANGED), (board, "board_changed")):
        before = frame_for_payload(payload, ws)
        assert _parsed(before) == (name, json.loads(payload))
        assert frame_for_payload(payload, ws, lambda _c: True) == before
        assert frame_for_payload(payload, ws, lambda _c: False) == before


# --------------------------------------------------------------------------- who listens (pure)


def test_an_sdk_key_is_no_listener_whatever_its_scope(rooms_on, sessions):
    ws = uuid.uuid4()
    db = MagicMock()
    for prefix in ("sdk:1", "sdk:2"):  # a server key and a publishable key: one lane, auth_type sdk_key
        ctx = NS(workspace_id=ws, auth_type="sdk_key", api_key_id=prefix,
                 user=NS(id=prefix, system_role="service", clerk_user_id=None, email=None, raw_claims=None))
        listener = listener_for(db, ctx)
        assert listener.user_id is None
        assert asyncio.run(may_receive_room_event(listener, uuid.uuid4())) is False
    db.execute.assert_not_called()
    db.query.assert_not_called()
    assert sessions == []  # no membership read is made for a key


def test_rooms_off_delivers_nothing_and_reads_nothing(monkeypatch, sessions):
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)
    ws = uuid.uuid4()
    db = MagicMock()
    assert listener_for(db, _device(ws, 7)).user_id is None
    assert asyncio.run(may_receive_room_event(_a_member(ws), uuid.uuid4())) is False
    db.execute.assert_not_called()
    assert sessions == []


def test_a_failed_listener_resolution_opens_the_stream_with_no_person(rooms_on, sessions, monkeypatch, caplog):
    def _broken(db, ctx):
        raise RuntimeError("database gone")

    monkeypatch.setattr(delivery, "listener_for", _broken)
    listener = asyncio.run(delivery.room_listener(_device(uuid.uuid4(), 7)))
    assert listener.user_id is None
    assert [s.closed for s in sessions] == [True]
    assert "could not resolve the stream's listener" in caplog.text


def test_an_error_in_the_membership_read_drops_the_event_and_closes_its_session(rooms_on, sessions, monkeypatch,
                                                                                caplog):
    def _broken(db, listener, chat_id):
        raise RuntimeError("database gone")

    monkeypatch.setattr(delivery, "receives_room_event", _broken)
    assert asyncio.run(may_receive_room_event(_a_member(uuid.uuid4()), uuid.uuid4())) is False
    assert [s.closed for s in sessions] == [True]
    assert "membership read failed" in caplog.text


# --------------------------------------------------------------------------- the stream (pure)


@pytest.mark.asyncio
async def test_an_error_drops_the_room_event_and_the_stream_goes_on(rooms_on, channels, sessions, monkeypatch):
    def _broken(db, listener, chat_id):
        raise RuntimeError("database gone")

    monkeypatch.setattr(delivery, "receives_room_event", _broken)
    ws = uuid.uuid4()
    stream, channel = await _opened(ws, _a_member(ws), channels)

    channel.queue.put_nowait(_room_payload(ws, uuid.uuid4()))
    channel.queue.put_nowait(_board_payload(ws, task_id=41))

    event, data = _parsed(await _next(stream))
    assert (event, data["task_id"]) == ("board_changed", 41)
    await stream.aclose()


@pytest.mark.asyncio
async def test_the_stream_holds_no_session_between_events(rooms_on, channels, sessions, monkeypatch):
    seen_open = []

    def _member(db, listener, chat_id):
        seen_open.append(not db.closed)  # the read runs on a session that is open now...
        return True

    monkeypatch.setattr(delivery, "receives_room_event", _member)
    ws = uuid.uuid4()
    stream, channel = await _opened(ws, _a_member(ws), channels)
    assert sessions == []  # ...none is opened by the stream itself

    for count in (1, 2):
        channel.queue.put_nowait(_room_payload(ws, uuid.uuid4()))
        assert _parsed(await _next(stream))[0] == ROOM_CHANGED
        assert len(sessions) == count and all(s.closed for s in sessions)  # ...and closed before the frame

    channel.queue.put_nowait(_board_payload(ws))
    assert _parsed(await _next(stream))[0] == "board_changed"
    assert len(sessions) == 2  # a board event reads nothing
    assert seen_open == [True, True]
    await stream.aclose()


@pytest.mark.asyncio
async def test_without_a_listener_the_stream_sends_no_room_event(rooms_on, channels, sessions):
    ws = uuid.uuid4()
    stream, channel = await _opened(ws, None, channels)

    channel.queue.put_nowait(_room_payload(ws, uuid.uuid4()))
    channel.queue.put_nowait(_board_payload(ws, task_id=42))

    assert _parsed(await _next(stream))[1]["task_id"] == 42
    assert sessions == []
    await stream.aclose()


# --------------------------------------------------------------------------- the membership read (Postgres)


def _person(db, clerk_user_id=None) -> int:
    tag = uuid.uuid4().hex[:10]
    return db.execute(text(
        "INSERT INTO users (username, email, clerk_user_id, is_active) VALUES (:u, :e, :c, true) RETURNING id"),
        {"u": f"prd289-ev-{tag}", "e": f"prd289-ev-{tag}@example.invalid", "c": clerk_user_id}).scalar_one()


def _in_workspace(db, workspace, user_id, active=True) -> None:
    db.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                    "VALUES (CAST(:w AS uuid), :u, 'editor', :a)"), {"w": str(workspace), "u": user_id, "a": active})


def _room(db, workspace, creator) -> Chat:
    room = Chat(user_id=creator, workspace_id=workspace, title=f"room-{uuid.uuid4().hex[:8]}",
                kind=CHAT_KIND_ROOM, room_kind=ROOM_KIND_CHANNEL)
    db.add(room)
    db.flush()
    return room


@pytest.fixture
def world(db_session, seed_workspace, rooms_on):
    """Two workspaces; in the first a room with an owner, a second member, a member who left and a
    member no longer active in the workspace, and a workspace member in no room; in the second a room
    of the same owner."""
    db = db_session
    home, away = uuid.UUID(seed_workspace()), uuid.UUID(seed_workspace())
    clerk_id = f"user_prd289ev_{uuid.uuid4().hex[:12]}"
    w = NS(db=db, home=home, away=away, clerk_id=clerk_id, owner=_person(db, clerk_id), second=_person(db),
           left=_person(db), departed=_person(db), outsider=_person(db), operator=_person(db))
    for person in (w.owner, w.second, w.left, w.outsider):
        _in_workspace(db, home, person)
    _in_workspace(db, home, w.departed, active=False)
    w.room = _room(db, home, w.owner)
    members.add_member(db, w.room, user_id=w.owner, role=MEMBER_ROLE_OWNER)
    for person in (w.second, w.left, w.departed, w.operator):
        members.add_member(db, w.room, user_id=person)
    members.mark_left(db, w.room.id, user_id=w.left)
    _in_workspace(db, away, w.owner)
    w.away_room = _room(db, away, w.owner)
    members.add_member(db, w.away_room, user_id=w.owner, role=MEMBER_ROLE_OWNER)
    return w


def _receives(world, ctx, chat_id) -> bool:
    return receives_room_event(world.db, listener_for(world.db, ctx), chat_id)


def test_a_member_receives_their_rooms_event(world):
    assert _receives(world, _device(world.home, world.second), world.room.id) is True
    assert _receives(world, _device(world.home, world.owner), str(world.room.id)) is True


def test_the_clerk_lane_is_resolved_to_its_person_and_receives(world):
    ctx = NS(workspace_id=world.home, auth_type="clerk",
             user=NS(id=world.clerk_id, clerk_user_id=world.clerk_id, system_role="user", email=None, raw_claims={}))
    listener = listener_for(world.db, ctx)
    assert listener.user_id == world.owner
    assert receives_room_event(world.db, listener, world.room.id) is True


def test_the_local_operator_receives_with_no_workspace_member_row(world):
    ctx = NS(workspace_id=world.home, auth_type="anonymous",
             user=NS(id=world.operator, system_role="super_admin", clerk_user_id=None))
    assert _receives(world, ctx, world.room.id) is True


def test_a_workspace_member_not_in_the_room_receives_nothing(world):
    assert _receives(world, _device(world.home, world.outsider), world.room.id) is False


def test_a_member_who_left_receives_nothing(world):
    assert _receives(world, _device(world.home, world.left), world.room.id) is False


def test_a_member_no_longer_active_in_the_workspace_receives_nothing(world):
    assert _receives(world, _device(world.home, world.departed), world.room.id) is False


def test_a_key_receives_nothing(world):
    sdk = NS(workspace_id=world.home, auth_type="sdk_key", api_key_id="1",
             user=NS(id="sdk:1", system_role="service", clerk_user_id=None, email=None, raw_claims=None))
    env_key = NS(workspace_id=world.home, auth_type="api_key", api_key_id="env",
                 user=NS(id="api_key", system_role="admin", clerk_user_id=None, email=None, raw_claims=None))
    assert _receives(world, sdk, world.room.id) is False
    assert _receives(world, env_key, world.room.id) is False


def test_another_workspaces_listener_receives_nothing(world):
    # The owner is a member of both rooms; each stream gets only its own workspace's room.
    assert _receives(world, _device(world.away, world.owner), world.room.id) is False
    assert _receives(world, _device(world.home, world.owner), world.away_room.id) is False
    assert _receives(world, _device(world.away, world.owner), world.away_room.id) is True


def test_rooms_off_a_member_receives_nothing(world, monkeypatch):
    listener = listener_for(world.db, _device(world.home, world.second))
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)
    assert receives_room_event(world.db, listener, world.room.id) is False


def test_an_id_that_names_no_room_receives_nothing(world):
    listener = listener_for(world.db, _device(world.home, world.second))
    assert receives_room_event(world.db, listener, "not-an-id") is False
    assert receives_room_event(world.db, listener, uuid.uuid4()) is False


# --------------------------------------------------------------------------- the stream (Postgres)


class _Borrowed:
    """The test's session lent to the per-event read: its close is recorded, not done, because the
    test's transaction is rolled back at the end."""

    def __init__(self, db):
        self._db = db
        self.closed = False

    def __getattr__(self, name):
        return getattr(self._db, name)

    def close(self):
        self.closed = True


@pytest.fixture
def borrowed(world, monkeypatch):
    lent = []

    def _open():
        lent.append(_Borrowed(world.db))
        return lent[-1]

    monkeypatch.setattr(delivery, "_open_session", _open)
    return lent


@pytest.mark.asyncio
async def test_each_members_stream_gets_the_event_whoever_caused_it(world, channels, borrowed):
    payload = _room_payload(world.home, world.room.id, message=str(uuid.uuid4()))
    streams = [await _opened(world.home, listener_for(world.db, _device(world.home, person)), channels)
               for person in (world.owner, world.second)]

    for stream, channel in streams:  # the same NOTIFY reaches every stream on the channel
        channel.queue.put_nowait(payload)
        event, data = _parsed(await _next(stream))
        assert event == ROOM_CHANGED and set(data) == FOUR_FIELDS and data["chat_id"] == str(world.room.id)
        await stream.aclose()
    assert len(borrowed) == 2 and all(session.closed for session in borrowed)


@pytest.mark.asyncio
async def test_a_member_removed_mid_stream_stops_receiving_at_once(world, channels, borrowed):
    listener = listener_for(world.db, _device(world.home, world.second))
    stream, channel = await _opened(world.home, listener, channels)

    channel.queue.put_nowait(_room_payload(world.home, world.room.id))
    assert _parsed(await _next(stream))[0] == ROOM_CHANGED

    members.mark_left(world.db, world.room.id, user_id=world.second)
    channel.queue.put_nowait(_room_payload(world.home, world.room.id))
    channel.queue.put_nowait(_board_payload(world.home, task_id=43))
    assert _parsed(await _next(stream))[1]["task_id"] == 43  # the room's event was dropped
    await stream.aclose()


@pytest.mark.asyncio
async def test_a_non_member_in_the_workspace_gets_no_frame_from_the_stream(world, channels, borrowed):
    listener = listener_for(world.db, _device(world.home, world.outsider))
    stream, channel = await _opened(world.home, listener, channels)

    channel.queue.put_nowait(_room_payload(world.home, world.room.id))
    channel.queue.put_nowait(_board_payload(world.home, task_id=44))
    assert _parsed(await _next(stream))[1]["task_id"] == 44
    await stream.aclose()
