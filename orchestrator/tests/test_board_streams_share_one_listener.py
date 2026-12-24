"""An open board stream costs the process a queue, not a database connection (``services.board_events``).

Every Chat, Command Center and Rooms tab keeps a stream open. One listener on the channel feeds them all:
each held a connection of the app's pool before, so about thirty open tabs left a worker none for its
requests. When that listener's connection dropped and is back, every stream refreshes its client's board.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from services import board_events

WAIT = 5.0
HEARTBEAT = 30.0
WS, OTHER_WS = "11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222"


class _Channel:
    """The listener's thread, replaced: the test says what it hears."""

    made: list = []

    def __init__(self, channel, on_payload, on_gap):
        self.channel, self.on_payload, self.on_gap, self.alive = channel, on_payload, on_gap, False
        type(self).made.append(self)

    def start(self):
        self.alive = True

    def is_alive(self):
        return self.alive


@pytest.fixture
def listeners(monkeypatch):
    monkeypatch.setattr(_Channel, "made", [])
    monkeypatch.setattr(board_events, "ChannelListener", _Channel)
    monkeypatch.setattr(board_events, "_streams", board_events._Streams())
    return _Channel.made


def _moved(workspace, task_id):
    return json.dumps({"workspace_id": workspace, "task_id": task_id, "status": "done", "event": "task_changed"})


async def _open(workspace):
    stream = board_events.board_event_stream(workspace, heartbeat_seconds=HEARTBEAT)
    await _next(stream)  # the frame every client gets as it connects
    return stream


async def _next(stream):
    name, body = (await asyncio.wait_for(stream.__anext__(), timeout=WAIT)).split("\ndata: ", 1)
    return name.removeprefix("event: "), json.loads(body)


@pytest.mark.asyncio
async def test_forty_open_streams_share_one_listener_and_each_hears_its_own_workspace(listeners):
    ours = [await _open(WS) for _ in range(40)]
    theirs = await _open(OTHER_WS)
    (listener,) = listeners
    assert listener.channel == board_events.NOTIFY_CHANNEL

    listener.on_payload(_moved(WS, 5))
    listener.on_payload(_moved(OTHER_WS, 6))
    assert {(await _next(stream))[1]["task_id"] for stream in ours} == {5}
    assert (await _next(theirs))[1]["task_id"] == 6

    for stream in (*ours, theirs):
        await stream.aclose()


@pytest.mark.asyncio
async def test_a_closed_stream_is_dropped_and_the_next_one_finds_the_same_listener(listeners):
    first = await _open(WS)
    await first.aclose()
    assert not board_events._streams._open

    second = await _open(WS)
    (listener,) = listeners
    listener.on_payload(_moved(WS, 7))
    assert (await _next(second))[1]["task_id"] == 7
    await second.aclose()


@pytest.mark.asyncio
async def test_after_a_gap_every_stream_refreshes_its_clients_board(listeners):
    streams = [await _open(WS), await _open(OTHER_WS)]
    listeners[0].on_gap()
    assert [await _next(stream) for stream in streams] == [
        ("board_changed", {"workspace_id": WS}), ("board_changed", {"workspace_id": OTHER_WS})]
    for stream in streams:
        await stream.aclose()


@pytest.mark.asyncio
async def test_a_listener_that_ended_is_started_again_by_the_next_stream(listeners):
    first = await _open(WS)
    listeners[0].alive = False
    second = await _open(WS)
    assert len(listeners) == 2
    listeners[1].on_payload(_moved(WS, 8))
    assert [(await _next(stream))[1]["task_id"] for stream in (first, second)] == [8, 8]
    await first.aclose()
    await second.aclose()


def test_a_stream_whose_event_loop_has_closed_is_dropped(listeners):
    loop = asyncio.new_event_loop()
    stream = board_events._SSEListener(asyncio.Queue(), loop)
    stream.start()
    loop.close()
    listeners[0].on_payload(_moved(WS, 9))
    assert not board_events._streams._open
