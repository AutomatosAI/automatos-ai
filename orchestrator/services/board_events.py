"""PRD-180 S1 (F090) — real-time board-event fan-out via Postgres LISTEN/NOTIFY.

The board SSE was a timed ping with zero subscribers; the Command Centre polled.
This module makes push honest: every board-task mutation fires ``pg_notify`` on
the ``board_events`` channel, and the SSE ``LISTEN``s that channel and forwards
each event to the subscribed client — so the Command Centre sees a status change
sub-second instead of on a poll tick.

One connection hears the channel for the whole process (``core.database.channel_listener``)
and each payload is handed to every open stream's ``asyncio.Queue``, which its async
generator drains (``_Streams``): an open tab costs a queue, not a database connection.
NOTIFY buys latency, not correctness: when the connection drops and is back, every stream
sends its client a board refresh, as when the client connects.

The dispatch channel (``board_task_available``) is deliberately separate — it is
a claimant wakeup for the dispatch loop, not a UI refresh signal.

The same channel carries ``chat_changed`` (PRD-205 S7) and ``suggestion_changed``
(PRD-268 US-C08); the SSE forwards each under its own name. It also carries ``room_changed``
(PRD-289 Wave 1, US-107), which the SSE sends under its own name to a listener only when the server
has just read that the listener is an active member of the room, still active in the workspace
(``services.rooms.delivery``), or that the event itself names them as having lost the room
(``services.rooms.departures``); to anyone else, or on any error, it is dropped.
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
from typing import TYPE_CHECKING, AsyncIterator, Callable, FrozenSet, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.database.channel_listener import ChannelListener

if TYPE_CHECKING:
    from services.rooms.delivery import RoomListener

logger = logging.getLogger(__name__)

# Clients LISTEN on this channel; every board-task mutation NOTIFYs it. Distinct
# from the dispatcher's ``board_task_available`` (a claimant wakeup, not a UI ping).
NOTIFY_CHANNEL = "board_events"
# PRD-268 US-C08: a suggestion was made, started, hidden or expired.
SUGGESTION_CHANGED = "suggestion_changed"
# PRD-289 W1: a message in a room was saved (or a room changed). Forwarded to the room's members only.
ROOM_CHANGED = "room_changed"
# Events the SSE forwards under their own name; every other one is the board refresh.
NAMED_EVENTS = frozenset({"chat_changed", SUGGESTION_CHANGED, ROOM_CHANGED})
# A room event's frame carries exactly these fields: ids only, never a person or a message's words.
ROOM_FRAME_FIELDS = ("workspace_id", "chat_id", "message_id", "event")


def notify_board_event(
    db: Session,
    *,
    workspace_id,
    task_id: int,
    status: str,
    event: str = "task_changed",
) -> None:
    """Fire ``pg_notify`` so subscribed Command Centres refresh sub-second.

    Best-effort by design: a failed NOTIFY only costs the client its next
    heartbeat's latency, never correctness, so it never raises into the caller's
    request path. The payload is small and JSON so the SSE can forward it as-is.
    """
    try:
        payload = json.dumps(
            {
                "workspace_id": str(workspace_id),
                "task_id": task_id,
                "status": status,
                "event": event,
            }
        )
        db.execute(
            text("SELECT pg_notify(:chan, :payload)"),
            {"chan": NOTIFY_CHANNEL, "payload": payload},
        )
    except Exception:  # noqa: BLE001 — NOTIFY is an optimisation, not a guarantee
        logger.debug(
            "[board_events] pg_notify failed for task %s", task_id, exc_info=True
        )


def notify_chat_event(
    db: Session,
    *,
    workspace_id,
    chat_id: str,
    user_id: int,
    event: str = "chat_changed",
) -> None:
    """PRD-205 S7: fire ``pg_notify`` when a background message lands in a
    chat, on the SAME channel the Command Centre already LISTENs - one new
    event value, zero new transport. The payload carries ``user_id`` so the
    client drops events for other users (the SSE lane's workspace filter is
    unchanged). Best-effort like its sibling: never raises into the caller.
    """
    try:
        payload = json.dumps(
            {
                "workspace_id": str(workspace_id),
                "chat_id": str(chat_id),
                "user_id": int(user_id),
                "event": event,
            }
        )
        db.execute(
            text("SELECT pg_notify(:chan, :payload)"),
            {"chan": NOTIFY_CHANNEL, "payload": payload},
        )
    except Exception:  # noqa: BLE001 - NOTIFY is an optimisation, not a guarantee
        logger.debug(
            "[board_events] pg_notify failed for chat %s", chat_id, exc_info=True
        )


def notify_suggestion_event(
    db: Session,
    *,
    workspace_id,
    suggestion_id,
    user_id: int,
    status: str,
) -> None:
    """PRD-268 US-C08: fire ``pg_notify`` when a suggestion changes (made, started,
    hidden or expired), on the SAME channel, as ``suggestion_changed``. The payload
    names ids and the new status only, never the suggestion's words; ``user_id``
    lets a client drop another person's, as with ``chat_changed``. The NOTIFY runs
    in a savepoint, so one that fails leaves the caller's transaction usable.
    Best-effort like its siblings: never raises into the caller.
    """
    try:
        payload = json.dumps(
            {
                "workspace_id": str(workspace_id),
                "suggestion_id": str(suggestion_id),
                "user_id": int(user_id),
                "status": str(status),
                "event": SUGGESTION_CHANGED,
            }
        )
        with db.begin_nested():
            db.execute(
                text("SELECT pg_notify(:chan, :payload)"),
                {"chan": NOTIFY_CHANNEL, "payload": payload},
            )
    except Exception:  # noqa: BLE001 - NOTIFY is an optimisation, not a guarantee
        logger.exception(
            "[board_events] pg_notify failed for suggestion %s", suggestion_id
        )


def notify_room_event(
    db: Session,
    *,
    workspace_id,
    chat_id,
    message_id=None,
) -> None:
    """PRD-289 Wave 1: fire ``pg_notify`` when a message lands in a room (``message_id``), or the room
    changes (None), on the SAME channel, as ``room_changed``. The payload is ids only,
    ``{workspace_id, chat_id, message_id, event}``, and carries NO ``user_id``: who may receive it is
    the room's membership, read on the server for each listener (``services.rooms.delivery``), never a
    client's filter. The NOTIFY runs in a savepoint, so one that fails leaves the
    caller's transaction usable; it is sent when the caller commits. Best-effort like its siblings:
    never raises into the caller.
    """
    try:
        payload = json.dumps(
            {
                "workspace_id": str(workspace_id),
                "chat_id": str(chat_id),
                "message_id": None if message_id is None else str(message_id),
                "event": ROOM_CHANGED,
            }
        )
        with db.begin_nested():
            db.execute(
                text("SELECT pg_notify(:chan, :payload)"),
                {"chan": NOTIFY_CHANNEL, "payload": payload},
            )
    except Exception:  # noqa: BLE001 - NOTIFY is an optimisation, not a guarantee
        logger.exception("[board_events] pg_notify failed for room %s", chat_id)


# What a stream is handed when events may have been missed (the connection dropped and is back).
MISSED: None = None


class _Streams:
    """This process's open streams, and the one listener that feeds them all.

    The first stream starts the listener, and it stays for the life of the process: a tab that
    closes and opens again finds it listening. The set of streams is replaced, never changed in
    place, so the listener's thread reads it without the lock.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open: FrozenSet["_SSEListener"] = frozenset()
        self.listener: Optional[ChannelListener] = None

    def add(self, stream: "_SSEListener") -> None:
        with self._lock:
            self._open = self._open | {stream}
            if self.listener is None or not self.listener.is_alive():
                self.listener = ChannelListener(NOTIFY_CHANNEL, self.tell, lambda: self.tell(MISSED))
                self.listener.start()

    def remove(self, stream: "_SSEListener") -> None:
        with self._lock:
            self._open = self._open - {stream}

    def tell(self, payload: Optional[str]) -> None:
        """Hand ``payload`` to every open stream (on the listener's thread)."""
        for stream in self._open:
            stream.put(payload)


_streams = _Streams()


class _SSEListener:
    """One stream's place among the process's streams: what it is told lands on its queue, on its loop."""

    def __init__(self, queue: "asyncio.Queue[Optional[str]]", loop: "asyncio.AbstractEventLoop") -> None:
        self._queue = queue
        self._loop = loop

    def start(self) -> None:
        _streams.add(self)

    def stop(self) -> None:
        _streams.remove(self)

    def put(self, payload: Optional[str]) -> None:
        try:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, payload)
        except RuntimeError:  # its event loop has closed, so nobody is reading the stream any more
            logger.debug("[board_events] a stream's event loop has closed; the stream is dropped")
            self.stop()


# Whether this stream's listener receives the event of room ``chat_id``; the generator supplies it.
RoomPredicate = Callable[[str], bool]


def _no_room(_chat_id: str) -> bool:
    """The default: no room's event is sent (fail closed)."""
    return False


async def board_event_stream(
    workspace_id: str,
    *,
    heartbeat_seconds: float,
    listening_as: Optional["RoomListener"] = None,
) -> AsyncIterator[str]:
    """Yield SSE frames for one workspace, driven by real NOTIFY events.

    Emits a ``board_changed`` frame on connect (so the client renders current
    state immediately), then forwards every ``board_events`` NOTIFY whose payload
    is for *this* workspace as a ``board_changed`` frame carrying the changed
    task's id + status. A heartbeat comment (``:hb``) every ``heartbeat_seconds``
    keeps the connection alive and lets the client detect a dead stream — it does
    NOT drive refreshes (real events do). When events may have been missed (``MISSED``),
    the connect frame is sent again.

    Workspace isolation is enforced here: notifications for other workspaces are
    dropped, so a tenant only ever sees its own board changes.

    PRD-289 W1 (US-107): ``listening_as`` is who is listening, resolved once by the route
    (``services.rooms.delivery.room_listener``): plain values, never the request's
    session. A ``room_changed`` event is sent only when the membership read made for
    it, now, off the event loop and on a session of its own, says this listener
    receives it (``_room_predicate``); with no one, no room's event is sent.
    """
    loop = asyncio.get_running_loop()
    queue: "asyncio.Queue[Optional[str]]" = asyncio.Queue()
    listener = _SSEListener(queue, loop)
    listener.start()

    try:
        # Initial sync frame so the client renders immediately, not on first event.
        yield _frame("board_changed", {"workspace_id": workspace_id})

        while True:
            try:
                payload = await asyncio.wait_for(
                    queue.get(), timeout=heartbeat_seconds
                )
            except asyncio.TimeoutError:
                # No event this window → heartbeat comment (connection liveness).
                yield ": hb\n\n"
                continue

            if payload is MISSED:
                yield _frame("board_changed", {"workspace_id": workspace_id})
                continue
            may_receive_room = await _room_predicate(payload, workspace_id, listening_as)
            frame = frame_for_payload(payload, workspace_id, may_receive_room)
            if frame is None:
                # Malformed, another tenant's event, or a room's event this listener may
                # not receive — never leak cross-workspace or across a room's membership.
                continue
            yield frame
    except asyncio.CancelledError:
        # Client disconnected — tear the listener down and exit cleanly.
        raise
    finally:
        listener.stop()


async def _room_predicate(
    payload: str, workspace_id: str, listener: Optional["RoomListener"]
) -> RoomPredicate:
    """For a room's event in this workspace: whether this listener receives it, read
    now on the server (``services.rooms.delivery``; any error there is False). A person
    the event names as having lost the room receives that one event. For any other
    payload no read is made, and no room's event is sent."""
    chat_id = room_event_chat(payload, workspace_id)
    if chat_id is None or listener is None:
        return _no_room
    # Imported here, as the listener imports its engine: the rooms and auth packages
    # stay out of this module's import, which every notifier loads.
    from services.rooms.delivery import may_receive_room_event
    from services.rooms.departures import lost_by

    allowed = await may_receive_room_event(listener, chat_id, lost_by=lost_by(payload))
    return lambda wanted: allowed and wanted == chat_id


def room_event_chat(payload: str, workspace_id: str) -> Optional[str]:
    """The room a ``room_changed`` payload for ``workspace_id`` names; None for any
    other payload, another workspace's, or one that names no room."""
    data = _parse_payload(payload)
    if data is None or data.get("workspace_id") != workspace_id or data.get("event") != ROOM_CHANGED:
        return None
    chat_id = data.get("chat_id")
    return chat_id if isinstance(chat_id, str) and chat_id else None


def frame_for_payload(
    payload: str, workspace_id: str, may_receive_room: RoomPredicate = _no_room
) -> Optional[str]:
    """Pure routing decision: SSE frame for a NOTIFY payload, or ``None`` to drop.

    Drops anything not destined for ``workspace_id`` (the tenant-isolation gate)
    and anything malformed. Kept pure (no I/O) so the isolation + framing logic is
    unit-testable without a Postgres connection — the PG NOTIFY channel is the
    only thing that needs mocking, and it is mocked by feeding payloads here.

    PRD-289 W1: a ``room_changed`` event is framed only when ``may_receive_room``
    says this stream's listener receives that room's event; the membership read
    behind it is the generator's. The default sends none (fail closed).
    """
    data = _parse_payload(payload)
    if data is None or data.get("workspace_id") != workspace_id:
        return None
    event = data.get("event")
    if event == ROOM_CHANGED:
        return _room_frame(data, may_receive_room)
    # PRD-205 S7: chat events keep their name so the client can route them
    # to the open conversation; PRD-268 US-C08: so do suggestion events, so a
    # card refetches its suggestions. Everything else stays the board refresh.
    if isinstance(event, str) and event in NAMED_EVENTS:
        return _frame(event, data)
    return _frame("board_changed", data)


def _room_frame(data: dict, may_receive_room: RoomPredicate) -> Optional[str]:
    """A room's frame, ``{workspace_id, chat_id, message_id, event}`` and nothing
    else, for a listener the predicate lets receive it; otherwise None."""
    chat_id = data.get("chat_id")
    if not isinstance(chat_id, str) or not chat_id or not may_receive_room(chat_id):
        return None
    return _frame(ROOM_CHANGED, {field: data.get(field) for field in ROOM_FRAME_FIELDS})


def _frame(event: str, data: dict) -> str:
    """Format one SSE frame (``event:`` + ``data:``)."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _parse_payload(payload: str) -> Optional[dict]:
    """Parse a NOTIFY payload as JSON; ``None`` on anything malformed."""
    try:
        parsed = json.loads(payload)
        return parsed if isinstance(parsed, dict) else None
    except (ValueError, TypeError):
        return None
