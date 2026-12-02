"""PRD-289 Wave 1 (§5.7): a room's event on the workspace's stream, sent to the room's members only.

* ``notify_room_event`` fires ``pg_notify`` on the board channel, in a savepoint, with the payload
  ``{workspace_id, chat_id, message_id, event: "room_changed"}`` and no ``user_id``; a NOTIFY that fails
  never reaches the caller.
* ``frame_for_payload`` frames a ``room_changed`` event only when the stream's predicate says its
  listener receives that room's event (US-107; the membership read behind the predicate is
  ``services.rooms.delivery``, proven in ``test_prd289_w1_room_event_delivery.py``). With no
  predicate it sends none (fail closed), and another workspace's room event is never sent.
  ``chat_changed``, ``suggestion_changed`` and the board refresh are forwarded as before.

The foundation's test that the stream dropped every room event was written to be replaced by this
rule, and is: what the primitive sends now reaches a member, and nobody else.

No database: the session is mocked, and the stream's routing is the pure ``frame_for_payload``.
"""
from __future__ import annotations

import json
import uuid
from unittest.mock import MagicMock

from services import board_events
from services.board_events import NOTIFY_CHANNEL, ROOM_CHANGED, frame_for_payload, notify_room_event


def _sent(db: MagicMock) -> dict:
    (statement, params), _ = db.execute.call_args
    assert "pg_notify" in str(statement) and params["chan"] == NOTIFY_CHANNEL
    return json.loads(params["payload"])


def test_the_payload_is_ids_only_and_names_no_person():
    db = MagicMock()
    ws, chat, message = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

    notify_room_event(db, workspace_id=ws, chat_id=chat, message_id=message)

    assert _sent(db) == {"workspace_id": str(ws), "chat_id": str(chat), "message_id": str(message),
                         "event": "room_changed"}
    assert "user_id" not in _sent(db)
    db.begin_nested.assert_called_once()  # a failed NOTIFY leaves the caller's transaction usable


def test_a_room_change_without_a_message_carries_a_null_message_id():
    db = MagicMock()
    notify_room_event(db, workspace_id="ws-1", chat_id="room-1")
    assert _sent(db)["message_id"] is None and _sent(db)["event"] == ROOM_CHANGED


def test_a_failed_notify_never_reaches_the_caller(caplog):
    db = MagicMock()
    db.execute.side_effect = RuntimeError("connection gone")

    notify_room_event(db, workspace_id="ws-1", chat_id="room-1", message_id="m-1")  # no raise

    assert "pg_notify failed for room room-1" in caplog.text


def test_with_no_predicate_the_stream_sends_no_room_event_and_never_another_workspaces():
    ws = str(uuid.uuid4())
    payload = json.dumps({"workspace_id": ws, "chat_id": "room-1", "message_id": "m-1", "event": ROOM_CHANGED})
    assert frame_for_payload(payload, ws) is None  # fail closed: nobody said this listener is a member
    assert frame_for_payload(payload, str(uuid.uuid4()), lambda _chat: True) is None


def test_what_the_primitive_sends_reaches_a_member_and_nobody_else():
    db = MagicMock()
    ws, chat, message = str(uuid.uuid4()), uuid.uuid4(), uuid.uuid4()
    notify_room_event(db, workspace_id=ws, chat_id=chat, message_id=message)
    (_, params), _ = db.execute.call_args

    frame = frame_for_payload(params["payload"], ws, lambda asked: asked == str(chat))

    assert frame.startswith("event: room_changed\n")
    assert json.loads(frame.split("data: ", 1)[1]) == {
        "workspace_id": ws, "chat_id": str(chat), "message_id": str(message), "event": ROOM_CHANGED}
    assert frame_for_payload(params["payload"], ws, lambda _chat: False) is None


def test_the_other_events_are_forwarded_as_before():
    ws = str(uuid.uuid4())
    chat = json.dumps({"workspace_id": ws, "chat_id": "c-1", "user_id": 3, "event": "chat_changed"})
    suggestion = json.dumps({"workspace_id": ws, "suggestion_id": "s-1", "user_id": 3, "status": "made",
                             "event": board_events.SUGGESTION_CHANGED})
    board = json.dumps({"workspace_id": ws, "task_id": 9, "status": "done", "event": "task_changed"})
    assert frame_for_payload(chat, ws).startswith("event: chat_changed\n")
    assert frame_for_payload(suggestion, ws).startswith("event: suggestion_changed\n")
    assert frame_for_payload(board, ws).startswith("event: board_changed\n")
