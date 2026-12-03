"""PRD-289 Wave 4 (US-402): a room mention comes from a real mention only.

``room_mention`` is a valid event type so that a person's push switch for it can be saved. Nothing else
may raise one:

* The agent tool ``platform_send_notification`` refuses it with the answer it gives for an event type it
  does not know, and the list it offers does not name it; nothing is dispatched and nothing committed.
* ``NotificationDispatcher.dispatch`` refuses it, whoever calls: no preference read, no bell row, no
  Telegram, Slack or webhook line, no push, under any severity or route; it logs the workspace's id only.

No database: the dispatcher runs against a ``MagicMock`` session (``test_prd266_dispatcher_push.py``'s
rig). That the announcer's own path still pushes is proven on Postgres in
``test_prd289_w4_room_mention_push.py``.
"""
from __future__ import annotations

import asyncio
import logging
import os
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest

# Blessed preamble: dummy POSTGRES_* satisfies the config import chain when the suite's
# own environment does not set it (CI does, and these defaults never override it).
os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "localhost")
os.environ.setdefault("POSTGRES_PORT", "5432")
os.environ.setdefault("POSTGRES_DB", "test")

from core.services.notification_dispatcher import (  # noqa: E402
    ROOM_MENTION_EVENT,
    VALID_EVENT_TYPES,
    NotificationDispatcher,
)
from modules.tools.discovery.handlers_auto_reporting import send_notification  # noqa: E402
from services.push.payload import ROOM_MENTION  # noqa: E402

WS = UUID("5e0c4c8e-2f6a-4d3e-9a7b-1c2d3e4f5a70")
ROW_ID = UUID("6f1c2d3e-4a5b-4c6d-8e9f-0a1b2c3d4e60")
PERSON = 7
TITLE = "Ed mentioned you in Launch"
TEXT = "the launch moves to Friday"
HAND_OVER = "services.push.fanout.hand_over"
SEND = "core.services.notification_dispatcher.send_workspace_notification"
ROUTED: dict[str, Any] = {"enabled": True, "routes": {ROOM_MENTION: "telegram"}, "quiet_hours": {"enabled": False}}


def _db() -> MagicMock:
    """A session whose every ``execute`` would read a telegram row and write a bell row."""
    db = MagicMock()
    result = MagicMock()
    result.fetchall.return_value = [(None, "telegram", True, None), (PERSON, "in_app", True, None)]
    result.scalar.return_value = ROW_ID
    db.execute.return_value = result
    return db


def _dispatch(db: MagicMock, **event: Any) -> tuple[dict, MagicMock, AsyncMock]:
    handed, send = MagicMock(return_value=True), AsyncMock(return_value=True)
    with patch.object(NotificationDispatcher, "_load_auto_reporting", lambda self: ROUTED), \
            patch(HAND_OVER, new=handed), patch(SEND, new=send):
        result = asyncio.run(NotificationDispatcher(db, WS).dispatch(**event))
    return result, handed, send


def _tool(params: dict) -> tuple[dict, AsyncMock, MagicMock]:
    db = MagicMock()
    dispatch = AsyncMock(return_value={"dispatched_to": ["in_app"]})
    with patch.object(NotificationDispatcher, "dispatch", new=dispatch):
        answer = asyncio.run(send_notification(db, WS, params))
    return answer, dispatch, db


# --------------------------------------------------------------------------- the constant


def test_the_dispatcher_names_the_push_types_room_mention():
    assert ROOM_MENTION_EVENT == ROOM_MENTION == "room_mention"
    assert ROOM_MENTION_EVENT in VALID_EVENT_TYPES  # the push switch for it can be saved


# --------------------------------------------------------------------------- the agent tool


def test_the_tool_refuses_a_room_mention_as_it_refuses_an_unknown_event_type():
    refused, dispatch, db = _tool({"event_type": ROOM_MENTION, "title": TITLE, "message": TEXT})
    unknown, _dispatch_unknown, _db_unknown = _tool({"event_type": "no_such_event", "title": TITLE})

    assert refused == unknown
    assert refused["success"] is False
    dispatch.assert_not_awaited()
    db.commit.assert_not_called()


def test_the_list_the_tool_offers_does_not_name_room_mention():
    answer, _dispatch, _db = _tool({"event_type": "no_such_event", "title": TITLE})

    offered = answer["error"].split(": ", 1)[1].split(", ")
    assert ROOM_MENTION not in offered
    assert set(offered) == VALID_EVENT_TYPES - {ROOM_MENTION}


def test_the_tool_still_sends_another_event():
    answer, dispatch, db = _tool({"event_type": "task_complete", "title": "Task done"})

    assert answer["success"] is True
    dispatch.assert_awaited_once()
    assert dispatch.await_args.kwargs["event_type"] == "task_complete"
    db.commit.assert_called_once()


# --------------------------------------------------------------------------- the dispatcher


@pytest.mark.parametrize("severity", [None, "info", "urgent", "security"])
def test_dispatch_refuses_a_room_mention_whoever_calls(severity):
    db = _db()

    result, hand_over, send = _dispatch(
        db, event_type=ROOM_MENTION, title=TITLE, message=TEXT, link_type="room", link_id=str(uuid4()),
        user_id=PERSON, severity=severity, message_id=str(uuid4()))

    assert result == {"dispatched_to": []}
    db.execute.assert_not_called()  # no preference read, no bell row
    send.assert_not_awaited()  # no Telegram, Slack or webhook line
    hand_over.assert_not_called()  # no push from here


def test_the_refusal_logs_the_workspace_id_and_none_of_the_text(caplog):
    with caplog.at_level(logging.WARNING, logger="core.services.notification_dispatcher"):
        _dispatch(_db(), event_type=ROOM_MENTION, title=TITLE, message=TEXT)

    logged = " ".join(record.getMessage() for record in caplog.records)
    assert str(WS) in logged and ROOM_MENTION in logged
    assert TITLE not in logged and TEXT not in logged


def test_dispatch_still_sends_another_event_down_the_same_route():
    db = _db()

    result, _hand_over, _send = _dispatch(db, event_type="task_complete", title="Task done")

    assert result["dispatched_to"]
    db.execute.assert_called()
