"""PRD-293 US-113 (D16): a notice that could not be sent to an outside channel still reaches the bell.

The dispatcher against a ``MagicMock`` session (as ``test_prd128_notification_dispatcher.py``), with the
outside send patched. Proven here:

* A Telegram send that did not go out posts one bell row, for the row's person, and logs what was missed.
* A named channel whose lookup failed does the same.
* When the dispatch already wrote a bell row, a failed outside send adds no second one.
* A sent outside notice adds no bell row; a row that is off or silent is not a failed send.
* An event with no preference row behaves as it always has: one bell row, nothing sent outside.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

# Blessed preamble: dummy POSTGRES_* satisfies the config import chain; nothing here reaches a database.
os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "localhost")
os.environ.setdefault("POSTGRES_PORT", "5432")
os.environ.setdefault("POSTGRES_DB", "test")

import pytest  # noqa: E402

from core.services import notification_dispatcher as nd  # noqa: E402
from core.services.notification_dispatcher import NotificationDispatcher  # noqa: E402

SEND = "core.services.notification_dispatcher.send_workspace_notification"
HAND_OVER = "services.push.fanout.hand_over"
PERSON = 7
CONNECTION = "5b7f6a2e-0c1d-4e2f-9a8b-7c6d5e4f3a2b"
MISSED_LINE = "posted in the bell instead"


def _make_db(pref_rows: list[tuple], *later: Any) -> MagicMock:
    """First execute(): the preferences SELECT; then ``later`` in order; then inserts."""
    db = MagicMock()
    prefs_result = MagicMock()
    prefs_result.fetchall.return_value = pref_rows
    db.execute.side_effect = [prefs_result, *later] + [MagicMock()] * 20
    return db


def _inserts(db: MagicMock) -> list[dict]:
    return [call.args[1] for call in db.execute.call_args_list
            if "INSERT INTO notifications" in str(call.args[0])]


def _dispatch(db: MagicMock, *, sent: bool = True, **event: Any) -> tuple[dict, AsyncMock]:
    send = AsyncMock(return_value=sent)
    with patch.object(NotificationDispatcher, "_load_auto_reporting", lambda self: {}), \
            patch(HAND_OVER, new=MagicMock(return_value=False)), patch(SEND, new=send):
        result = asyncio.run(NotificationDispatcher(db, uuid4()).dispatch(**event))
    return result, send


def _missed_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if MISSED_LINE in r.getMessage()]


# ------------------------------------------------------------------ a failed send


def test_a_telegram_send_that_did_not_go_out_posts_in_the_bell_and_is_logged(caplog):
    db = _make_db([(PERSON, "telegram", True, None)])

    with caplog.at_level(logging.WARNING, logger=nd.__name__):
        result, send = _dispatch(db, sent=False, event_type="heartbeat_complete", title="Heartbeat",
                                 message="All checks passed", user_id=PERSON)

    send.assert_awaited_once()
    assert result == {"dispatched_to": ["in_app"]}
    rows = _inserts(db)
    assert len(rows) == 1
    assert (rows[0]["user_id"], rows[0]["event_type"], rows[0]["title"]) == (PERSON, "heartbeat_complete", "Heartbeat")
    lines = _missed_lines(caplog)
    assert len(lines) == 1 and "heartbeat_complete" in lines[0] and "telegram" in lines[0]


def test_a_workspace_row_that_did_not_go_out_posts_a_bell_row_for_the_workspace():
    db = _make_db([(None, "slack", True, None)])

    result, _ = _dispatch(db, sent=False, event_type="task_complete", title="Task done")

    assert result == {"dispatched_to": ["in_app"]}
    assert [row["user_id"] for row in _inserts(db)] == [None]


def test_a_named_channel_whose_lookup_failed_posts_in_the_bell(caplog):
    db = _make_db([(PERSON, "channel", True, CONNECTION)], RuntimeError("lookup failed"))

    with caplog.at_level(logging.WARNING, logger=nd.__name__):
        result, send = _dispatch(db, event_type="mission_complete", title="Mission done", user_id=PERSON)

    send.assert_not_awaited()
    assert result == {"dispatched_to": ["in_app"]}
    assert len(_inserts(db)) == 1
    assert any("channel" in line for line in _missed_lines(caplog))


def test_a_bell_row_already_written_is_not_written_twice(caplog):
    db = _make_db([(None, "in_app", True, None), (None, "telegram", True, None)])

    with caplog.at_level(logging.WARNING, logger=nd.__name__):
        result, _ = _dispatch(db, sent=False, event_type="report_submitted", title="Report ready")

    assert result == {"dispatched_to": ["in_app"]}
    assert len(_inserts(db)) == 1
    assert _missed_lines(caplog) == []


# ------------------------------------------------------------------ nothing changes


def test_a_sent_outside_notice_adds_no_bell_row():
    db = _make_db([(PERSON, "telegram", True, None)])

    result, send = _dispatch(db, sent=True, event_type="heartbeat_complete", title="Heartbeat", user_id=PERSON)

    send.assert_awaited_once()
    assert result == {"dispatched_to": ["telegram"]}
    assert _inserts(db) == []


@pytest.mark.parametrize("row", [(PERSON, "telegram", False, None), (PERSON, "silent", True, None)])
def test_a_row_that_is_off_or_silent_is_not_a_failed_send(row, caplog):
    db = _make_db([row])

    with caplog.at_level(logging.WARNING, logger=nd.__name__):
        result, send = _dispatch(db, sent=False, event_type="agent_error", title="Agent stopped", user_id=PERSON)

    send.assert_not_awaited()
    assert result == {"dispatched_to": []}
    assert _inserts(db) == []
    assert _missed_lines(caplog) == []


@pytest.mark.parametrize("event_type", ["heartbeat_complete", "credits_low", "watch_escalation"])
def test_an_event_with_no_preference_row_rings_the_bell_once_and_sends_nothing_outside(event_type):
    db = _make_db([])

    result, send = _dispatch(db, sent=False, event_type=event_type, title="Something happened")

    assert result == {"dispatched_to": ["in_app"]}
    assert len(_inserts(db)) == 1
    send.assert_not_awaited()
