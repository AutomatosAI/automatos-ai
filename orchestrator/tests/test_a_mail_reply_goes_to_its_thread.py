"""A reply from the mail widget goes out in the email's own thread, to whoever sent the email.

Gmail's reply action takes a thread and a recipient. The caller names both, or the route reads what is missing
from the email itself; when that says neither, nothing is sent and the person is told why. A new email's answer
carries the ids of what was sent, as a reply's does. The spine is faked.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

import api.widget_email as widget_email

EMAIL_ID, THREAD, ANA = "18f2a9c4d1e0b7a3", "18f2a9c4d1e0b7a0", "ana@example.com"
READ = {"action": "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID", "params": {"message_id": EMAIL_ID, "format": "metadata"}}
BY_FIELDS = {"messageId": EMAIL_ID, "threadId": THREAD, "sender": f"Ana <{ANA}>"}
BY_HEADERS = {"id": EMAIL_ID, "threadId": THREAD,
              "payload": {"headers": [{"name": "To", "value": "me@example.com"}, {"name": "From", "value": ANA}]}}


@pytest.fixture
def mail(monkeypatch):
    """The mail provider: ``email`` is what reading the message answers; ``calls`` is what it was asked to do."""
    world = NS(email=BY_FIELDS, calls=[], readable=True)

    async def spine(_ctx, action, params):
        world.calls.append({"action": action, "params": params})
        if action == READ["action"]:
            return {"success": world.readable, "error": None if world.readable else "Not found",
                    "data": {"successful": world.readable, "data": world.email}}
        return {"success": True, "error": None,
                "data": {"successful": True, "data": {"id": "m-2", "threadId": THREAD}}}

    monkeypatch.setattr(widget_email, "_execute_email_action", spine)
    monkeypatch.setattr(widget_email, "_get_entity_id", lambda _db, _ws: "entity-1")
    return world


def _reply(**said):
    ctx = NS(workspace_id=uuid4(), user=NS(id="user_1"), auth_type="clerk")
    payload = widget_email.ReplyEmailRequest(body="Thank you", **said)
    return asyncio.run(widget_email.reply_to_email(EMAIL_ID, payload, NS(headers={}), ctx, MagicMock()))


def _sent(**more):
    return {"action": "GMAIL_REPLY_TO_THREAD",
            "params": {"thread_id": THREAD, "recipient_email": ANA, "message_body": "Thank you", **more}}


def test_a_reply_that_names_its_thread_and_recipient_goes_straight_out(mail):
    answer = _reply(thread_id=THREAD, recipient_email=ANA, cc=["bo@example.com"])

    assert mail.calls == [_sent(cc=["bo@example.com"])]
    assert (answer.success, answer.message_id, answer.thread_id) == (True, "m-2", THREAD)


@pytest.mark.parametrize("email", [BY_FIELDS, BY_HEADERS], ids=["fields", "headers"])
def test_what_the_caller_leaves_out_is_read_from_the_email(mail, email):
    mail.email = email

    assert _reply().success is True
    assert mail.calls == [READ, _sent()]


def test_a_recipient_the_caller_named_is_kept_when_the_thread_is_read(mail):
    _reply(recipient_email="accounts@example.com")

    assert mail.calls == [READ, _sent(recipient_email="accounts@example.com")]


@pytest.mark.parametrize("email", [{}, {"threadId": THREAD}, {"sender": ANA}, {"threadId": THREAD, "sender": "Ana"}],
                         ids=["neither", "no-sender", "no-thread", "a-name-only"])
def test_a_reply_with_nobody_or_nowhere_to_go_is_not_sent_and_says_why(mail, email):
    mail.email = email

    answer = _reply()

    assert mail.calls == [READ]
    assert (answer.success, answer.error) == (False, widget_email.REPLY_TARGET_UNKNOWN)


def test_a_reply_to_an_email_that_cannot_be_read_says_the_reason(mail):
    mail.readable = False

    answer = _reply()

    assert mail.calls == [READ]
    assert answer.success is False and "Not found" in answer.error


def test_a_new_emails_answer_carries_the_ids_of_what_was_sent(mail):
    ctx = NS(workspace_id=uuid4(), user=NS(id="user_1"), auth_type="clerk")
    payload = widget_email.SendEmailRequest(to=[ANA], subject="Hello", body="Good morning")

    answer = asyncio.run(widget_email.send_email(payload, NS(headers={}), ctx, MagicMock()))

    assert [call["action"] for call in mail.calls] == ["GMAIL_SEND_EMAIL"]
    assert (answer.success, answer.message_id, answer.thread_id) == (True, "m-2", THREAD)
