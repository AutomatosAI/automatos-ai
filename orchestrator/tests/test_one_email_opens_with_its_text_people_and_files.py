"""One email opened by its id shows who wrote it, to whom, what it says and its files.

The route asks Gmail for the whole message. The answer carries flat fields (messageId, sender, messageText,
attachmentList), Gmail's raw message with its headers, or both; the list reads the same fields. The spine is faked.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException

import api.widget_email as widget_email
from core.composio.gmail_attachments import download_path

EMAIL_ID, THREAD, FILE_ID = "18f2a9c4d1e0b7a3", "18f2a9c4d1e0b7a0", "ANGjdJ8x-Wq_3vLk0"
ANA = {"email": "ana@example.com", "name": "Ana"}
BO = {"email": "bo@example.com", "name": None}
FIELDS = {
    "messageId": EMAIL_ID, "threadId": THREAD, "subject": "Quote", "sender": "Ana <ana@example.com>",
    "to": "Me <me@example.com>, bo@example.com", "messageTimestamp": "2026-01-05T10:00:00Z",
    "labelIds": ["INBOX", "UNREAD"], "messageText": "See attached.",
    "attachmentList": [{"attachmentId": FILE_ID, "filename": "Quote 42.pdf", "mimeType": "application/pdf"}],
}
HEADERS = [{"name": "From", "value": "Ana <ana@example.com>"}, {"name": "To", "value": "bo@example.com"},
           {"name": "Cc", "value": "bo@example.com"}, {"name": "Subject", "value": "Quote"},
           {"name": "In-Reply-To", "value": "<first@example.com>"}, {"name": "References", "value": "<first@example.com>"}]


@pytest.fixture
def mail(monkeypatch):
    """The mail provider: ``answer`` is what it says; ``calls`` is what it was asked."""
    world = NS(answer=FIELDS, success=True, error=None, calls=[])

    async def spine(_ctx, action, params):
        world.calls.append((action, params))
        return {"success": world.success, "error": world.error,
                "data": {"successful": world.success, "data": world.answer}}

    monkeypatch.setattr(widget_email, "_execute_email_action", spine)
    monkeypatch.setattr(widget_email, "_get_entity_id", lambda _db, _ws: "entity-1")
    return world


def _ctx():
    return NS(workspace_id=uuid4(), user=NS(id="user_1"), auth_type="clerk")


def _open():
    return asyncio.run(widget_email.get_email(EMAIL_ID, _ctx(), MagicMock())).email.model_dump()


def test_an_email_is_read_whole_by_its_id(mail):
    email = _open()

    assert mail.calls == [("GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID", {"message_id": EMAIL_ID, "format": "full"})]
    assert (email["id"], email["thread_id"], email["subject"]) == (EMAIL_ID, THREAD, "Quote")
    assert email["from_address"] == ANA
    assert email["to_addresses"] == [{"email": "me@example.com", "name": "Me"}, BO]
    assert (email["date"], email["is_read"]) == ("2026-01-05T10:00:00Z", False)
    assert (email["body_text"], email["body_html"]) == ("See attached.", None)


def test_a_file_of_the_email_carries_the_path_that_downloads_it(mail):
    email = _open()

    assert email["has_attachments"] is True
    [file] = email["attachments"]
    assert (file["filename"], file["mime_type"]) == ("Quote 42.pdf", "application/pdf")
    assert file["url"] == download_path(EMAIL_ID, FILE_ID, "Quote 42.pdf")


def test_what_the_fields_leave_out_is_read_from_the_headers(mail):
    mail.answer = {"id": EMAIL_ID, "threadId": THREAD, "messageText": "Hello", "payload": {"headers": HEADERS}}

    email = _open()

    assert (email["from_address"], email["to_addresses"], email["cc_addresses"]) == (ANA, [BO], [BO])
    assert email["subject"] == "Quote"
    assert email["in_reply_to"] == email["references"] == "<first@example.com>"
    assert (email["has_attachments"], email["attachments"]) == (False, [])


def test_an_html_email_comes_as_html(mail):
    html = "<html><body><p>See attached.</p></body></html>"
    mail.answer = {**FIELDS, "messageText": html}

    email = _open()

    assert (email["body_text"], email["body_html"]) == (None, html)


def test_an_email_with_only_a_text_still_shows_it(mail):
    mail.answer = {"messageId": EMAIL_ID, "messageText": "Hello"}

    assert _open()["body_text"] == "Hello"


def test_an_email_that_cannot_be_read_is_a_502_with_the_reason(mail):
    mail.success, mail.error = False, "Not found"

    with pytest.raises(HTTPException) as refused:
        _open()

    assert (refused.value.status_code, refused.value.detail) == (502, "Not found")


@pytest.mark.parametrize(("said", "people"), [
    ('"Example, Ana" <ana@example.com>', [("ana@example.com", "Example, Ana")]),
    (["bo@example.com", {"emailAddress": {"address": "ana@example.com", "name": "Ana"}}],
     [("bo@example.com", None), ("ana@example.com", "Ana")]),
    ("Mail system", [("Mail system", None)]),
    (None, []),
], ids=["comma-in-a-name", "a-list-of-both", "no-address", "nobody"])
def test_an_address_field_names_its_people(said, people):
    assert [(person.email, person.name) for person in widget_email._addresses(said)] == people


def _list():
    return asyncio.run(widget_email.list_emails(
        limit=20, page_token=None, query=None, label=None, ctx=_ctx(), db=MagicMock()))


def test_the_list_reads_the_same_fields(mail):
    mail.answer = {"messages": [FIELDS], "nextPageToken": "page-2"}

    page = _list()

    assert mail.calls == [("GMAIL_FETCH_EMAILS", {"max_results": 20})]
    assert (page.total, page.next_page_token) == (1, "page-2")
    [email] = page.model_dump()["emails"]
    assert (email["id"], email["from_address"], email["has_attachments"]) == (EMAIL_ID, ANA, True)
    assert email["to_addresses"] == [{"email": "me@example.com", "name": "Me"}, BO]


@pytest.mark.parametrize(("answer", "ids"), [
    ({"value": [{"id": "outlook-1"}]}, ["outlook-1"]),
    ([{"id": "bare-1"}, "not an email"], ["bare-1"]),
    ({"messages": []}, []),
], ids=["another-name-for-the-list", "a-bare-list", "no-emails"])
def test_the_list_is_found_wherever_the_answer_puts_it(mail, answer, ids):
    mail.answer = answer

    page = _list()

    assert ([email.id for email in page.emails], page.total, page.next_page_token) == (ids, len(ids), None)
