"""The Mission planner parses an attached document in a thread, so other requests do not wait for it, and a document
that cannot be read is said to be unreadable instead of its error text being planned from as if it were the document."""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from modules.attachments import extract, store
from modules.coordination.planner import UNREADABLE_ATTACHMENT, _resolve_attachments_for_planning


@pytest.fixture
def resolved(monkeypatch):
    """Resolves one attached document whose stored bytes are ``content``: what the planner is given for it."""
    def _go(content, mime):
        async def get(_attachment_id, _workspace_id):
            return NS(filename="brief.txt", mime=mime, media_type=None)

        async def stored(_attachment_id, _workspace_id):
            return content

        monkeypatch.setattr(store, "get_attachment_store", lambda: NS(get=get, open=stored))
        (attachment,) = asyncio.run(_resolve_attachments_for_planning([str(uuid4())], uuid4()))
        return attachment
    return _go


def test_a_document_is_parsed_in_a_thread(monkeypatch, resolved):
    threads = []

    def read(_content, _mime, _filename, max_chars=None):
        threads.append(threading.get_ident())
        return f"at most {max_chars}"

    monkeypatch.setattr(extract, "extract_text", read)
    assert resolved(b"%PDF", "application/pdf") == {
        "filename": "brief.txt", "content": "at most 30000", "is_image": False}
    assert threads and threading.get_ident() not in threads


@pytest.mark.parametrize("content, mime", [
    (b"PK\x03\x04slides", "application/vnd.oasis.opendocument.text"),   # not text at all
    (b"", "text/plain"),                                                # nothing in it
])
def test_a_document_that_cannot_be_read_says_so(resolved, content, mime):
    assert resolved(content, mime) == {
        "filename": "brief.txt", "content": UNREADABLE_ATTACHMENT, "is_image": False}


def test_a_document_that_opens_with_a_bracket_is_still_the_document(resolved):
    assert resolved(b"[Notes](a.md) for the launch", "text/markdown")["content"] == "[Notes](a.md) for the launch"
