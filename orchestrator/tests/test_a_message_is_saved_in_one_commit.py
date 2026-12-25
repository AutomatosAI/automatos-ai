"""Saving a chat message is one commit, and reading a chat's messages leaves the bulky records behind.

A save committed the message, read it back, read its chat and committed again for the chat's time. And every read of a
chat brought each reply's stored prompt trace and retrieval record, which no reader of the list uses. A stand-in
session; the query is read as SQL. No database.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from types import SimpleNamespace as NS

from sqlalchemy.orm import Query, Session

from consumers.chatbot import service as svc
from core.models import Message

CHAT_ID = str(uuid.UUID(int=1))
WORKSPACE = uuid.UUID(int=2)
LONG_AGO = datetime(2020, 1, 1)


class _Session:
    """Notes what is asked of it, in order; every query finds ``chat``."""

    def __init__(self, chat):
        self.chat, self.steps = chat, []

    def query(self, *_what):
        return self

    def filter(self, *_how):
        return self

    def first(self):
        self.steps.append("read the chat")
        return self.chat

    def add(self, message):
        self.steps.append("add")
        self.message = message

    def commit(self):
        self.steps.append("commit")
        self.moved_by_the_commit = self.chat is not None and self.chat.updated_at > LONG_AGO

    def refresh(self, _message):
        self.steps.append("refresh")


def _save(monkeypatch, chat):
    monkeypatch.setattr(svc, "message_workspace", lambda db, workspace_id: WORKSPACE)
    db = _Session(chat)
    saved = svc.ChatService(db).save_message(CHAT_ID, "user", [{"type": "text", "text": "hi"}], workspace_id=WORKSPACE)
    return db, saved


def test_the_message_and_its_chats_time_are_saved_together(monkeypatch):
    db, saved = _save(monkeypatch, NS(updated_at=LONG_AGO))

    assert db.steps == ["read the chat", "add", "commit", "refresh"]
    assert db.moved_by_the_commit                        # the chat's time is in the one commit
    assert saved is db.message and (str(saved.chat_id), saved.workspace_id) == (CHAT_ID, WORKSPACE)


def test_a_message_whose_chat_is_not_found_is_still_handed_to_the_database(monkeypatch):
    """The database refuses it, as before: the save never passes one off as saved."""
    db, _saved = _save(monkeypatch, None)
    assert db.steps == ["read the chat", "add", "commit", "refresh"]


def test_a_chats_messages_are_read_without_their_trace_and_retrieval_record(monkeypatch):
    asked = []
    monkeypatch.setattr(Query, "all", lambda self: asked.append(str(self)) or [])

    assert svc.ChatService(Session()).get_messages_by_chat_id(CHAT_ID) == []

    table = Message.__tablename__
    assert f"{table}.parts" in asked[0] and f"{table}.source" in asked[0]
    assert f"{table}.context_trace" not in asked[0] and f"{table}.retrieval_context" not in asked[0]
