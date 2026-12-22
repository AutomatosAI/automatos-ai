"""PRD-289 Wave 1 (US-102, §5.2): one place decides who may open a chat, on ``/api/chat``.

The eight routes that compared ``chats.user_id`` with the caller (``_open_chat`` for ``POST /api/chat``,
vote, get, messages, delete, rename, switch-agent and cancel) call ``services.rooms.access`` instead.

* A personal chat keeps today's answers: the owner passes, someone else's chat is 403 "Access denied",
  a chat that does not exist is 404 "Chat not found" (and a new chat on ``POST /api/chat``).
* A room is, on every one of them, an id that does not exist, presented by its creator (whose id
  ``chats.user_id`` holds) or by anyone else: 404 "Chat not found", or a new personal chat on
  ``POST /api/chat``, and nothing is done to it (no delete, rename, cancel or vote).
* No route in ``api/chat.py`` compares ``user_id`` itself, and ``_open_chat`` keeps its server-key wrapper.

The routes are called directly with a fake ChatService and a mocked session: no database.
"""
from __future__ import annotations

import ast
import asyncio
import uuid
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

import api.chat as chat_api
from api.chat_models import ChatRequest, MessagePart
from services.rooms import access

OWNER, OTHER = 7, 8
NOW = datetime(2026, 12, 2, 12, 0, 0)
CTX = NS(workspace_id=uuid.uuid4(), user=NS(id=OWNER))
CHAT_PY = Path(__file__).resolve().parents[1] / "api" / "chat.py"


def _chat(owner: int, kind: str = "user", room_kind=None) -> NS:
    return NS(id=uuid.uuid4(), user_id=owner, kind=kind, room_kind=room_kind, title="t", created_at=NOW,
              updated_at=NOW, visibility="private", last_context={})


class _Chats:
    """The routes' ChatService: one chat (or none) by any id, and a record of every write asked for."""

    def __init__(self, chat):
        self.chat = chat
        self.writes = []

    def __call__(self, db):  # stands in for the ChatService class
        return self

    def get_chat(self, chat_id, workspace_id=None):
        return self.chat

    def get_messages_by_chat_id(self, chat_id):
        return []

    def create_chat(self, **fields):
        self.writes.append(("create", fields["user_id"]))
        return NS(id=uuid.uuid4())

    def delete_chat(self, chat_id):
        self.writes.append(("delete", chat_id))
        return True

    def update_chat_title(self, chat_id, title):
        self.writes.append(("rename", chat_id))
        return True

    def vote_message(self, chat_id, message_id, is_upvoted):
        self.writes.append(("vote", chat_id))
        return False  # no feedback row to write


class _Turns:
    def __init__(self, writes):
        self.writes = writes

    async def is_in_flight(self, chat_id):
        return False

    async def request_cancel(self, chat_id):
        self.writes.append(("cancel", chat_id))
        return True


def _db() -> MagicMock:
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = None  # switch-agent: no such agent
    db.execute.return_value.fetchone.return_value = None  # _unique_title: the title is free
    return db


@pytest.fixture
def served(monkeypatch):
    """Serves ``chat`` to the routes as ``caller``; answers the fake service (its writes recorded)."""
    def _serve(chat, caller=OWNER):
        chats = _Chats(chat)
        monkeypatch.setattr(chat_api, "ChatService", chats)
        monkeypatch.setattr(chat_api, "get_user_id", lambda db, ctx=None: caller)
        monkeypatch.setattr(chat_api, "get_turn_registry", lambda: _Turns(chats.writes))
        return chats
    return _serve


ROUTES = {
    "vote": lambda cid: chat_api.vote_message(
        chat_api.VoteRequest(chatId=cid, messageId=str(uuid.uuid4()), isUpvoted=True), ctx=CTX, db=_db()),
    "get": lambda cid: asyncio.run(chat_api.get_chat(cid, ctx=CTX, db=_db())),
    "messages": lambda cid: chat_api.get_chat_messages(cid, ctx=CTX, db=_db()),
    "delete": lambda cid: chat_api.delete_chat(cid, ctx=CTX, db=_db()),
    "rename": lambda cid: chat_api.update_chat(cid, chat_api.UpdateTitleRequest(title="new"), ctx=CTX, db=_db()),
    "switch-agent": lambda cid: chat_api.switch_agent(cid, chat_api.SwitchAgentRequest(newAgentId=5), ctx=CTX, db=_db()),
    "cancel": lambda cid: asyncio.run(chat_api.cancel_chat_turn(cid, ctx=CTX, db=_db())),
}


def _refused(route: str, chat_id: str) -> HTTPException:
    with pytest.raises(HTTPException) as refused:
        ROUTES[route](chat_id)
    return refused.value


def _open(chats, caller: int, chat_id: str) -> str:
    parts = [MessagePart(type="text", text="hello")]
    return chat_api._open_chat(_db(), chats, ChatRequest(id=chat_id, message={"content": "hello"}), CTX, caller, parts)


# --------------------------------------------------------------------------- the seven id routes


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_the_owner_opens_their_own_chat(served, route):
    chat = _chat(OWNER)
    served(chat)
    if route == "switch-agent":  # past the access check, the agent lookup answers
        assert _refused(route, str(chat.id)).detail == "Agent not found"
        return
    assert ROUTES[route](str(chat.id)) is not None


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_someone_elses_chat_is_still_403_access_denied(served, route):
    chat = _chat(OTHER)
    chats = served(chat)
    refused = _refused(route, str(chat.id))
    assert (refused.status_code, refused.detail) == (403, "Access denied")
    assert chats.writes == []


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_chat_that_does_not_exist_is_still_404(served, route):
    served(None)
    refused = _refused(route, str(uuid.uuid4()))
    assert (refused.status_code, refused.detail) == (404, "Chat not found")


@pytest.mark.parametrize("presented_by", [OWNER, OTHER], ids=["its creator", "a member"])
@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_room_is_an_id_that_does_not_exist(served, route, presented_by):
    room = _chat(OWNER, kind="room", room_kind="channel")  # chats.user_id holds the room's creator
    chats = served(room, caller=presented_by)
    refused = _refused(route, str(room.id))
    assert (refused.status_code, refused.detail) == (404, "Chat not found")
    assert chats.writes == []  # nothing deleted, renamed, cancelled or voted


# --------------------------------------------------------------------------- POST /api/chat


def test_the_owners_chat_continues():
    chat = _chat(OWNER)
    chats = _Chats(chat)
    assert _open(chats, OWNER, str(chat.id)) == str(chat.id)
    assert chats.writes == []


def test_someone_elses_chat_is_refused():
    chat = _chat(OTHER)
    with pytest.raises(HTTPException) as refused:
        _open(_Chats(chat), OWNER, str(chat.id))
    assert (refused.value.status_code, refused.value.detail) == (403, "Access denied")


def test_an_unknown_id_opens_a_new_personal_chat():
    chats = _Chats(None)
    stale = str(uuid.uuid4())
    assert _open(chats, OWNER, stale) != stale
    assert chats.writes == [("create", OWNER)]


@pytest.mark.parametrize("presented_by", [OWNER, OTHER], ids=["its creator", "a member"])
def test_a_rooms_id_opens_a_new_personal_chat_and_no_turn_runs_in_the_room(presented_by):
    room = _chat(OWNER, kind="room", room_kind="standup")
    chats = _Chats(room)
    opened = _open(chats, presented_by, str(room.id))
    assert opened != str(room.id)
    assert chats.writes == [("create", presented_by)]


def test_open_chat_keeps_its_server_key_wrapper():
    assert getattr(chat_api._open_chat, "__wrapped__", None) is not None


# --------------------------------------------------------------------------- the one place


def test_no_route_compares_user_id_itself():
    tree = ast.parse(CHAT_PY.read_text(encoding="utf-8"))
    comparisons = [
        node.lineno for node in ast.walk(tree) if isinstance(node, ast.Compare)
        and any(isinstance(side, ast.Attribute) and side.attr == "user_id" for side in [node.left, *node.comparators])
    ]
    assert comparisons == []
    source = CHAT_PY.read_text(encoding="utf-8")
    assert source.count("personal_chat(chat_service.get_chat(") == 7
    assert source.count("personal_chat_or_none(chat_service.get_chat(") == 1


def test_the_rule_itself():
    mine, theirs, room = _chat(OWNER), _chat(OTHER), _chat(OWNER, kind="room", room_kind="channel")
    assert access.personal_chat_or_none(mine, OWNER) is mine
    assert access.personal_chat_or_none(None, OWNER) is None
    assert access.personal_chat_or_none(room, OWNER) is None
    with pytest.raises(HTTPException):
        access.personal_chat_or_none(theirs, OWNER)
    auto = _chat(OWNER, kind="auto")
    assert access.personal_chat(auto, OWNER) is auto
    assert access.is_room(room) and not access.is_room(mine) and not access.is_room(NS(user_id=OWNER))
