"""PRD-289 Wave 1 (§5.6, US-106): a room's card is read, and its click's line is said, through its asker only.

A card raised in a room may hold the room's words (its call's params, a drafted message, its question). Every
reader asks one rule (``services.rooms.approvals.seen_in_full``):

* its view (``GET /api/v1/approval-grants/{id}/view``) is the asker's; anyone else gets the 404 a card that does
  not exist gets. A card raised outside a room is viewed as before;
* Needs-you lists it, counted as before, in its own words to its asker; to anyone else, and to a reader that
  names no person, with a fixed title (``ROOM_CARD_TITLE``) and no ticket or mission to open;
* the card list reads the rooms of all its cards in one query (``rooms_of``), never one per card;
* after the asker's yes, the line that says what the click ran is posted under the card's room mark
  (``in_its_room``): the room's door takes it, with the agent as its author. Without the mark the door refuses
  it. A personal chat's click line is unchanged.

Real Postgres (``tests/helpers_prd289_rooms.py``) and the real routers.
"""
from __future__ import annotations

import re
import uuid
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event, text

from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.approval_grants import KIND_APPROVAL, ApprovalGrant
from core.models.core import Chat
from services.click_results import CHAT_LANE
from services.rooms.approvals import ROOM_CARD_TITLE
from tests.helpers_prd289_rooms import clerk_ctx, db_session, rooms_on, settle, world  # noqa: F401
from tests.test_prd289_w1_room_approvals import GRANTS, _as, _card, room  # noqa: F401

FIXTURES = (db_session, rooms_on, world, room)
REASON = "File the launch checklist"
CLICK_LINE = re.compile(r"^Your click ran: ")


def _personal(world) -> Chat:
    chat = Chat(user_id=world.outsider.pk, workspace_id=world.home, title="Out's notes")
    world.db.add(chat)
    settle(world.db)
    return chat


# ── the view ──────────────────────────────────────────────────────────────────

@pytest.fixture
def viewed(monkeypatch):
    """The view each call reaches (``view_of`` recorded, its answer the id it was asked for)."""
    from api import approval_views

    calls = []
    monkeypatch.setattr(approval_views, "view_of",
                        lambda db, ws, grant_id, language: calls.append(grant_id) or {"grant_id": grant_id})
    return calls


def _view(world, someone, grant_id):
    from api import approval_views

    app = FastAPI()
    app.include_router(approval_views.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: clerk_ctx(world.home, someone)
    app.dependency_overrides[get_db] = lambda: world.db
    return TestClient(app).get(f"{GRANTS}/{grant_id}/view")


def test_a_rooms_card_is_viewed_by_its_asker_and_not_found_for_any_other_answerer(world, room, viewed):
    from api.approval_views import NOT_FOUND

    card = _card(world, room.id, world.outsider)

    refused = [_view(world, someone, card) for someone in (world.admin, world.ed)]
    shown = _view(world, world.outsider, card)

    assert [(r.status_code, r.json()["detail"]) for r in refused] == [(404, NOT_FOUND)] * 2
    assert (shown.status_code, shown.json()) == (200, {"grant_id": str(card)})
    assert viewed == [str(card)]


def test_a_card_raised_outside_a_room_is_viewed_as_before(world, room, viewed):
    card = _card(world, _personal(world).id, world.outsider)

    shown = _view(world, world.admin, card)

    assert (shown.status_code, shown.json()) == (200, {"grant_id": str(card)})


# ── Needs-you ─────────────────────────────────────────────────────────────────

def _needs_you(world, person_id):
    from services.needs_you import needs_you

    return needs_you(world.db, world.home, person_id=person_id)


def _row(found, card):
    return next(row for row in found["rows"]["approval"] if row["id"] == str(card))


def test_needs_you_lists_a_rooms_card_in_its_words_to_its_asker_and_by_a_fixed_title_to_anyone_else(world, room):
    card = _card(world, room.id, world.outsider)

    asker, other, no_one = (_needs_you(world, person) for person in (world.outsider.pk, world.admin.pk, None))

    assert _row(asker, card)["title"] == REASON
    kept = {"source": "grant", "id": str(card), "title": ROOM_CARD_TITLE, "ticket_id": None, "number": None,
            "agent_name": "Scout", "at": _row(asker, card)["at"]}
    assert _row(other, card) == _row(no_one, card) == kept
    assert asker["counts"] == other["counts"] == no_one["counts"] and asker["counts"]["approval"] == 1


def test_needs_you_lists_a_card_raised_outside_a_room_in_its_words_to_everyone(world, room):
    card = _card(world, _personal(world).id, world.outsider)

    assert _row(_needs_you(world, world.admin.pk), card)["title"] == REASON
    assert _row(_needs_you(world, None), card)["title"] == REASON


def test_the_needs_you_route_reads_the_rooms_card_as_its_caller(world, room):
    from api import activity

    card = _card(world, room.id, world.outsider)

    def title_for(someone):
        found = activity.get_needs_you(db=world.db, ctx=clerk_ctx(world.home, someone), accept_language=None)
        return _row(found, card)["title"]

    assert (title_for(world.outsider), title_for(world.admin)) == (REASON, ROOM_CARD_TITLE)


# ── the card list ─────────────────────────────────────────────────────────────

def test_the_card_list_reads_the_rooms_of_all_its_cards_in_one_query(world, room, monkeypatch):
    from services.rooms import approvals

    personal = _personal(world)
    cards = [_card(world, room.id, world.outsider) for _ in range(3)]
    cards += [_card(world, personal.id, world.outsider) for _ in range(2)]
    looked_up, statements = [], []
    real = approvals.rooms_of
    monkeypatch.setattr(approvals, "rooms_of", lambda db, grants: looked_up.append(len(grants)) or real(db, grants))
    monkeypatch.setattr(approvals, "room_of", lambda db, grant: pytest.fail("a room read for one card"))

    def seen(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    connection = world.db.connection()
    event.listen(connection, "before_cursor_execute", seen)
    try:
        listed = _as(world, world.admin).get(GRANTS)
    finally:
        event.remove(connection, "before_cursor_execute", seen)

    assert listed.status_code == 200 and {c["id"] for c in listed.json()["grants"]} >= set(cards)
    assert looked_up == [len(listed.json()["grants"])]
    assert len([s for s in statements if re.search(r"\bFROM chats\b", s)]) == 1


# ── the click's line ──────────────────────────────────────────────────────────

@pytest.fixture
def heard(monkeypatch):
    """The room's and the chat's events and the auto_message notice, recorded instead of sent."""
    import services.board_events as board_events
    import services.notification_events.auto_message as auto_message
    from services import click_memory

    said = NS(room=[], chat=[])
    monkeypatch.setattr(board_events, "notify_room_event", lambda db, **kw: said.room.append(kw))
    monkeypatch.setattr(board_events, "notify_chat_event", lambda db, **kw: said.chat.append(kw))
    monkeypatch.setattr(auto_message, "announce", lambda message, source: None)
    monkeypatch.setattr(click_memory, "_store", AsyncMock(return_value={"success": True}))
    return said


@pytest.fixture
def ran_it(monkeypatch):
    """A click whose resume ran its call: the grant records a success, as ``_resume_tool_call`` does."""
    from api import approval_grants

    async def _requeue(db, grant):
        grant.details = {**grant.details, "executed_result": {"success": True, "ids": {"task_id": "7"}}}
        return True

    monkeypatch.setattr(approval_grants, "_requeue_subject", _requeue)
    monkeypatch.setattr(approval_grants, "_audit", lambda db, ctx, action, grant: None)


def _chat_card(world, chat) -> ApprovalGrant:
    """A card raised by the outsider's call in ``chat``, in the chat lane, as ``tool_grants`` records it."""
    grant = ApprovalGrant(
        workspace_id=world.home, kind=KIND_APPROVAL, status="pending", subject_type="tool_call",
        subject_id=f"prd289-click-{uuid.uuid4().hex[:8]}", tool_name="platform_create_task", agent_id=world.scout,
        reason=REASON,
        details={"lane": CHAT_LANE, "conversation_id": str(chat.id),
                 "caller_context": {"conversation_id": str(chat.id), "driving_user_id": str(world.outsider.pk),
                                    "user_id": world.outsider.clerk_id}})
    world.db.add(grant)
    settle(world.db)
    return grant


def _said_in(world, chat_id):
    return world.db.execute(text("SELECT parts, author_agent_id, role FROM messages WHERE chat_id = :c"),
                            {"c": chat_id}).all()


def test_the_askers_click_line_lands_in_the_room_as_the_agents(world, room, heard, ran_it):
    card = _chat_card(world, room)

    granted = _as(world, world.outsider).post(f"{GRANTS}/{card.id}/grant")

    assert granted.status_code == 200, granted.text
    (line,) = _said_in(world, room.id)
    assert (line.author_agent_id, line.role) == (world.scout, "assistant")
    assert CLICK_LINE.match(line.parts[0]["text"])
    assert [kw["chat_id"] for kw in heard.room] == [room.id]


def test_a_rooms_click_line_is_refused_without_the_rooms_mark(world, room, heard):
    from services.click_results import said_in_the_chat

    card = _chat_card(world, room)
    card.details = {**card.details, "executed_result": {"success": True}}
    settle(world.db)

    said_in_the_chat(world.db, card)

    assert _said_in(world, room.id) == [] and heard.room == []


def test_a_personal_chats_click_line_is_unchanged(world, room, heard, ran_it):
    personal = _personal(world)
    card = _chat_card(world, personal)

    granted = _as(world, world.outsider).post(f"{GRANTS}/{card.id}/grant")

    assert granted.status_code == 200, granted.text
    (line,) = _said_in(world, personal.id)
    assert (line.author_agent_id, line.role) == (None, "assistant") and CLICK_LINE.match(line.parts[0]["text"])
    assert heard.room == []
