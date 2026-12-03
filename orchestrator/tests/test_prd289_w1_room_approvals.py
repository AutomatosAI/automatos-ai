"""PRD-289 Wave 1 (§5.6, US-106): a card raised by a mention is its asker's to answer.

A call an agent makes in a room's turn may raise a card (an approval, or a question) before it runs. The card
keeps the chat it was raised in and the person it was made for, the asker. When that chat is a room:

* granting, denying or answering it is refused (403) to everyone but the asker: another member who may answer
  cards in the workspace, the room's creator. The asker answers it while they may still post in the room: not
  once made a viewer of it, nor once out of the room or the workspace;
* Telegram never answers a room's question (it can't say who replies);
* its call resumes under the room's mark, for the asker, answered by the agent that raised it.

A card raised anywhere else is answered as before. Real Postgres and the real ``api/approval_grants.py``
router; what a click runs beyond its grant row is recorded (as ``tests/test_prd266_editors_answer.py``).
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.approval_grants import KIND_APPROVAL, KIND_QUESTION, ApprovalGrant
from core.models.core import Chat
from core.models.rooms import MEMBER_ROLE_VIEWER
from core.security.room_turn import current_room_turn
from services.rooms import members
from services.rooms.approvals import ONLY_THE_ASKER, runs_in_its_room
from tests.helpers_prd289_rooms import clerk_ctx, db_session, rooms_on, settle, world  # noqa: F401

FIXTURES = (db_session, rooms_on, world)
GRANTS = "/api/v1/approval-grants"
OPTIONS = ["Thursday", "Friday"]


@pytest.fixture
def ran(monkeypatch):
    """What a click runs beyond its grant row, recorded: the resume and the subject's failure."""
    from api import approval_grants

    seen = NS(resumed=[], failed=[])

    async def _requeue(db, grant):
        seen.resumed.append(grant.id)
        return False

    monkeypatch.setattr(approval_grants, "_requeue_subject", _requeue)
    monkeypatch.setattr(approval_grants, "_fail_subject", lambda db, grant: seen.failed.append(grant.id))
    monkeypatch.setattr(approval_grants, "_confirm_answer_into_chat", lambda db, grant, *, resumed: None)
    monkeypatch.setattr(approval_grants, "_audit", lambda db, ctx, action, grant: None)
    return seen


@pytest.fixture
def room(world):
    """``world.room`` (Ed made it) with Out (B, an editor) and Adm (A, the workspace admin) as members."""
    for someone in (world.outsider, world.admin):
        members.add_member(world.db, world.room, user_id=someone.pk, added_by_user_id=world.ed.pk)
    settle(world.db)
    return world.room


def _card(world, chat_id, asker, kind=KIND_APPROVAL) -> int:
    asks = kind == KIND_QUESTION
    grant = ApprovalGrant(
        workspace_id=world.home, kind=kind, status="pending", subject_type="tool_call",
        subject_id=f"prd289-card-{uuid.uuid4().hex[:8]}", tool_name="platform_create_task", agent_id=world.scout,
        question_md="Which day is the launch?" if asks else None, options=OPTIONS if asks else None,
        reason=None if asks else "File the launch checklist",
        details={"caller_context": {"conversation_id": str(chat_id), "driving_user_id": str(asker.pk)}})
    world.db.add(grant)
    settle(world.db)
    return grant.id


def _as(world, someone) -> TestClient:
    from api import approval_grants

    app = FastAPI()
    app.include_router(approval_grants.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: clerk_ctx(world.home, someone)
    app.dependency_overrides[get_db] = lambda: world.db
    return TestClient(app)


def _status(world, grant_id) -> str:
    world.db.expire_all()
    return world.db.get(ApprovalGrant, grant_id).status


def _answer(world, someone, grant_id, verb):
    body = {"option": OPTIONS[1]} if verb == "answer" else None
    return _as(world, someone).post(f"{GRANTS}/{grant_id}/{verb}", json=body)


@pytest.mark.parametrize("verb, kind", [("grant", KIND_APPROVAL), ("deny", KIND_APPROVAL), ("answer", KIND_QUESTION)])
def test_a_card_raised_by_bs_mention_is_not_answered_by_a_or_the_rooms_creator(world, room, ran, verb, kind):
    card = _card(world, room.id, world.outsider, kind)

    refused = [_answer(world, someone, card, verb) for someone in (world.admin, world.ed)]

    assert [(r.status_code, r.json()["detail"]) for r in refused] == [(403, ONLY_THE_ASKER)] * 2
    assert _status(world, card) == "pending" and (ran.resumed, ran.failed) == ([], [])


@pytest.mark.parametrize("verb, kind, status", [("grant", KIND_APPROVAL, "granted"), ("deny", KIND_APPROVAL, "denied"),
                                                ("answer", KIND_QUESTION, "granted")])
def test_the_asker_answers_the_card_their_mention_raised(world, room, ran, verb, kind, status):
    card = _card(world, room.id, world.outsider, kind)

    answered = _answer(world, world.outsider, card, verb)

    assert answered.status_code == 200, answered.text
    assert _status(world, card) == status


def test_an_asker_who_left_the_room_no_longer_answers_its_card(world, room, ran):
    card = _card(world, room.id, world.outsider)
    members.mark_left(world.db, room.id, user_id=world.outsider.pk)
    settle(world.db)

    refused = _answer(world, world.outsider, card, "grant")

    assert (refused.status_code, refused.json()["detail"]) == (403, ONLY_THE_ASKER)
    assert _status(world, card) == "pending"


def _made_a_viewer(world, room, someone):
    world.db.execute(text("UPDATE chat_members SET role = :r WHERE chat_id = :c AND user_id = :u AND left_at IS NULL"),
                     {"r": MEMBER_ROLE_VIEWER, "c": room.id, "u": someone.pk})


def test_an_asker_made_a_viewer_of_the_room_no_longer_answers_its_card(world, room, ran):
    card = _card(world, room.id, world.outsider)
    _made_a_viewer(world, room, world.outsider)
    settle(world.db)

    refused = _answer(world, world.outsider, card, "grant")

    assert (refused.status_code, refused.json()["detail"]) == (403, ONLY_THE_ASKER)
    assert _status(world, card) == "pending" and ran.resumed == []


def _left_the_room(world, room, someone):
    members.mark_left(world.db, room.id, user_id=someone.pk)


def _left_the_workspace(world, room, someone):
    world.db.execute(text("UPDATE workspace_members SET is_active = false WHERE user_id = :u"), {"u": someone.pk})


@pytest.mark.parametrize("change, answers", [(None, True), (_made_a_viewer, False), (_left_the_room, False),
                                             (_left_the_workspace, False)],
                         ids=["still a member", "made a viewer", "removed from the room",
                              "removed from the workspace"])
def test_a_room_cards_asker_answers_only_while_they_may_still_post_there(world, room, change, answers):
    from services.rooms.approvals import may_answer

    card = _card(world, room.id, world.outsider)
    if change is not None:
        change(world, room, world.outsider)
    settle(world.db)

    assert may_answer(world.db, world.db.get(ApprovalGrant, card), world.outsider.pk) is answers
    assert may_answer(world.db, world.db.get(ApprovalGrant, card), world.admin.pk) is False  # never anyone else


def test_a_card_raised_outside_a_room_is_answered_as_before(world, room, ran):
    personal = Chat(user_id=world.outsider.pk, workspace_id=world.home, title="Out's notes")
    world.db.add(personal)
    settle(world.db)
    card = _card(world, personal.id, world.outsider)

    granted = _answer(world, world.admin, card, "grant")

    assert granted.status_code == 200, granted.text
    assert _status(world, card) == "granted"


def test_telegram_never_answers_a_rooms_question(world, room):
    from api.webhooks import _pending_questions

    personal = Chat(user_id=world.outsider.pk, workspace_id=world.home, title="Out's notes")
    world.db.add(personal)
    settle(world.db)
    in_room, elsewhere = _card(world, room.id, world.outsider, KIND_QUESTION), _card(world, personal.id,
                                                                                    world.outsider, KIND_QUESTION)

    open_ids = {grant.id for grant in _pending_questions(world.db, world.home)}

    assert elsewhere in open_ids and in_room not in open_ids


def test_a_rooms_card_resumes_under_the_rooms_mark_for_its_asker(world, room):
    seen = []

    async def resume(db, grant):
        seen.append(current_room_turn())

    card = world.db.get(ApprovalGrant, _card(world, room.id, world.outsider))
    asyncio.run(runs_in_its_room(resume)(world.db, card))

    mark, = seen
    assert (mark.room_id, mark.asker_id, mark.agent_id) == (str(room.id), world.outsider.pk, world.scout)
    assert current_room_turn() is None


def test_the_same_call_by_another_members_mention_never_rides_the_askers_card(world, room):
    """A card is keyed by its call; in a room, by the room and the asker too: A's identical call raises its own
    card and is never run on B's yes. Outside a room the key is as it was; a room card's resume keys as raised."""
    import hashlib

    from core.security.room_turn import RoomTurn, room_turn
    from modules.tools.execution.tool_grants import params_hash, tool_call_subject_id

    call = ("platform_create_task", {"title": "Launch checklist"})

    def key(asker=None):
        mark = None if asker is None else RoomTurn(str(room.id), str(world.home), asker.pk, world.scout)
        with room_turn(mark):
            return tool_call_subject_id(world.home, *call)

    seen = []

    async def resume(db, grant):
        seen.append(tool_call_subject_id(world.home, *call))

    card = world.db.get(ApprovalGrant, _card(world, room.id, world.outsider))
    asyncio.run(runs_in_its_room(resume)(world.db, card))

    old = hashlib.sha256(f"{world.home}|{call[0]}|{params_hash(call[1])}".encode()).hexdigest()[:32]
    assert key() == f"{call[0]}:{old}"
    assert len({key(), key(world.outsider), key(world.admin)}) == 3
    assert seen == [key(world.outsider)]


@pytest.mark.parametrize("in_a_room", [True, False], ids=["a rooms card", "a card raised in a persons chat"])
def test_answering_a_rooms_card_remembers_nothing(world, room, monkeypatch, in_a_room):
    """The owner's click on a call's card is remembered as a decision; on a room's card nothing is stored: what is
    said in a room stays in the room."""
    from unittest.mock import AsyncMock

    from services import click_memory

    stored = AsyncMock(return_value={"success": True})
    monkeypatch.setattr(click_memory, "_store", stored)
    chat = room if in_a_room else Chat(user_id=world.outsider.pk, workspace_id=world.home, title="Out's notes")
    if not in_a_room:
        world.db.add(chat)
        settle(world.db)
    card = _card(world, chat.id, world.outsider)

    answer = asyncio.run(click_memory.remember_the_click(world.db, NS(workspace_id=world.home), card,
                                                         click_memory.APPROVED))

    assert (answer is None) is in_a_room
    assert stored.await_count == (0 if in_a_room else 1)


# ── the card list and revoke ──────────────────────────────────────────────────

def _listed(world, someone, grant_id):
    answer = _as(world, someone).get(GRANTS)
    assert answer.status_code == 200
    return next(card for card in answer.json()["grants"] if card["id"] == grant_id)


def test_a_rooms_card_is_listed_in_full_to_its_asker_alone(world, room):
    from services.rooms.approvals import SHOWN_TO_OTHERS

    card = _card(world, room.id, world.outsider)

    assert set(_listed(world, world.admin, card)) == set(SHOWN_TO_OTHERS)
    assert _listed(world, world.admin, card)["tool_name"] == "platform_create_task"
    assert _listed(world, world.outsider, card)["reason"] == "File the launch checklist"


def test_a_card_raised_outside_a_room_is_listed_in_full_as_before(world, room):
    personal = Chat(user_id=world.outsider.pk, workspace_id=world.home, title="Out's notes")
    world.db.add(personal)
    settle(world.db)
    card = _card(world, personal.id, world.outsider)

    assert _listed(world, world.admin, card)["reason"] == "File the launch checklist"


def test_a_rooms_card_is_revoked_by_its_asker_alone(world, room, ran):
    card = _card(world, room.id, world.outsider)
    refused = _as(world, world.admin).post(f"{GRANTS}/{card}/revoke")

    assert (refused.status_code, refused.json()["detail"]) == (403, ONLY_THE_ASKER)
    assert _status(world, card) == "pending"

    personal = Chat(user_id=world.outsider.pk, workspace_id=world.home, title="Out's notes")
    world.db.add(personal)
    settle(world.db)
    elsewhere = _card(world, personal.id, world.outsider)
    assert _as(world, world.admin).post(f"{GRANTS}/{elsewhere}/revoke").status_code == 200
    assert _status(world, elsewhere) == "revoked"
