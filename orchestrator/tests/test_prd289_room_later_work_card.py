"""PRD-289 §5.6, §5.11: a room's later work asked for by a mention, from the agent's call to the asker's click.

The whole path runs: the unified executor, every gate of the call (the room's, the role gates, the confirmation
gate, the owner's-click gate), the card, the approval route and the resume the click runs. Only the model is
faked: its tool call is made here as the chat's tool loop makes it, in the room's live turn.

* ``platform_schedule_task`` (owner-only, ``owner_only.OWNER_ONLY_ACTIONS``) raises a card and schedules nothing.
  Another member of the room and the room's creator cannot answer it (403). The asker's yes resumes the call
  under the room's mark and makes ONE row: its origin the room, the person it is for the asker, its agent the
  one that asked. A second yes makes nothing more (422).
* ``platform_cancel_scheduled_task`` (``requires_confirmation``) raises a card from the confirmation gate, as
  every confirmation in a room does (no instruction in a room is an approval); answered the same way, the
  asker's yes cancels the room's task once, with its audit row.
* ``platform_create_watch`` and ``platform_cancel_watch`` raise no card: the room's own rule is their gate
  (``room_watches``), and each acts once, in the live turn, with its audit row.

Real Postgres and the room ``world`` (``tests/helpers_prd289_rooms.py``). Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.approval_grants import ApprovalGrant
from core.models.watches import Watch
from core.security.room_turn import RoomTurn, room_turn
from services.rooms import members
from services.rooms.approvals import ONLY_THE_ASKER
from services.rooms.audit import ROOM_SCHEDULE_CANCELLED, ROOM_SCHEDULE_SET, ROOM_WATCH_CANCELLED
from services.rooms.schedules import room_payload
from tests.helpers_prd289_later_work import status_of, stopped  # noqa: F401
from tests.helpers_prd289_rooms import clerk_ctx, db_session, person, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_schedules import TOMORROW, WORDS, a_row, quiet, room_audit, tasks  # noqa: F401
from tests.helpers_prd289_watches import CRITERIA, TITLE, a_rooms_watch, heard, ticket  # noqa: F401

FIXTURES = (db_session, rooms_on, world, tasks, quiet, stopped, heard)
GRANTS = "/api/v1/approval-grants"
SCHEDULE, CANCEL = "platform_schedule_task", "platform_cancel_scheduled_task"
CREATE_WATCH, CANCEL_WATCH = "platform_create_watch", "platform_cancel_watch"
ASKED = "@Scout post the launch checklist status for us tomorrow at nine."


@pytest.fixture
def room(tasks, quiet, stopped, heard, monkeypatch):
    """``world.room`` (Ed made it) with Amy, who mentions the agent, and Ben, another member: both editors of
    the workspace and members of the room. The card's push and the rate limit are recorded instead of reached."""
    world = tasks
    world.amy = person(world.db, world.home, "editor", name="Amy")
    world.ben = person(world.db, world.home, "editor", name="Ben")
    for someone in (world.amy, world.ben):
        members.add_member(world.db, world.room, user_id=someone.pk, added_by_user_id=world.ed.pk)
    settle(world.db)
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending",
                        lambda grant, workspace_id: None)
    monkeypatch.setattr("core.security.rate_limiter.check_rate_limit", AsyncMock(return_value=None))
    return world


def _mention(world, tool: str, params: dict) -> dict:
    """The agent's call in Amy's mention, as the chat's tool loop makes it: the room's live mark, and the
    context the chat builds (``build_tool_caller_context``'s keys)."""
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    mark = RoomTurn(room_id=str(world.room.id), workspace_id=str(world.home), asker_id=world.amy.pk,
                    agent_id=world.scout)
    context = {"user_query": ASKED, "conversation_id": str(world.room.id), "turn_id": "t-1",
               "user_id": world.amy.clerk_id, "driving_user_id": str(world.amy.pk)}
    with room_turn(mark):
        return asyncio.run(UnifiedToolExecutor(db_session=world.db).execute_tool(
            tool_name=tool, parameters=params, agent_id=world.scout, workspace_id=world.home,
            caller_context=context))


def _as(world, someone) -> TestClient:
    from api import approval_grants

    app = FastAPI()
    app.include_router(approval_grants.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: clerk_ctx(world.home, someone)
    app.dependency_overrides[get_db] = lambda: world.db
    return TestClient(app)


def _grant(world, someone, grant_id: int):
    return _as(world, someone).post(f"{GRANTS}/{grant_id}/grant")


def _carded(world, asked: dict) -> int:
    """The card ``asked`` raised: a pending grant of this workspace, its asker Amy."""
    assert asked["success"] is False and asked.get("requires_confirmation") is True, asked
    world.db.expire_all()
    grant = world.db.get(ApprovalGrant, asked["grant_id"])
    assert (grant.status, str(grant.workspace_id)) == ("pending", str(world.home))
    assert grant.details["caller_context"]["driving_user_id"] == str(world.amy.pk)
    return grant.id


def _not_answered_by_others(world, grant_id: int) -> None:
    refused = [_grant(world, someone, grant_id) for someone in (world.ben, world.ed)]
    assert [(answer.status_code, answer.json()["detail"]) for answer in refused] == [(403, ONLY_THE_ASKER)] * 2
    world.db.expire_all()
    assert world.db.get(ApprovalGrant, grant_id).status == "pending"


def _tasks(world) -> list:
    world.db.expire_all()
    return world.db.execute(text("SELECT * FROM agent_scheduled_tasks ORDER BY id")).fetchall()


def _cards(world) -> int:
    world.db.expire_all()
    return world.db.query(ApprovalGrant).filter(ApprovalGrant.workspace_id == world.home).count()


# ── a schedule ────────────────────────────────────────────────────────────────

def test_a_schedule_asked_for_in_a_room_waits_for_its_askers_click_and_runs_once(room):
    world = room

    asked = _mention(world, SCHEDULE, {"task_type": "one_shot", "description": WORDS, "schedule": TOMORROW})

    card = _carded(world, asked)
    assert _tasks(world) == [] and room_audit(world, ROOM_SCHEDULE_SET) == []
    _not_answered_by_others(world, card)
    assert _tasks(world) == []

    granted = _grant(world, world.amy, card)

    assert granted.status_code == 200, granted.text
    (row,) = _tasks(world)
    assert (str(row.origin_chat_id), row.deliver_as) == (str(world.room.id), "chat")
    assert row.payload == {"origin_room": {"asker_id": world.amy.pk}}
    assert (row.target_agent_id, row.created_by_agent_id) == (world.scout, world.scout)
    assert [audit.user_id for audit in room_audit(world, ROOM_SCHEDULE_SET)] == [world.amy.pk]

    again = _grant(world, world.amy, card)

    assert again.status_code == 422
    assert len(_tasks(world)) == 1 and len(room_audit(world, ROOM_SCHEDULE_SET)) == 1


# ── a schedule cancelled ──────────────────────────────────────────────────────

def test_a_cancel_asked_for_in_a_room_waits_for_its_askers_click_and_cancels_once(room, stopped):
    world = room
    task_id = a_row(world, origin=world.room.id, payload=room_payload(world.amy.pk))
    settle(world.db)

    asked = _mention(world, CANCEL, {"task_id": task_id})

    card = _carded(world, asked)
    assert status_of(world, task_id) == "active" and stopped == []
    _not_answered_by_others(world, card)
    assert status_of(world, task_id) == "active"

    granted = _grant(world, world.amy, card)

    assert granted.status_code == 200, granted.text
    assert status_of(world, task_id) == "cancelled"
    (audit,) = room_audit(world, ROOM_SCHEDULE_CANCELLED)
    assert (audit.user_id, audit.details) == (world.amy.pk, {"taskId": task_id})

    again = _grant(world, world.amy, card)

    assert again.status_code == 422 and len(room_audit(world, ROOM_SCHEDULE_CANCELLED)) == 1


# ── a Watch, set and cancelled: no card ───────────────────────────────────────

def test_a_watch_asked_for_in_a_room_raises_no_card_and_is_set_once(room):
    world = room
    number = ticket(world)
    settle(world.db)

    answer = _mention(world, CREATE_WATCH, {"target_type": "board_task", "target_id": number, "title": TITLE,
                                            "success_criteria": CRITERIA})

    assert answer["success"] is True, answer
    assert _cards(world) == 0
    watch = world.db.get(Watch, uuid.UUID(answer["watch"]["id"]))
    assert (str(watch.origin_chat_id), watch.owner_agent_id) == (str(world.room.id), world.scout)


def test_a_watch_cancel_asked_for_in_a_room_raises_no_card_and_cancels_once(room):
    world = room
    watch = a_rooms_watch(world)
    settle(world.db)

    answer = _mention(world, CANCEL_WATCH, {"watch_id": str(watch.id)})

    assert answer["success"] is True, answer
    assert _cards(world) == 0
    world.db.expire_all()
    assert world.db.get(Watch, watch.id).status == "cancelled"
    assert [audit.user_id for audit in room_audit(world, ROOM_WATCH_CANCELLED)] == [world.amy.pk]
