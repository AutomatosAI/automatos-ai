"""Core Issue #1805: room approval reload persistence, /deny & /answer room mirrors, and post-approval wake-up.

Real Postgres, the real ``api/approval_grants.py`` router, and the room turn stand-in.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import text

from config import config
from core.jobs import worker
from core.jobs.registry import kind_of
from core.models.approval_grants import KIND_APPROVAL, KIND_QUESTION, ApprovalGrant, GrantStatus
from core.models.core import Chat
from core.models.rooms import MEMBER_ROLE_VIEWER
from core.security.room_turn import RoomTurn, room_turn
from core.session_queue import SessionQueue
from modules.tools.execution.tool_grants import GRANT_CONSUMED_BY, _grant_details
from services.chat_turns import TurnRegistry
from services.click_results import (
    ANSWERED_RECORDED,
    ANSWERED_RESUMING,
    CHAT_LANE,
    DISMISSED_LINE,
    ORIGIN_ANSWERED,
    ORIGIN_DENIED,
    answered_in_the_room,
    denied_in_the_chat,
)
from services.rooms import approval_followup, members
from services.rooms import turns as room_turns
from services.rooms.approval_followup import FOLLOWUP_KEY, FOLLOWUP_KIND, MAX_FOLLOWUP_DEPTH
from services.rooms.approvals import SHOWN_TO_OTHERS
from services.rooms.turn_input import APPROVAL_RESUMED_NOTE
from tests.helpers_prd289_asks import ask_tables, inline, messages  # noqa: F401
from tests.helpers_prd289_rooms import clerk_ctx, db_session, make_room, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import Kept, turns  # noqa: F401
from tests.test_prd289_w1_room_approvals import GRANTS, _as, room  # noqa: F401

FIXTURES = (db_session, rooms_on, world, room, turns, ask_tables)
SECRET_ANSWER = "Top-secret launch budget is 42k"


class _LocalTurnRegistry(TurnRegistry):
    def _client(self):
        return None


@pytest.fixture
def heard(monkeypatch):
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
def followup_env(world, turns, monkeypatch, ask_tables):
    local = _LocalTurnRegistry()
    for where in ("services.chat_turns", "services.rooms.turns"):
        monkeypatch.setattr(f"{where}.get_turn_registry", lambda: local)
    monkeypatch.setattr(room_turns, "get_session_queue", lambda queue=SessionQueue(): queue)
    monkeypatch.setattr(approval_followup, "SessionLocal", lambda: Kept(world.db))
    monkeypatch.setattr(asyncio, "to_thread", inline)
    return turns


def _personal_chat(world, owner) -> Chat:
    chat = Chat(user_id=owner.pk, workspace_id=world.home, title="Private notes")
    world.db.add(chat)
    settle(world.db)
    return chat


def _room_grant(
    world,
    chat_id,
    asker,
    *,
    kind: str = KIND_APPROVAL,
    status: str = "pending",
    action: str = "sandbox_create",
    question_md: str | None = None,
    extra_details: dict | None = None,
) -> ApprovalGrant:
    details = {
        "lane": CHAT_LANE,
        "conversation_id": str(chat_id),
        "room_id": str(chat_id),
        "action": action,
        "params": {"template": "python"},
        "action_description": "Create an isolated sandbox",
        "caller_context": {
            "conversation_id": str(chat_id),
            "driving_user_id": str(asker.pk),
            "user_id": asker.clerk_id,
        },
        **(extra_details or {}),
    }
    grant = ApprovalGrant(
        workspace_id=world.home,
        kind=kind,
        status=status,
        subject_type="tool_call",
        subject_id=f"{action}:{uuid.uuid4().hex[:16]}",
        tool_name=action,
        agent_id=world.scout,
        asked_by_agent_id=world.scout if kind == KIND_QUESTION else None,
        reason=None if kind == KIND_QUESTION else f"Confirmation required for {action}",
        question_md=question_md or ("Which environment should I use?" if kind == KIND_QUESTION else f"Run {action}"),
        options=["staging", "prod"] if kind == KIND_QUESTION else None,
        details=details,
    )
    world.db.add(grant)
    settle(world.db)
    return grant


def _queued_followups(world):
    return world.db.execute(
        text("SELECT idempotency_key, payload, run_at, kind FROM jobs.jobs "
             "WHERE kind = :k AND workspace_id = CAST(:w AS uuid) ORDER BY created_at, idempotency_key"),
        {"k": FOLLOWUP_KIND, "w": str(world.home)},
    ).all()


def _room_messages(world, chat_id):
    return world.db.execute(
        text("SELECT id, parts, author_agent_id, role, source, reply_to_message_id FROM messages "
             "WHERE chat_id = :c ORDER BY created_at ASC, id ASC"),
        {"c": chat_id},
    ).all()


# ── Gap 1: room_id filtering + asker-only privacy ────────────────────────────


def test_list_grants_filters_by_room_id_and_preserves_asker_only_privacy(world, room):
    in_room = _room_grant(world, room.id, world.outsider)
    in_other_room = _room_grant(world, world.other_room.id, world.outsider)
    in_personal = _room_grant(world, _personal_chat(world, world.outsider).id, world.outsider)
    decided_in_room = _room_grant(world, room.id, world.outsider, status="granted")

    asker_res = _as(world, world.outsider).get(GRANTS, params={"status": "pending", "room_id": str(room.id)})
    assert asker_res.status_code == 200, asker_res.text
    asker_grants = asker_res.json()["grants"]
    assert [g["id"] for g in asker_grants] == [in_room.id]
    assert asker_grants[0]["details"]["action"] == "sandbox_create"
    assert asker_grants[0]["details"]["params"] == {"template": "python"}
    assert asker_grants[0]["reason"] == "Confirmation required for sandbox_create"
    assert in_other_room.id not in [g["id"] for g in asker_grants]
    assert in_personal.id not in [g["id"] for g in asker_grants]
    assert decided_in_room.id not in [g["id"] for g in asker_grants]

    # Another room member (even a workspace admin or the room's owner) sees ONLY SHOWN_TO_OTHERS.
    for other in (world.admin, world.ed):
        other_res = _as(world, other).get(GRANTS, params={"status": "pending", "room_id": str(room.id)})
        assert other_res.status_code == 200, other_res.text
        other_grants = other_res.json()["grants"]
        assert [g["id"] for g in other_grants] == [in_room.id]
        assert set(other_grants[0]) == set(SHOWN_TO_OTHERS)
        assert "details" not in other_grants[0]
        assert "reason" not in other_grants[0]
        assert "question_md" not in other_grants[0]


def test_list_grants_rejects_non_member_other_workspace_or_personal_room_id(world, room):
    other_ws_room = make_room(world.db, world.away, world.stranger.pk, title="Away room")
    personal = _personal_chat(world, world.outsider)
    settle(world.db)

    # Admin is NOT a member of world.other_room (outsider owns it).
    non_member = _as(world, world.admin).get(GRANTS, params={"room_id": str(world.other_room.id)})
    other_ws = _as(world, world.outsider).get(GRANTS, params={"room_id": str(other_ws_room.id)})
    not_a_room = _as(world, world.outsider).get(GRANTS, params={"room_id": str(personal.id)})
    bad_uuid = _as(world, world.outsider).get(GRANTS, params={"room_id": "not-a-uuid"})

    assert non_member.status_code == 404
    assert other_ws.status_code == 404
    assert not_a_room.status_code == 404
    assert bad_uuid.status_code == 422


def test_grant_details_stamps_room_id_and_followup_depth_inside_room_turn(world, room):
    mark = RoomTurn(str(room.id), str(world.home), world.outsider.pk, world.scout, followup_depth=1)
    with room_turn(mark):
        details = _grant_details(
            "sandbox_create",
            {"template": "python"},
            "Create sandbox",
            {"conversation_id": str(room.id), "driving_user_id": str(world.outsider.pk)},
            CHAT_LANE,
        )
    assert details["room_id"] == str(room.id)
    assert details["approval_followup_depth"] == 1


# ── Gap 2: /deny and /answer outcome mirror in room thread ───────────────────


def test_deny_mirrors_decline_line_into_room_thread(world, room, heard, monkeypatch):
    from api import approval_grants

    monkeypatch.setattr(approval_grants, "_audit", lambda db, ctx, action, grant: None)
    card = _room_grant(world, room.id, world.outsider, action="sandbox_create", question_md="Create python sandbox")

    res = _as(world, world.outsider).post(f"{GRANTS}/{card.id}/deny")

    assert res.status_code == 200, res.text
    (line,) = _room_messages(world, room.id)
    assert (line.author_agent_id, line.role) == (world.scout, "assistant")
    assert line.parts[0]["text"] == "Declined: create python sandbox — nothing ran."
    assert line.source["origin"] == ORIGIN_DENIED
    assert [kw["chat_id"] for kw in heard.room] == [room.id]


def test_deny_on_room_question_posts_dismissed_line_without_leaking_question(world, room, heard, monkeypatch):
    from api import approval_grants

    monkeypatch.setattr(approval_grants, "_audit", lambda db, ctx, action, grant: None)
    card = _room_grant(
        world,
        room.id,
        world.outsider,
        kind=KIND_QUESTION,
        question_md="Secret salary figure question?",
    )

    res = _as(world, world.outsider).post(f"{GRANTS}/{card.id}/deny")

    assert res.status_code == 200, res.text
    (line,) = _room_messages(world, room.id)
    assert line.parts[0]["text"] == DISMISSED_LINE
    assert "Secret salary" not in line.parts[0]["text"]


@pytest.mark.parametrize("resumed, expected_text", [(True, ANSWERED_RESUMING), (False, ANSWERED_RECORDED)])
def test_answer_mirrors_status_into_room_without_leaking_private_answer(
    world, room, heard, monkeypatch, resumed, expected_text
):
    from api import approval_grants

    async def _requeue(db, grant):
        return resumed

    monkeypatch.setattr(approval_grants, "_requeue_subject", _requeue)
    monkeypatch.setattr(approval_grants, "_audit", lambda db, ctx, action, grant: None)
    card = _room_grant(world, room.id, world.outsider, kind=KIND_QUESTION, question_md="Private budget?")

    res = _as(world, world.outsider).post(f"{GRANTS}/{card.id}/answer", json={"answer_text": SECRET_ANSWER})

    assert res.status_code == 200, res.text
    (line,) = _room_messages(world, room.id)
    assert (line.author_agent_id, line.role) == (world.scout, "assistant")
    assert line.parts[0]["text"] == expected_text
    assert SECRET_ANSWER not in line.parts[0]["text"]
    assert "Private budget" not in line.parts[0]["text"]
    assert line.source["origin"] == ORIGIN_ANSWERED
    assert [kw["chat_id"] for kw in heard.room] == [room.id]


def test_room_outcome_mirrors_are_fail_soft_when_agent_left_room(world, room, heard, monkeypatch):
    from api import approval_grants

    monkeypatch.setattr(approval_grants, "_audit", lambda db, ctx, action, grant: None)
    card = _room_grant(world, room.id, world.outsider)
    members.mark_left(world.db, room.id, agent_id=world.scout)
    settle(world.db)

    res = _as(world, world.outsider).post(f"{GRANTS}/{card.id}/deny")

    assert res.status_code == 200, res.text
    assert _room_messages(world, room.id) == []
    assert heard.room == []


def test_room_outcome_mirrors_are_refused_without_room_mark(world, room, heard):
    approval = _room_grant(world, room.id, world.outsider)
    question = _room_grant(world, room.id, world.outsider, kind=KIND_QUESTION)

    assert denied_in_the_chat(world.db, approval) is None
    assert answered_in_the_room(world.db, question, resumed=True) is None
    assert _room_messages(world, room.id) == []


def test_personal_chat_deny_posts_nothing(world, room, heard, monkeypatch):
    from api import approval_grants

    monkeypatch.setattr(approval_grants, "_audit", lambda db, ctx, action, grant: None)
    personal = _personal_chat(world, world.outsider)
    card = _room_grant(world, personal.id, world.outsider)

    res = _as(world, world.outsider).post(f"{GRANTS}/{card.id}/deny")

    assert res.status_code == 200, res.text
    assert _room_messages(world, personal.id) == []


# ── Gap 3: post-approval agent wake-up ───────────────────────────────────────


def _patch_grant_success(monkeypatch, *, single_use: bool = False, extra_result: dict | None = None):
    from api import approval_grants

    async def _requeue(db, grant):
        grant.details = {
            **(grant.details or {}),
            "executed_result": {"success": True, "ids": {"sandbox_id": "sbx-1"}, **(extra_result or {})},
        }
        if single_use:
            grant.status = GrantStatus.REVOKED.value
            grant.revoked_by = GRANT_CONSUMED_BY
        return True

    monkeypatch.setattr(approval_grants, "_requeue_subject", _requeue)
    monkeypatch.setattr(approval_grants, "_audit", lambda db, ctx, action, grant: None)


@pytest.mark.parametrize("single_use", [False, True], ids=["ttl_granted", "single_use_consumed"])
def test_grant_queues_and_runs_one_bounded_followup_turn(world, room, heard, followup_env, monkeypatch, single_use):
    _patch_grant_success(monkeypatch, single_use=single_use)
    card = _room_grant(world, room.id, world.outsider, action="sandbox_create")

    res = _as(world, world.outsider).post(f"{GRANTS}/{card.id}/grant")
    assert res.status_code == 200, res.text

    jobs = _queued_followups(world)
    assert len(jobs) == 1
    assert jobs[0].idempotency_key == FOLLOWUP_KEY.format(grant_id=card.id)
    (click_msg,) = _room_messages(world, room.id)

    # First run executes the agent wake-up; a second run is atomically skipped.
    asyncio.run(approval_followup.run_approval_followup_job(NS(id="j1", payload=jobs[0].payload)))
    asyncio.run(approval_followup.run_approval_followup_job(NS(id="j2", payload=jobs[0].payload)))

    assert len(followup_env.calls) == 1
    turn = followup_env.calls[0]
    assert (turn["agent_id"], turn["user_id"], turn["is_super_admin"]) == (world.scout, world.outsider.pk, False)
    assert (turn["mark"].room_id, turn["mark"].asker_id, turn["mark"].followup_depth) == (
        str(room.id),
        world.outsider.pk,
        1,
    )
    assert "approved the gated action" in turn["messages"][-1]["parts"][0]["text"]
    assert APPROVAL_RESUMED_NOTE.splitlines()[0] in turn["messages"][-1]["parts"][0]["text"]
    msgs = _room_messages(world, room.id)
    assert len(msgs) == 2
    assert msgs[1].author_agent_id == world.scout
    assert msgs[1].reply_to_message_id == click_msg.id


def test_followup_depth_bound_prevents_looping(world, room, heard, followup_env, monkeypatch):
    _patch_grant_success(monkeypatch)
    card = _room_grant(
        world,
        room.id,
        world.outsider,
        extra_details={"approval_followup_depth": MAX_FOLLOWUP_DEPTH},
    )

    res = _as(world, world.outsider).post(f"{GRANTS}/{card.id}/grant")

    assert res.status_code == 200, res.text
    assert _queued_followups(world) == []


def test_followup_not_queued_on_failed_tool_or_board_requeue(world, room, heard, followup_env, monkeypatch):
    from api import approval_grants

    async def _failed_requeue(db, grant):
        grant.details = {**(grant.details or {}), "executed_result": {"success": False, "error": "boom"}}
        return False

    monkeypatch.setattr(approval_grants, "_requeue_subject", _failed_requeue)
    monkeypatch.setattr(approval_grants, "_audit", lambda db, ctx, action, grant: None)
    failed_card = _room_grant(world, room.id, world.outsider)
    assert _as(world, world.outsider).post(f"{GRANTS}/{failed_card.id}/grant").status_code == 200

    _patch_grant_success(monkeypatch, extra_result={"resumed_via": "board_task_requeue"})
    board_card = _room_grant(world, room.id, world.outsider)
    assert _as(world, world.outsider).post(f"{GRANTS}/{board_card.id}/grant").status_code == 200

    assert _queued_followups(world) == []


def _asker_left(world, room):
    members.mark_left(world.db, room.id, user_id=world.outsider.pk)


def _asker_viewer(world, room):
    world.db.execute(
        text("UPDATE chat_members SET role = :r WHERE chat_id = :c AND user_id = :u AND left_at IS NULL"),
        {"r": MEMBER_ROLE_VIEWER, "c": room.id, "u": world.outsider.pk},
    )


def _asker_lost_execute(world, room):
    world.db.execute(
        text("UPDATE workspace_members SET role = 'viewer' WHERE user_id = :u"),
        {"u": world.outsider.pk},
    )


def _agent_left(world, room):
    members.mark_left(world.db, room.id, agent_id=world.scout)


@pytest.mark.parametrize(
    "change",
    [_asker_left, _asker_viewer, _asker_lost_execute, _agent_left],
    ids=["asker_left_room", "asker_made_viewer", "asker_lost_execute", "agent_left_room"],
)
def test_followup_rechecks_room_membership_and_permissions_before_running(
    world, room, heard, followup_env, monkeypatch, change
):
    _patch_grant_success(monkeypatch)
    card = _room_grant(world, room.id, world.outsider)
    assert _as(world, world.outsider).post(f"{GRANTS}/{card.id}/grant").status_code == 200
    (job,) = _queued_followups(world)

    change(world, room)
    settle(world.db)
    asyncio.run(approval_followup.run_approval_followup_job(NS(id="j1", payload=job.payload)))

    assert followup_env.calls == []


def test_followup_skips_when_rooms_disabled_or_manually_revoked(world, room, heard, followup_env, monkeypatch):
    _patch_grant_success(monkeypatch)
    card = _room_grant(world, room.id, world.outsider)
    assert _as(world, world.outsider).post(f"{GRANTS}/{card.id}/grant").status_code == 200
    (job,) = _queued_followups(world)

    monkeypatch.setattr(config, "ROOMS_ENABLED", False)
    asyncio.run(approval_followup.run_approval_followup_job(NS(id="j1", payload=job.payload)))
    assert followup_env.calls == []

    monkeypatch.setattr(config, "ROOMS_ENABLED", True)
    world.db.execute(
        text("UPDATE approval_grants SET status = 'revoked', revoked_by = 'user:99' WHERE id = :id"),
        {"id": card.id},
    )
    settle(world.db)
    asyncio.run(approval_followup.run_approval_followup_job(NS(id="j2", payload=job.payload)))
    assert followup_env.calls == []


def test_followup_job_kind_is_registered_in_worker():
    spec = kind_of(FOLLOWUP_KIND)
    assert "services.rooms.approval_followup" in worker.HANDLER_MODULES
    assert spec.handler is approval_followup.run_approval_followup_job
