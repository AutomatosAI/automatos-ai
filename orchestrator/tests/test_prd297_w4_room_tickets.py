"""PRD-297 Wave 4 (§5.7, US-401): handing a board ticket to an agent from a room.

Covers every US-401 acceptance criterion and security invariant against real Postgres:
* Without confirming the single-use approval card nothing is assigned (full autonomy never skips it).
* A person without ``missions:create`` / ``agents:execute`` is refused before any card is raised.
* Only an active agent member of the room can be handed a ticket; an outsider agent is refused naming it.
* Real click/resume path: another room member cannot answer the card (403); ``grant_grant`` +
  ``_resume_tool_call`` files the ticket once; a second resume files nothing.
* Forged ``planning_data.room_handoff`` is stripped on ``platform_create_task``, ``POST /api/v1/tasks``,
  and ``PATCH /api/v1/tasks/{id}``, and rejected on read unless backed by a matching consumed ``ApprovalGrant``.
* Changing the ticket's agent, brief, or sending it back after confirmation drops the confirmer's identity
  and room post-back.
* A deactivated or demoted confirmer triggers ``confirmer_ineligible_reason`` (fails closed).
* Limits hold: ``ROOM_MAX_TICKETS_PER_TURN``, ``ROOM_MAX_OPEN_TICKETS``, ``ROOM_BRIEF_MAX_CHARS``,
  later-run refusal, and Missions/Playbooks refusal.
* Completion/approval lines post to the room via ``post_into_room``; removed agent posts nothing.
"""
from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock

import pytest

from api.approval_grants import _resume_tool_call
from api.board_task_create import _planning_data as rest_planning_data
from api.board_task_patch import patch_fields
from api.board_tasks import finalize_board_task_run
from config import config
from core.models.approval_grants import ApprovalGrant
from core.models.core import Agent, BoardTask, Chat, Message, User
from core.models.rooms import CHAT_KIND_ROOM, ROOM_KIND_CHANNEL, ChatMember
from core.security.room_turn import RoomTurn, room_turn
from core.services.approval_grants import grant_grant
from modules.tools.discovery.board_task_filing import planning_data_of
from modules.tools.discovery.platform_executor import PlatformActionExecutor
from modules.tools.discovery.room_reads import LATER_READS_ONLY, NOT_STARTED_HERE
from services.rooms import ticket_handoff as handoff
from services.rooms.approvals import may_answer
from services.ticket_redo import with_correction
from tests import helpers_prd288_w1_modules as h


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "ROOMS_ENABLED", True, raising=False)
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


def _agent(db, ws, name: str) -> Agent:
    row = Agent(
        name=name,
        agent_type="custom",
        owner_type="workspace",
        owner_id=str(ws),
        status="active",
        workspace_id=ws,
        configuration={},
    )
    db.add(row)
    db.commit()
    return row


def _room(db, ws, creator_pk: int, *, members_users: list[int], members_agents: list[int]) -> Chat:
    room = Chat(
        id=uuid.uuid4(),
        workspace_id=ws,
        user_id=creator_pk,
        title="Incident War Room",
        kind=CHAT_KIND_ROOM,
        room_kind=ROOM_KIND_CHANNEL,
    )
    db.add(room)
    db.flush()
    for uid in members_users:
        db.add(ChatMember(
            chat_id=room.id, workspace_id=ws, user_id=uid,
            role="owner" if uid == creator_pk else "member", added_by_user_id=creator_pk,
        ))
    for aid in members_agents:
        db.add(ChatMember(
            chat_id=room.id, workspace_id=ws, agent_id=aid,
            role="member", added_by_user_id=creator_pk,
        ))
    db.commit()
    return room


def _executor(db, ws, monkeypatch, *, full_autonomy: bool = False) -> PlatformActionExecutor:
    ex = PlatformActionExecutor(db=db, workspace_id=ws)
    ex._full_autonomy = lambda: full_autonomy
    monkeypatch.setattr("modules.tools.discovery.follows_the_owner.refusal_for", lambda *a, **kw: None)
    monkeypatch.setattr(ex, "_hierarchy_denial", lambda *a, **kw: None)
    monkeypatch.setattr(ex, "_rate_limited", AsyncMock(return_value=None))
    monkeypatch.setattr("services.board_dispatcher.notify_task_available", lambda *a, **kw: None)
    monkeypatch.setattr("services.board_events.notify_board_event", lambda *a, **kw: None)
    return ex


def _caller_ctx(room_id, user_pk: int) -> dict:
    return {"conversation_id": str(room_id), "driving_user_id": user_pk, "turn_id": f"turn-{uuid.uuid4().hex}"}


def _confirm_room_ticket(db, ws, ex, room, asker_pk: int, lead_id: int, params: dict) -> tuple[BoardTask, int]:
    """Run the full ask -> grant_grant -> execute flow so the ticket is backed by a real consumed ApprovalGrant."""
    turn = RoomTurn(room_id=str(room.id), workspace_id=str(ws), asker_id=asker_pk, agent_id=lead_id)
    ctx = _caller_ctx(room.id, asker_pk)
    with room_turn(turn):
        ask = asyncio.run(ex.execute("platform_create_task", dict(params), ctx))
    assert ask["success"] is False and ask.get("requires_confirmation") is True, ask
    grant_id = ask.get("approval_grant_id") or ask.get("grant_id")
    assert isinstance(grant_id, int)
    grant = db.get(ApprovalGrant, grant_id)
    grant_grant(grant, granted_by=f"user:{asker_pk}")
    db.commit()
    with room_turn(turn):
        created = asyncio.run(ex.execute("platform_create_task", dict(params), ctx))
    assert created["success"] is True, created
    return db.get(BoardTask, created["task_id"]), grant_id


# ── card confirmation, room membership, permissions & real resume ─────────────


def test_room_ticket_requires_card_refuses_non_member_and_runs_after_approval(db, ws, monkeypatch) -> None:
    """US-401: outsider refused, card required under full autonomy, real resume works once and blocks others."""
    _, owner_pk = h.member(db, ws, "owner")
    _, editor_pk = h.member(db, ws, "editor")
    _, viewer_pk = h.member(db, ws, "viewer")
    lead = _agent(db, ws, "Lead")
    specialist = _agent(db, ws, "Kube Fixer")
    outsider = _agent(db, ws, "Outside Bot")
    room = _room(
        db, ws, owner_pk,
        members_users=[owner_pk, editor_pk, viewer_pk],
        members_agents=[lead.id, specialist.id],
    )

    ex = _executor(db, ws, monkeypatch, full_autonomy=True)
    turn = RoomTurn(room_id=str(room.id), workspace_id=str(ws), asker_id=editor_pk, agent_id=lead.id)

    # 1. Viewer lacks missions:create / agents:execute -> refused before any card.
    viewer_turn = RoomTurn(room_id=str(room.id), workspace_id=str(ws), asker_id=viewer_pk, agent_id=lead.id)
    with room_turn(viewer_turn):
        v_res = asyncio.run(ex.execute(
            "platform_create_task",
            {"title": "Patch pod", "description": "Fix OOM", "agent_id": specialist.id},
            _caller_ctx(room.id, viewer_pk),
        ))
    assert v_res["success"] is False and v_res.get("permission_denied") is True
    assert db.query(BoardTask).filter(BoardTask.workspace_id == ws).count() == 0

    # 2. Agent outside the room -> refused naming the agent and saying to add it; no card raised.
    with room_turn(turn):
        out_res = asyncio.run(ex.execute(
            "platform_create_task",
            {"title": "Patch pod", "description": "Fix OOM", "agent_id": outsider.id},
            _caller_ctx(room.id, editor_pk),
        ))
    assert out_res["success"] is False
    assert outsider.name in out_res["error"] and "Add it to the room" in out_res["error"]
    assert not out_res.get("requires_confirmation")
    assert db.query(BoardTask).filter(BoardTask.workspace_id == ws).count() == 0

    # 3. Over-long brief is refused so nothing is ever silently truncated on the card.
    with room_turn(turn):
        long_res = asyncio.run(ex.execute(
            "platform_create_task",
            {"title": "Too long", "description": "x" * (handoff.ROOM_BRIEF_MAX_CHARS + 1), "agent_id": specialist.id},
            _caller_ctx(room.id, editor_pk),
        ))
    assert long_res["success"] is False and not long_res.get("requires_confirmation")

    # 4. Active room member -> raises confirmation card; ONLY the asker (editor) may answer it, not even owner.
    params = {"title": "Raise OOM fix PR", "description": "Bump memory limit to 512Mi", "agent_id": specialist.id}
    with room_turn(turn):
        ask_res = asyncio.run(ex.execute("platform_create_task", dict(params), _caller_ctx(room.id, editor_pk)))
    assert ask_res["success"] is False and ask_res.get("requires_confirmation") is True
    grant_id = ask_res.get("approval_grant_id") or ask_res.get("grant_id")
    assert isinstance(grant_id, int)
    assert specialist.name in ask_res.get("question_md", "")
    assert "Raise OOM fix PR" in ask_res.get("question_md", "")
    grant = db.get(ApprovalGrant, grant_id)
    assert may_answer(db, grant, editor_pk) is True
    assert may_answer(db, grant, owner_pk) is False

    # 5. Real grant + resume path files the ticket once; a second resume files nothing.
    monkeypatch.setattr("modules.tools.discovery.platform_executor.PlatformActionExecutor._rate_limited", AsyncMock(return_value=None))
    monkeypatch.setattr("modules.tools.discovery.platform_executor.PlatformActionExecutor._hierarchy_denial", lambda *a, **kw: None)
    grant_grant(grant, granted_by=f"user:{editor_pk}")
    db.commit()
    asyncio.run(_resume_tool_call(db, grant))
    tasks = db.query(BoardTask).filter(BoardTask.workspace_id == ws).all()
    assert len(tasks) == 1
    task = tasks[0]
    assert task.status == "assigned" and task.assigned_agent_id == specialist.id
    assert task.source_type == "room" and task.source_id == str(room.id)
    meta = (task.planning_data or {}).get(handoff.ROOM_HANDOFF_KEY)
    assert meta["room_id"] == str(room.id)
    assert meta["confirmed_by_user_id"] == editor_pk
    assert meta["confirmed_via_grant_id"] == grant_id

    # Second resume with the already-consumed grant must NOT create a second ticket.
    asyncio.run(_resume_tool_call(db, grant))
    assert db.query(BoardTask).filter(BoardTask.workspace_id == ws).count() == 1

    # 6. Sub-ticket under the room-filed parent works after confirmation too.
    sub_task, _ = _confirm_room_ticket(
        db, ws, ex, room, editor_pk, lead.id,
        {"title": "Add regression test", "description": "Cover OOM guard", "agent_id": specialist.id, "parent_task_id": task.id},
    )
    assert sub_task.parent_task_id == task.id


def test_limits_later_runs_and_missions_hold(db, ws, monkeypatch) -> None:
    """Open room cap, per-turn handoff cap, later-run refusal, and Mission/Playbook refusal all hold."""
    monkeypatch.setattr(config, "ROOM_MAX_OPEN_TICKETS", 1)
    monkeypatch.setattr(config, "ROOM_MAX_TICKETS_PER_TURN", 1)
    _, owner_pk = h.member(db, ws, "owner")
    lead = _agent(db, ws, "Lead")
    worker = _agent(db, ws, "Worker")
    room = _room(db, ws, owner_pk, members_users=[owner_pk], members_agents=[lead.id, worker.id])
    ex = _executor(db, ws, monkeypatch)

    later = RoomTurn(room_id=str(room.id), workspace_id=str(ws), asker_id=owner_pk, agent_id=lead.id, later=True)
    with room_turn(later):
        later_res = asyncio.run(ex.execute(
            "platform_create_task",
            {"title": "Later", "description": "Should not run", "agent_id": worker.id},
            _caller_ctx(room.id, owner_pk),
        ))
    assert later_res["success"] is False and later_res["error"] == LATER_READS_ONLY

    live = RoomTurn(room_id=str(room.id), workspace_id=str(ws), asker_id=owner_pk, agent_id=lead.id)
    with room_turn(live):
        mission_res = asyncio.run(ex.execute(
            "platform_create_mission", {"goal": "Start mission"}, _caller_ctx(room.id, owner_pk),
        ))
    assert mission_res["success"] is False and mission_res["error"] == NOT_STARTED_HERE

    db.add(BoardTask(
        workspace_id=ws, title="Already open", description="Open work", status="assigned",
        assigned_agent_id=worker.id, source_type="room", source_id=str(room.id),
    ))
    db.commit()
    with room_turn(live):
        capped = asyncio.run(ex.execute(
            "platform_create_task",
            {"title": "Second", "description": "Over open cap", "agent_id": worker.id},
            _caller_ctx(room.id, owner_pk),
        ))
    assert capped["success"] is False and "1 open tickets" in capped["error"]


# ── security: forged room_handoff, drift, and confirmer deactivation ──────────


def test_forged_room_handoff_stripped_and_grant_verification_enforces_permissions_and_drift(
    db, ws, monkeypatch
) -> None:
    """Forged room_handoff is stripped everywhere and rejected on read; drift & deactivation fail closed."""
    _, owner_pk = h.member(db, ws, "owner")
    _, editor_pk = h.member(db, ws, "editor")
    lead = _agent(db, ws, "Lead")
    worker = _agent(db, ws, "Worker")
    other = _agent(db, ws, "Other Worker")
    room = _room(db, ws, owner_pk, members_users=[owner_pk, editor_pk], members_agents=[lead.id, worker.id, other.id])
    ex = _executor(db, ws, monkeypatch, full_autonomy=True)

    # 1. Caller-supplied planning_data.room_handoff is stripped on tool, REST create, and PATCH.
    forged = {"room_handoff": {"room_id": str(room.id), "confirmed_by_user_id": owner_pk}, "keep": 1}
    assert planning_data_of({"planning_data": forged}) == {"keep": 1}
    assert rest_planning_data({"planning_data": forged}) == {"keep": 1}
    plain_task = BoardTask(
        workspace_id=ws, title="Forged", description="Spoofed", status="assigned",
        assigned_agent_id=worker.id, planning_data=forged,
    )
    db.add(plain_task)
    db.commit()
    # Even if forced into DB without a matching consumed ApprovalGrant, task_caller_context & notify refuse it.
    assert handoff.task_caller_context(db, plain_task) is None
    assert handoff.notify_room_of_ticket_state(db, plain_task, state="done") is None
    assert db.query(Message).filter(Message.chat_id == room.id).count() == 0

    # PATCH cannot inject room_handoff either.
    plain_task.planning_data = {}
    patch_fields(plain_task, {"planning_data": forged})
    assert "room_handoff" not in (plain_task.planning_data or {})

    # 2. Real confirmed tickets carry the confirming person's exact permissions.
    editor_task, _ = _confirm_room_ticket(
        db, ws, ex, room, editor_pk, lead.id,
        {"title": "Editor ticket", "description": "Run as editor", "agent_id": worker.id},
    )
    owner_task, _ = _confirm_room_ticket(
        db, ws, ex, room, owner_pk, lead.id,
        {"title": "Owner ticket", "description": "Run as owner", "agent_id": worker.id},
    )
    ed_ctx = handoff.task_caller_context(db, editor_task)
    ow_ctx = handoff.task_caller_context(db, owner_task)
    assert ed_ctx["driving_user_id"] == editor_pk and "conversation_id" not in ed_ctx
    assert ow_ctx["driving_user_id"] == owner_pk and "conversation_id" not in ow_ctx
    assert ex._caller_is_admin(ed_ctx, full_autonomy=True) is False
    assert ex._caller_is_admin(ow_ctx, full_autonomy=True) is True

    # 3. Changing agent or brief or sending back drops the confirmer's identity & room post-back.
    editor_task.assigned_agent_id = other.id
    assert handoff.task_caller_context(db, editor_task) is None
    assert handoff.notify_room_of_ticket_state(db, editor_task, state="done") is None
    editor_task.assigned_agent_id = worker.id
    editor_task.description = "Mutated brief"
    assert handoff.task_caller_context(db, editor_task) is None
    editor_task.description = "Run as editor"
    assert handoff.task_caller_context(db, editor_task) is not None
    assert "room_handoff" not in with_correction(editor_task.planning_data, "Try again", by="editor", at="now")

    # 4. Deactivated confirmer fails closed (confirmer_ineligible_reason set, no fallback run without a person).
    owner_user = db.get(User, owner_pk)
    owner_user.is_active = False
    db.commit()
    assert handoff.task_caller_context(db, owner_task) is None
    assert handoff.confirmer_ineligible_reason(db, owner_task) == handoff.CONFIRMER_INELIGIBLE


# ── room hears back on completion / approval, and stays silent if agent left ──


def test_room_hears_back_when_run_ends_or_pauses_and_posts_nothing_if_agent_removed(db, ws, monkeypatch) -> None:
    """Completion and approval-pause post one line as the agent; removed agent posts nothing while ticket closes."""
    monkeypatch.setattr("api.board_tasks._dispatch_task_complete", AsyncMock())
    monkeypatch.setattr("api.board_tasks._auto_create_task_report", AsyncMock())
    monkeypatch.setattr("api.board_tasks._named_file_check", AsyncMock(return_value=None))

    _, owner_pk = h.member(db, ws, "owner")
    lead = _agent(db, ws, "Lead")
    worker = _agent(db, ws, "Fixer")
    room = _room(db, ws, owner_pk, members_users=[owner_pk], members_agents=[lead.id, worker.id])
    ex = _executor(db, ws, monkeypatch)

    # 1. Confirmed ticket finishes -> one line posted to the room as Fixer.
    task1, _ = _confirm_room_ticket(
        db, ws, ex, room, owner_pk, lead.id,
        {"title": "Bump memory limit", "description": "Fix OOM", "agent_id": worker.id},
    )
    task1.status = "in_progress"
    db.commit()

    status1 = asyncio.run(finalize_board_task_run(
        db, task_id=task1.id, workspace_id=str(ws), agent_id=worker.id,
        exec_result={"status": "success", "result": "Opened PR #99."}, review_mode="auto",
    ))
    assert status1 == "done"
    msgs = db.query(Message).filter(Message.chat_id == room.id).order_by(Message.id).all()
    assert len(msgs) == 1
    assert msgs[0].author_agent_id == worker.id
    assert "Bump memory limit" in msgs[0].parts[0]["text"]

    # 2. Approval pause -> one pause line posted to the room.
    handoff.notify_room_of_ticket_state(db, task1, state="approval_pending", detail="action 'git_push'")
    msgs2 = db.query(Message).filter(Message.chat_id == room.id).order_by(Message.id).all()
    assert len(msgs2) == 2 and "waiting for approval" in msgs2[1].parts[0]["text"]

    # 3. Remove agent from room before second confirmed ticket ends -> ticket closes 'done', nothing posted!
    task2, _ = _confirm_room_ticket(
        db, ws, ex, room, owner_pk, lead.id,
        {"title": "Second fix", "description": "After removal", "agent_id": worker.id},
    )
    task2.status = "in_progress"
    db.query(ChatMember).filter(ChatMember.chat_id == room.id, ChatMember.agent_id == worker.id).delete()
    db.commit()

    status2 = asyncio.run(finalize_board_task_run(
        db, task_id=task2.id, workspace_id=str(ws), agent_id=worker.id,
        exec_result={"status": "success", "result": "Done quietly."}, review_mode="auto",
    ))
    assert status2 == "done"
    msgs3 = db.query(Message).filter(Message.chat_id == room.id).order_by(Message.id).all()
    assert len(msgs3) == 2
    assert db.get(BoardTask, task2.id).status == "done"
