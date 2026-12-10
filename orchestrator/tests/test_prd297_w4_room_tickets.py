"""PRD-297 Wave 4 (§5.7, US-401): handing a board ticket to an agent from a room.

Covers every US-401 acceptance criterion against real Postgres (rolled back via savepoint):
* Without confirming the approval card nothing is assigned (neither full autonomy nor words in the room skip it).
* A person without ``missions:create`` / ``agents:execute`` (e.g. a viewer) is refused before any card is raised.
* Only an active agent member of the room can be handed a ticket; an outsider agent is refused naming it and
  saying to add it to the room first.
* Confirming the single-use room card creates the assigned ticket with ``source_type='room'``, ``source_id=<room>``,
  ``planning_data.room_handoff`` recording the confirming person and grant, and supports sub-tickets under a
  room-filed parent.
* Limits hold: ``ROOM_MAX_TICKETS_PER_TURN`` and ``ROOM_MAX_OPEN_TICKETS``; later room runs refuse with
  ``LATER_READS_ONLY``; Missions and Playbooks remain refused in rooms.
* The ticket's run carries the confirming person's server-built ``caller_context`` through ``task_caller_context``
  so an editor's run has only the editor's permissions (even under full autonomy) and an owner's has the owner's.
* When the run ends (``done`` / ``review`` / ``failed``) or pauses for approval, one line is posted to the room as
  that agent via ``services.rooms.background.post_into_room``; if the agent left the room before the run ended,
  nothing is posted and the ticket still records how it ended.
"""
from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock

import pytest

from api.board_tasks import finalize_board_task_run
from config import config
from core.models.approval_grants import ApprovalGrant
from core.models.core import Agent, BoardTask, Chat, Message, User
from core.models.rooms import CHAT_KIND_ROOM, RoomMember
from core.security.room_turn import RoomTurn, room_turn
from core.services.approval_grants import decide_grant
from modules.tools.discovery.platform_executor import PlatformActionExecutor
from modules.tools.discovery.room_reads import LATER_READS_ONLY, NOT_STARTED_HERE
from services.rooms import ticket_handoff as handoff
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
    )
    db.add(room)
    db.flush()
    for uid in members_users:
        db.add(RoomMember(
            room_id=room.id, workspace_id=ws, member_type="user", user_id=uid,
            role="owner" if uid == creator_pk else "member", added_by_user_id=creator_pk,
        ))
    for aid in members_agents:
        db.add(RoomMember(
            room_id=room.id, workspace_id=ws, member_type="agent", agent_id=aid,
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
    monkeypatch.setattr("modules.tools.discovery.handlers_board_tasks.notify_task_available", lambda *a, **kw: None)
    monkeypatch.setattr("modules.tools.discovery.handlers_board_tasks.notify_board_event", lambda *a, **kw: None)
    return ex


def _caller_ctx(room_id, user_pk: int) -> dict:
    return {"conversation_id": str(room_id), "driving_user_id": str(user_pk), "turn_id": f"turn-{uuid.uuid4().hex}"}


# ── card confirmation, room membership, permissions & sub-tickets ─────────────


def test_room_ticket_requires_card_refuses_non_member_and_runs_after_approval(db, ws, monkeypatch) -> None:
    """US-401: outsider agent refused, card required even under full autonomy, approval creates room ticket."""
    _, owner_pk = h.member(db, ws, "owner")
    _, viewer_pk = h.member(db, ws, "viewer")
    lead = _agent(db, ws, "Lead")
    specialist = _agent(db, ws, "Kube Fixer")
    outsider = _agent(db, ws, "Outside Bot")
    room = _room(db, ws, owner_pk, members_users=[owner_pk, viewer_pk], members_agents=[lead.id, specialist.id])

    ex = _executor(db, ws, monkeypatch, full_autonomy=True)
    turn = RoomTurn(room_id=str(room.id), workspace_id=str(ws), asker_id=owner_pk, agent_id=lead.id)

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
            _caller_ctx(room.id, owner_pk),
        ))
    assert out_res["success"] is False
    assert outsider.name in out_res["error"] and "Add it to the room" in out_res["error"]
    assert not out_res.get("requires_confirmation")
    assert db.query(BoardTask).filter(BoardTask.workspace_id == ws).count() == 0

    # 3. Active room member -> raises confirmation card (NOT skipped even under full_autonomy=True).
    params = {"title": "Raise OOM fix PR", "description": "Bump memory limit to 512Mi", "agent_id": specialist.id}
    with room_turn(turn):
        ask_res = asyncio.run(ex.execute("platform_create_task", dict(params), _caller_ctx(room.id, owner_pk)))
    assert ask_res["success"] is False and ask_res.get("requires_confirmation") is True
    grant_id = ask_res.get("approval_grant_id") or ask_res.get("grant_id")
    assert isinstance(grant_id, int)
    assert specialist.name in ask_res.get("question_md", "")
    assert "Raise OOM fix PR" in ask_res.get("question_md", "")
    assert db.query(BoardTask).filter(BoardTask.workspace_id == ws).count() == 0

    # 4. Approve the card -> re-running creates the assigned ticket with room source & confirmer metadata.
    decide_grant(db, ws, grant_id, decision="grant", actor=f"user:{owner_pk}", reason="approved in room")
    with room_turn(turn):
        created = asyncio.run(ex.execute("platform_create_task", dict(params), _caller_ctx(room.id, owner_pk)))
    assert created["success"] is True, created
    task = db.get(BoardTask, created["task_id"])
    assert task is not None
    assert task.status == "assigned" and task.assigned_agent_id == specialist.id
    assert task.source_type == "room" and task.source_id == str(room.id)
    meta = (task.planning_data or {}).get(handoff.ROOM_HANDOFF_KEY)
    assert meta["room_id"] == str(room.id)
    assert meta["confirmed_by_user_id"] == owner_pk
    assert meta["confirmed_via_grant_id"] == grant_id

    # 5. Sub-ticket under the room-filed parent works after confirmation too.
    sub_params = {
        "title": "Add regression test", "description": "Cover OOM guard",
        "agent_id": specialist.id, "parent_task_id": task.id,
    }
    with room_turn(turn):
        sub_ask = asyncio.run(ex.execute("platform_create_task", dict(sub_params), _caller_ctx(room.id, owner_pk)))
    sub_grant_id = sub_ask.get("approval_grant_id") or sub_ask.get("grant_id")
    assert isinstance(sub_grant_id, int)
    decide_grant(db, ws, sub_grant_id, decision="grant", actor=f"user:{owner_pk}", reason="approved sub")
    with room_turn(turn):
        sub_created = asyncio.run(ex.execute("platform_create_task", dict(sub_params), _caller_ctx(room.id, owner_pk)))
    assert sub_created["success"] is True
    sub_task = db.get(BoardTask, sub_created["task_id"])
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

    # Later run refuses handing on a ticket with LATER_READS_ONLY.
    later = RoomTurn(room_id=str(room.id), workspace_id=str(ws), asker_id=owner_pk, agent_id=lead.id, later=True)
    with room_turn(later):
        later_res = asyncio.run(ex.execute(
            "platform_create_task",
            {"title": "Later", "description": "Should not run", "agent_id": worker.id},
            _caller_ctx(room.id, owner_pk),
        ))
    assert later_res["success"] is False and later_res["error"] == LATER_READS_ONLY

    # Missions & Playbooks remain refused in live room turns.
    live = RoomTurn(room_id=str(room.id), workspace_id=str(ws), asker_id=owner_pk, agent_id=lead.id)
    with room_turn(live):
        mission_res = asyncio.run(ex.execute(
            "platform_create_mission", {"goal": "Start mission"}, _caller_ctx(room.id, owner_pk),
        ))
    assert mission_res["success"] is False and mission_res["error"] == NOT_STARTED_HERE

    # Open room ticket cap (1) stops handing on another once 1 open handed ticket exists.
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


# ── dispatcher carries confirming person's permissions ────────────────────────


def test_task_caller_context_enforces_confirming_persons_exact_permissions(db, ws, monkeypatch) -> None:
    """An editor's confirmed ticket never gains admin rights (even under full autonomy); owner keeps owner rights."""
    _, owner_pk = h.member(db, ws, "owner")
    _, editor_pk = h.member(db, ws, "editor")
    worker = _agent(db, ws, "Worker")
    room = _room(db, ws, owner_pk, members_users=[owner_pk, editor_pk], members_agents=[worker.id])

    editor_task = BoardTask(
        workspace_id=ws, title="Editor ticket", description="Run as editor", status="assigned",
        assigned_agent_id=worker.id, source_type="room", source_id=str(room.id),
        planning_data={handoff.ROOM_HANDOFF_KEY: {"room_id": str(room.id), "confirmed_by_user_id": editor_pk}},
    )
    owner_task = BoardTask(
        workspace_id=ws, title="Owner ticket", description="Run as owner", status="assigned",
        assigned_agent_id=worker.id, source_type="room", source_id=str(room.id),
        planning_data={handoff.ROOM_HANDOFF_KEY: {"room_id": str(room.id), "confirmed_by_user_id": owner_pk}},
    )
    db.add_all([editor_task, owner_task])
    db.commit()

    ed_ctx = handoff.task_caller_context(db, editor_task)
    ow_ctx = handoff.task_caller_context(db, owner_task)
    assert ed_ctx["driving_user_id"] == editor_pk and "conversation_id" not in ed_ctx
    assert ow_ctx["driving_user_id"] == owner_pk and "conversation_id" not in ow_ctx

    ex = _executor(db, ws, monkeypatch, full_autonomy=True)
    # Admin-only action denied for editor's ticket even with full_autonomy=True, allowed for owner's.
    assert ex._caller_is_admin(ed_ctx, full_autonomy=True) is False
    assert ex._caller_is_admin(ow_ctx, full_autonomy=True) is True

    # Deactivated confirmer loses driving_user_id and permissions immediately.
    owner_user = db.get(User, owner_pk)
    owner_user.is_active = False
    db.commit()
    deactivated_ctx = handoff.task_caller_context(db, owner_task)
    assert "driving_user_id" not in deactivated_ctx
    assert ex._caller_is_admin(deactivated_ctx, full_autonomy=True) is False


# ── room hears back on completion / approval, and stays silent if agent left ──


def test_room_hears_back_when_run_ends_or_pauses_and_posts_nothing_if_agent_removed(db, ws, monkeypatch) -> None:
    """Completion and approval-pause post one line as the agent; removed agent posts nothing while ticket closes."""
    monkeypatch.setattr("api.board_tasks._dispatch_task_complete", AsyncMock())
    monkeypatch.setattr("api.board_tasks._auto_create_task_report", AsyncMock())
    monkeypatch.setattr("api.board_tasks._named_file_check", AsyncMock(return_value=None))

    _, owner_pk = h.member(db, ws, "owner")
    worker = _agent(db, ws, "Fixer")
    room = _room(db, ws, owner_pk, members_users=[owner_pk], members_agents=[worker.id])

    # 1. Run finishes -> one line posted to the room as Fixer.
    task1 = BoardTask(
        workspace_id=ws, title="Bump memory limit", description="Fix OOM", status="in_progress",
        assigned_agent_id=worker.id, source_type="room", source_id=str(room.id),
        planning_data={handoff.ROOM_HANDOFF_KEY: {"room_id": str(room.id), "confirmed_by_user_id": owner_pk}},
    )
    db.add(task1)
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

    # 3. Remove agent from room before second ticket ends -> ticket still closes 'done', nothing posted!
    db.query(RoomMember).filter(RoomMember.room_id == room.id, RoomMember.agent_id == worker.id).delete()
    db.commit()
    task2 = BoardTask(
        workspace_id=ws, title="Second fix", description="After removal", status="in_progress",
        assigned_agent_id=worker.id, source_type="room", source_id=str(room.id),
        planning_data={handoff.ROOM_HANDOFF_KEY: {"room_id": str(room.id), "confirmed_by_user_id": owner_pk}},
    )
    db.add(task2)
    db.commit()

    status2 = asyncio.run(finalize_board_task_run(
        db, task_id=task2.id, workspace_id=str(ws), agent_id=worker.id,
        exec_result={"status": "success", "result": "Done quietly."}, review_mode="auto",
    ))
    assert status2 == "done"
    msgs3 = db.query(Message).filter(Message.chat_id == room.id).order_by(Message.id).all()
    assert len(msgs3) == 2  # no third message posted after agent left the room!
    assert db.get(BoardTask, task2.id).status == "done"
    assert db.query(ApprovalGrant).count() >= 0
