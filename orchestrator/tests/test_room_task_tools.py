"""Room tool gate & workspace permissions for ``platform_create_task`` and ``platform_update_task`` (#1830).

* Both actions are classified in ``ALLOWED_IN_A_ROOM`` (and not in ``READ_IN_A_LATER_RUN``), so a room's live turn
  permits them while a room's later run (scheduled task / Watch) still refuses them with ``LATER_READS_ONLY``.
* Non-allowed task/work actions (``platform_assign_task``, ``platform_update_task_status``,
  ``platform_create_mission``) remain in ``STARTS_WORK_ELSEWHERE`` and are refused with ``NOT_STARTED_HERE``.
* Inside a room, ``PlatformActionExecutor.clear`` enforces the mark's asker's workspace permissions
  (``missions:create`` / ``missions:update``): owner, admin, editor and super_admin pass; viewer, non-members,
  missing askers and lookup errors are denied fail-closed even under full autonomy, before any approval card or
  handler runs.
* ``auto_approve`` on ``platform_create_task`` is held inside a room (no instruction is approval in a room).

No database, model or network.
"""
from __future__ import annotations

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pytest

from core.security.room_turn import RoomTurn, room_turn
from modules.tools.discovery import handlers_module_pages, platform_executor
from modules.tools.discovery.board_task_filing import auto_approve_on_create
from modules.tools.discovery.platform_executor import PlatformActionExecutor
from modules.tools.discovery.room_reads import (
    ALLOWED_IN_A_ROOM,
    LATER_READS_ONLY,
    NOT_IN_A_ROOM_REASON,
    NOT_STARTED_HERE,
    READ_IN_A_LATER_RUN,
    ROOM_CLASSES,
    ROOM_WORKSPACE_PERMISSIONS,
    STARTS_WORK_ELSEWHERE,
    room_permission_denial,
    room_refusal,
)

WS = UUID("00000000-0000-4000-8000-000000001830")
ROOM_ID = "5d1c2f9e-0000-4000-8000-000000001830"
LIVE = RoomTurn(room_id=ROOM_ID, workspace_id=str(WS), asker_id=11, agent_id=42)
LATER = RoomTurn(room_id=ROOM_ID, workspace_id=str(WS), asker_id=11, agent_id=42, later=True)
NO_ASKER = RoomTurn(room_id=ROOM_ID, workspace_id=str(WS), asker_id=0, agent_id=42)

CREATE = "platform_create_task"
UPDATE = "platform_update_task"
TASK_WRITE_TOOLS = (CREATE, UPDATE)


def _fake_db():
    db = MagicMock()
    db.begin_nested.return_value = nullcontext()
    return db


def _executor(monkeypatch, *, full_autonomy: bool = False):
    """PlatformActionExecutor with mock DB, quiet rate-limiter/hierarchy/follows-owner seams."""
    executor = PlatformActionExecutor(_fake_db(), WS)
    executor._full_autonomy = lambda: full_autonomy
    # Isolate the executor gate & permission path from DB-backed side helpers.
    monkeypatch.setattr(
        "modules.tools.discovery.follows_the_owner.refusal_for",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(executor, "_hierarchy_denial", lambda *args, **kwargs: None)
    monkeypatch.setattr(executor, "_rate_limited", AsyncMock(return_value=None))
    monkeypatch.setattr(
        "modules.tools.execution.tool_grants.give_back_unused",
        lambda *args, **kwargs: None,
    )
    return executor


def _context(asker_id: int, *, system_role=None):
    ctx = {"conversation_id": ROOM_ID, "driving_user_id": str(asker_id)}
    if system_role is not None:
        ctx["system_role"] = system_role
    return ctx


# ── room classification & later runs ──────────────────────────────────────────

@pytest.mark.parametrize("action", TASK_WRITE_TOOLS)
def test_task_create_and_update_are_allowed_in_live_room_and_refused_in_later_run(action):
    classes = [label for label, members in ROOM_CLASSES.items() if action in members]
    assert classes == ["allowed"]
    assert action in ALLOWED_IN_A_ROOM
    assert action not in STARTS_WORK_ELSEWHERE
    assert action not in READ_IN_A_LATER_RUN

    with room_turn(LIVE):
        assert room_refusal(action, {"title": "Incident follow-up"}) is None
    with room_turn(LATER):
        refused = room_refusal(action, {"title": "Incident follow-up"})
    assert refused is not None and refused["success"] is False
    assert refused["error"] == LATER_READS_ONLY
    assert refused["owner_reason"] == NOT_IN_A_ROOM_REASON


@pytest.mark.parametrize("action", [
    "platform_assign_task",
    "platform_update_task_status",
    "platform_create_mission",
    "platform_execute_playbook",
])
def test_non_allowed_task_and_work_tools_remain_refused_in_a_room(monkeypatch, action):
    executor = _executor(monkeypatch)
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[action] = handler

    with room_turn(LIVE):
        answer = asyncio.run(executor.execute(action, {"task_id": 1}, _context(LIVE.asker_id)))

    assert answer["success"] is False
    assert answer["error"] == NOT_STARTED_HERE
    assert answer["owner_reason"] == NOT_IN_A_ROOM_REASON
    handler.assert_not_called()


# ── authorized callers succeed in a room ──────────────────────────────────────

@pytest.mark.parametrize("action, params", [
    (CREATE, {"title": "Checkout 500s", "description": "Linked to INC-42"}),
    (UPDATE, {"task_id": 42, "priority": "urgent"}),
])
@pytest.mark.parametrize("role", ["owner", "admin", "editor"])
def test_authorized_workspace_roles_can_create_and_update_tasks_in_a_room(monkeypatch, action, params, role):
    seen_users = []

    def fake_role(db, workspace_id, user_id, super_admin):
        seen_users.append((workspace_id, user_id, super_admin))
        return role

    monkeypatch.setattr(handlers_module_pages, "role_of_user", fake_role)
    executor = _executor(monkeypatch)
    handler = AsyncMock(return_value={"success": True, "task_id": 42})
    executor._handlers[action] = handler

    with room_turn(LIVE):
        answer = asyncio.run(executor.execute(action, dict(params), _context(LIVE.asker_id)))

    assert answer == {"success": True, "task_id": 42}
    assert seen_users == [(WS, LIVE.asker_id, False)]
    handler.assert_awaited_once()


@pytest.mark.parametrize("action, params", [
    (CREATE, {"title": "Checkout 500s", "description": "Linked to INC-42"}),
    (UPDATE, {"task_id": 42, "title": "Updated title"}),
])
def test_super_admin_asker_can_create_and_update_tasks_in_a_room(monkeypatch, action, params):
    executor = _executor(monkeypatch)
    handler = AsyncMock(return_value={"success": True, "task_id": 42})
    executor._handlers[action] = handler

    with room_turn(LIVE):
        answer = asyncio.run(
            executor.execute(action, dict(params), _context(LIVE.asker_id, system_role="super_admin"))
        )

    assert answer == {"success": True, "task_id": 42}
    handler.assert_awaited_once()


# ── unauthorized callers are blocked in a room ────────────────────────────────

@pytest.mark.parametrize("action, params", [
    (CREATE, {"title": "Checkout 500s", "description": "Linked to INC-42"}),
    (UPDATE, {"task_id": 42, "priority": "high"}),
])
@pytest.mark.parametrize("role", ["viewer", None], ids=["viewer", "non-member"])
def test_unauthorized_workspace_roles_are_denied_even_with_full_autonomy(monkeypatch, action, params, role):
    monkeypatch.setattr(handlers_module_pages, "role_of_user", lambda db, ws, uid, su: role)
    executor = _executor(monkeypatch, full_autonomy=True)
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[action] = handler

    with room_turn(LIVE):
        answer = asyncio.run(executor.execute(action, dict(params), _context(LIVE.asker_id)))

    expected_perm = ROOM_WORKSPACE_PERMISSIONS[action]
    assert answer == {
        "success": False,
        "permission_denied": True,
        "required_permission": expected_perm,
        "error": f"Action '{action}' requires workspace permission '{expected_perm}'.",
    }
    handler.assert_not_called()


def test_room_permission_checks_the_marks_asker_not_spoofed_params_or_context(monkeypatch):
    """The permission check reads ``turn.asker_id`` from the server mark, never a spoofed user id."""
    looked_up = []

    def fake_role(db, workspace_id, user_id, super_admin):
        looked_up.append((user_id, super_admin))
        return "owner" if user_id == 999 else "viewer"

    monkeypatch.setattr(handlers_module_pages, "role_of_user", fake_role)
    executor = _executor(monkeypatch)
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[CREATE] = handler

    spoofed_params = {
        "title": "Spoofed",
        "description": "Trying to escalate",
        "_driving_user_id": 999,
        "_driving_super_admin": True,
    }
    spoofed_ctx = {"conversation_id": ROOM_ID, "driving_user_id": "999"}

    with room_turn(LIVE):
        answer = asyncio.run(executor.execute(CREATE, spoofed_params, spoofed_ctx))

    assert answer["success"] is False and answer["permission_denied"] is True
    assert looked_up == [(LIVE.asker_id, False)]
    handler.assert_not_called()


@pytest.mark.parametrize("action", TASK_WRITE_TOOLS)
def test_missing_asker_or_role_lookup_error_fails_closed_in_a_room(monkeypatch, action):
    executor = _executor(monkeypatch)
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[action] = handler

    with room_turn(NO_ASKER):
        no_asker = asyncio.run(executor.execute(action, {"task_id": 1}, _context(0, system_role="super_admin")))
    assert no_asker["success"] is False and no_asker["permission_denied"] is True

    def broken_role(db, ws, uid, su):
        raise RuntimeError("db unavailable")

    monkeypatch.setattr(handlers_module_pages, "role_of_user", broken_role)
    with room_turn(LIVE):
        errored = asyncio.run(executor.execute(action, {"task_id": 1}, _context(LIVE.asker_id)))
    assert errored["success"] is False and errored["permission_denied"] is True
    handler.assert_not_called()


def test_update_with_status_is_refused_as_not_started_here_before_card_or_handler(monkeypatch):
    """``platform_update_task`` with ``status`` is refused in a room before any gate, approval card, or handler."""
    monkeypatch.setattr(handlers_module_pages, "role_of_user", lambda db, ws, uid, su: "owner")
    ask_spy = MagicMock(side_effect=AssertionError("approval card must not be raised for refused room param"))
    monkeypatch.setattr("modules.tools.discovery.owner_only.platform_ask", ask_spy)

    executor = _executor(monkeypatch)
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[UPDATE] = handler

    with room_turn(LIVE):
        answer = asyncio.run(
            executor.execute(UPDATE, {"task_id": 42, "status": "done"}, _context(LIVE.asker_id))
        )

    assert answer["success"] is False
    assert answer["error"] == NOT_STARTED_HERE
    assert answer["owner_reason"] == NOT_IN_A_ROOM_REASON
    handler.assert_not_called()


@pytest.mark.parametrize("action, params", [
    (CREATE, {"title": "Run this", "description": "Now", "agent_id": 7}),
    (CREATE, {"title": "Run this", "description": "Now", "assigned_agent_name": "Scout"}),
    (UPDATE, {"task_id": 42, "agent_id": 7}),
    (UPDATE, {"task_id": 42, "agent_name": "Scout"}),
    (UPDATE, {"task_id": 42, "status": "in_progress"}),
    (UPDATE, {"task_id": 42, "status": "assigned"}),
    (UPDATE, {"task_id": 42, "send_back": True, "note": "Redo this"}),
])
def test_room_refuses_task_params_that_start_or_move_agent_work(monkeypatch, action, params):
    """Every create/update parameter that assigns, moves, or rejects a ticket is refused with ``NOT_STARTED_HERE``."""
    monkeypatch.setattr(handlers_module_pages, "role_of_user", lambda db, ws, uid, su: "owner")
    executor = _executor(monkeypatch)
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[action] = handler

    with room_turn(LIVE):
        answer = asyncio.run(executor.execute(action, dict(params), _context(LIVE.asker_id)))

    assert answer["success"] is False
    assert answer["error"] == NOT_STARTED_HERE
    assert answer["owner_reason"] == NOT_IN_A_ROOM_REASON
    handler.assert_not_called()


def test_outside_a_room_room_permission_denial_does_not_apply():
    assert room_permission_denial(None, WS, CREATE, None) is None
    assert room_permission_denial(None, WS, UPDATE, None) is None
    assert platform_executor.room_permission_denial is room_permission_denial


# ── auto_approve held in a room ───────────────────────────────────────────────

def test_auto_approve_on_create_is_held_inside_a_room():
    task = SimpleNamespace(id=7, title="Post", status="review")
    planning_data = {"approval_action": {"type": "publish_blog", "post_id": str(WS)}}
    notify = MagicMock()

    with room_turn(LIVE):
        approved, held_reason = auto_approve_on_create(
            _fake_db(), WS, task, planning_data, {"auto_approve": True}, notify,
        )

    assert approved is None
    assert held_reason == "not applied: a call in a room is no approval"
    assert task.status == "review"
    notify.assert_not_called()
