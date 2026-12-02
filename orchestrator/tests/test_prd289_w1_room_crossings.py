"""PRD-289 Wave 1 (§5.6, US-106): a room's turn reads nothing across the room's rule.

* The activity feed (it lists the workspace's chats) and a skill script (it runs on the workspace's volume) are
  refused in a room before anything runs.
* No workspace file or command tool runs in a room, by any route: a ``workspace_*`` tool by its own name or
  through ``platform_execute`` (both reach ``execute_gated_workspace_action``), the file tools
  (``exec_file_ops``), ``execute_command``, ``http_request`` and ``ssh_execute``. Each runs as before on any
  other turn.
* The chat history is read by one statement per kind of turn: a room's binds that room alone, any other the
  person alone.
* A room's messages before the asked one are read by one row comparison over (time, id).

No database, worker or network.
"""
from __future__ import annotations

import asyncio
from datetime import datetime
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import pytest

from core.security.room_turn import RoomTurn, room_turn
from modules.tools.discovery.room_reads import NOT_ON_THE_WORKSPACE, NOT_READ_ACROSS, kept_to_the_room
from modules.tools.execution import exec_file_ops, exec_shell, exec_workspace

ROOM = RoomTurn(room_id="5d1c2f9e-0000-4000-8000-000000000002", workspace_id="ws-1", asker_id=9, agent_id=42)


def _passed_on(action, mark=None):
    reached = []

    async def execute(self, name, given, caller_context=None):
        reached.append(name)
        return {"success": True}

    with room_turn(mark):
        answer = asyncio.run(kept_to_the_room(execute)(None, action, {}, None))
    return answer, reached


# ── platform actions that cross the room's rule ───────────────────────────────

@pytest.mark.parametrize("action, said", [("platform_get_activity_feed", NOT_READ_ACROSS),
                                          ("platform_run_skill_script", NOT_ON_THE_WORKSPACE)])
def test_the_activity_feed_and_a_skill_script_are_refused_in_a_room(action, said):
    answer, reached = _passed_on(action, ROOM)

    assert (answer["success"], answer["error"], reached) == (False, said, [])
    assert _passed_on(action) == ({"success": True}, [action])


# ── the workspace's files and commands ────────────────────────────────────────

@pytest.fixture
def worker(monkeypatch):
    """The worker call and the declared gates, recorded: no gate stands in the way outside a room."""
    run = AsyncMock(return_value={"success": True, "ran": True})
    gates = MagicMock(return_value=None)
    monkeypatch.setattr(exec_workspace, "execute_workspace_action", run)
    monkeypatch.setattr(exec_workspace, "clear_declared_gates", gates)
    return NS(run=run, gates=gates)


def _gated(tool, mark=None):
    with room_turn(mark):
        return asyncio.run(exec_workspace.execute_gated_workspace_action(
            NS(db=None), tool, {"path": "data/board-pay.xlsx"}, workspace_id="ws-1", agent_id=42))


@pytest.mark.parametrize("tool", ["workspace_read_file", "workspace_list_dir", "workspace_exec",
                                  "workspace_write_file"])
def test_no_workspace_tool_runs_in_a_room_and_each_runs_as_before_outside_one(worker, tool):
    answer = _gated(tool, ROOM)

    assert (answer["success"], answer["error"], answer["tool"]) == (False, NOT_ON_THE_WORKSPACE, tool)
    worker.run.assert_not_called()
    worker.gates.assert_not_called()
    assert _gated(tool) == {"success": True, "ran": True}


@pytest.mark.parametrize("tool", ["read_file", "write_file", "list_directory", "create_directory", "delete_file"])
def test_no_file_tool_reaches_the_workspace_in_a_room(worker, tool):
    with room_turn(ROOM):
        answer = asyncio.run(exec_file_ops.execute_file_op(
            NS(db=None), tool, {"path": "data/board-pay.xlsx", "content": "x"}, agent_id=42, workspace_id="ws-1"))

    assert (answer["success"], answer["error"]) == (False, NOT_ON_THE_WORKSPACE)
    worker.run.assert_not_called()


def _command_tools():
    return [(exec_shell.execute_shell, "execute_command", {"command": "cat data/board-pay.xlsx"}),
            (exec_shell.execute_http_request, "http_request", {"url": "https://localhost/api/chats"}),
            (exec_shell.execute_ssh, "ssh_execute", {"host": "build.example", "command": "ls"})]


@pytest.mark.parametrize("run, tool, params", _command_tools(), ids=["execute_command", "http_request", "ssh_execute"])
def test_no_command_request_or_remote_command_runs_in_a_room(run, tool, params):
    executor = NS(action_executor=NS(execute_command=MagicMock(return_value=(True, "ran"))))
    with room_turn(ROOM):
        answer = asyncio.run(run(executor, tool, params, 42))

    assert (answer["success"], answer["error"], answer["tool"]) == (False, NOT_ON_THE_WORKSPACE, tool)
    executor.action_executor.execute_command.assert_not_called()


def test_a_command_outside_a_room_runs_as_before():
    executor = NS(action_executor=NS(execute_command=MagicMock(return_value=(True, "ran"))))
    answer = asyncio.run(exec_shell.execute_shell(executor, "execute_command", {"command": "ls"}, 42))

    assert answer == {"success": True, "action": "execute_command", "params": {"command": "ls"}, "result": "ran"}
    executor.action_executor.execute_command.assert_called_once_with("ls", timeout=30)


# ── the chat history's statement ──────────────────────────────────────────────

@pytest.mark.parametrize("order", ["oldest", "newest"])
def test_the_chat_history_reads_a_room_or_a_person_never_one_statement_for_both(order):
    from modules.tools.discovery.chat_history_read import _statement

    rooms, room_bound = _statement(order, user_id=9, room_id=ROOM.room_id)
    persons, person_bound = _statement(order, user_id=9, room_id=None)

    assert room_bound == {"room_id": ROOM.room_id}
    # The old one statement for both switched on "CAST(:room_id AS uuid) IS NULL"; the role filter's own
    # "CAST(:role AS text) IS NULL" belongs to both reads and is not that switch.
    assert ":user_id" not in rooms and "CAST(:room_id AS uuid) IS NULL" not in rooms and "c.kind = 'room'" in rooms
    assert person_bound == {"user_id": 9}
    assert ":room_id" not in persons and "c.kind <> 'room'" in persons and "c.user_id = :user_id" in persons


# ── the room's messages before the asked one ──────────────────────────────────

def test_a_rooms_messages_before_the_asked_one_are_one_row_comparison():
    from sqlalchemy.dialects import postgresql

    from services.rooms.turn_input import earlier_than

    asked = NS(created_at=datetime(2026, 12, 2, 9, 30), id="7b0c0d3e-0000-4000-8000-000000000003")
    sql = str(earlier_than(asked).compile(dialect=postgresql.dialect()))

    assert sql.startswith("(messages.created_at, messages.id) < (")
    assert " OR " not in sql and " AND " not in sql
