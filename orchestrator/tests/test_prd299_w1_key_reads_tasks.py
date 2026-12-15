"""PRD-299 US-103 (the board): a server key holding tasks:read reads its workspace's tickets over MCP.

The rule: at least what GET /api/v1/tasks and GET /api/v1/tasks/{id} give the key, and nothing those
routes hold back, nothing a team limits and nothing private to a person. Through POST /api/v1/mcp:

- platform_get_task answers the ticket as the owner reads it (its brief, prompt, result, error and
  agent), by its board number; never the card's Deliverable files (deliverables:read's, not
  tasks:read's), never a send-back's people (a key drives no one), never the linked room;
- platform_list_tasks answers the owner's rows, each with its number; another workspace's ticket is
  never listed or read;
- both say why a ticket waits (``blocked_reason``), on a ticket that has a reason, as the two REST routes do;
- platform_board_summary and platform_board_snapshot answer the counts with the busiest agents and the
  failed cards; never the owner's scheduled routines and never what waits for the owner (approvals and
  questions are approvals:read's, a room's card is its asker's);
- platform_board_snapshot with no limit lists a key its newest open tickets, fewer than it lists Auto,
  and counts every open one; asked for more than one reply holds, it is answered whole, its list
  ending early (tests/test_prd299_a_keys_answer_fits_the_route.py);
- platform_wait_for_task is not offered: it holds the call for up to a minute and a half;
- a widget turn holding tasks:read keeps the visitor's view.

The patterns are tests/test_prd299_w1_mcp_route.py (the route, real keys) and
tests/test_prd299_w1_server_key_surface.py (the board handlers on a key's turn).
"""
from __future__ import annotations

import asyncio
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from services.mcp_server.caller import UNKNOWN_TOOL
from tests.helpers_prd299 import (
    call_tool,
    drop_workspace,
    make_workspace,
    mint_server_key,
    route_client,
    tool_json,
    tool_text,
)

BOARD = ("mcp:connect", "tasks:read")
PRIVATE = "£42k"
FIRST_MORE = 100  # the first board number of the tickets a test adds to the two the fixture seeds
OWNER_TASK_KEYS = {"title", "description", "raw_prompt", "status", "priority", "review_mode", "assigned_agent",
                   "tags", "result", "error_message", "created_at", "started_at", "completed_at", "number"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _seed(new_session, ws, title="Offer letter"):
    """An agent and two tickets in ``ws``: #0007 done with its result, #0008 failed with its error."""
    s = new_session()
    agent = s.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status) "
                           "VALUES ('Recruiter', 'custom', CAST(:w AS uuid), 'active') RETURNING id"), {"w": ws}).scalar()
    ids = {}
    for seq, status, result, error in ((7, "done", f"Dear chef, {PRIVATE}", None),
                                       (8, "failed", None, f"stopped at {PRIVATE}")):
        ids[seq] = s.execute(text(
            "INSERT INTO board_tasks (workspace_id, title, description, raw_prompt, status, priority, "
            "assigned_agent_id, result, error_message, workspace_seq, created_by_type, created_by_id) "
            "VALUES (CAST(:w AS uuid), :title, :d, :p, :status, 'high', :a, :r, :e, :seq, 'api_key', 'sdk:test') "
            "RETURNING id"),
            {"w": ws, "title": f"{title} {seq}", "d": f"Offer {PRIVATE}", "p": f"Write it at {PRIVATE}",
             "status": status, "a": agent, "r": result, "e": error, "seq": seq}).scalar()
    s.commit()
    s.close()
    return ids


@pytest.fixture
def board(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-tasks"), make_workspace(new_session, "prd299-tasks-other")
    ids, elsewhere = _seed(new_session, ws), _seed(new_session, other, title="Elsewhere")
    key = mint_server_key(new_session, ws, BOARD)
    yield {"ws": ws, "ids": ids, "elsewhere": elsewhere, "key": key["key"], "client": route_client(monkeypatch)}
    drop_workspace(new_session, ws)
    drop_workspace(new_session, other)


def _call(board, name, arguments=None):
    reply = call_tool(board["client"], board["key"], name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def test_a_key_reads_a_ticket_as_the_owner_does_by_its_number(board, monkeypatch):
    from modules.tools.discovery import card_files

    monkeypatch.setattr(card_files, "card_file_paths", lambda db, ws, card_id: ["sessions/7/offer.md"])
    answer = _call(board, "platform_get_task", {"task_id": "#0007"})
    task = answer["task"]
    assert set(task) == OWNER_TASK_KEYS and task["number"] == "#0007"
    assert (task["description"], task["raw_prompt"], task["result"]) == (
        f"Offer {PRIVATE}", f"Write it at {PRIVATE}", f"Dear chef, {PRIVATE}")
    assert task["assigned_agent"] == "Recruiter" and task["priority"] == "high"
    assert card_files.FILES_KEY not in task and "linked_room_id" not in str(answer)
    failed = _call(board, "run_action", {"action": "platform_get_task", "params": {"task_id": "#0008"}})["task"]
    assert failed["error_message"] == f"stopped at {PRIVATE}"


def test_a_key_lists_the_owners_rows_of_its_own_workspace_only(board):
    listed = _call(board, "run_action", {"action": "platform_list_tasks", "params": {}})
    rows = sorted(listed["tasks"], key=lambda row: row["number"])
    assert [row["number"] for row in rows] == ["#0007", "#0008"] and listed["total"] == 2
    assert rows[0]["description"] == f"Offer {PRIVATE}" and rows[1]["error_message"] == f"stopped at {PRIVATE}"
    assert {row["assigned_agent"] for row in rows} == {"Recruiter"}
    assert "Elsewhere" not in str(listed)
    for ref in (board["elsewhere"][7], f"#{board['elsewhere'][7]:04d}"):
        other = call_tool(board["client"], board["key"], "platform_get_task", {"task_id": ref})
        assert "Elsewhere" not in tool_text(other)


WAITS = "Awaiting human approval (grant #7): every ticket an agent runs is approved first"


def test_a_key_reads_why_its_ticket_is_blocked(new_session, board):
    """14 Dec 2026: a key assigned its ticket to an agent and the workspace's approval rule stopped it. The
    ticket read Blocked through both tools, with no reason; the approval was the board's, not one the key
    had asked for, so the key's own approvals list did not show it either."""
    s = new_session()
    s.execute(text("UPDATE board_tasks SET status = 'blocked', blocked_reason = :why, error_message = NULL "
                   "WHERE id = :id"), {"why": WAITS, "id": board["ids"][8]})
    s.commit()
    s.close()
    one = _call(board, "platform_get_task", {"task_id": "#0008"})["task"]
    listed = _call(board, "run_action", {"action": "platform_list_tasks", "params": {}})["tasks"]
    rows = {row["number"]: row for row in listed}
    assert one["status"] == "blocked" and one["blocked_reason"] == WAITS == rows["#0008"]["blocked_reason"]
    assert set(one) == OWNER_TASK_KEYS | {"blocked_reason"}
    assert "blocked_reason" not in rows["#0007"]  # a ticket that waits for nothing carries no such key


def test_a_key_reads_the_boards_counts_agents_and_failures_never_the_owners_lists(board):
    summary = _call(board, "run_action", {"action": "platform_board_summary", "params": {}})
    assert summary["total_tasks"] == 2 and summary["by_status"] == {"done": 1, "failed": 1}
    assert summary["busiest_agents"] == [{"agent": "Recruiter", "task_count": 2}]
    assert [card.get("error") for card in summary["failed_tasks"]] == [f"stopped at {PRIVATE}"]
    snapshot = _call(board, "run_action", {"action": "platform_board_snapshot", "params": {}})
    assert [row["number"] for row in snapshot["open_tasks"]] == ["#0008"]
    assert snapshot["open_tasks"][0]["agent"] == "Recruiter" and "busiest_agents" in snapshot["counts"]
    for answer in (summary, snapshot):
        assert "waiting_for_you" not in answer and "scheduled" not in answer


def _open_tickets(new_session, ws, count):
    """``count`` more open tickets in ``ws``, each title as long as the snapshot lists one."""
    s = new_session()
    s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, status, priority, workspace_seq, created_by_type, "
        "created_by_id) SELECT CAST(:w AS uuid), rpad('Ticket ' || n, 120, ' wide'), 'inbox', 'high', n, "
        "'api_key', 'sdk:test' FROM generate_series(:first, :last) AS n"),
        {"w": ws, "first": FIRST_MORE, "last": FIRST_MORE + count - 1})
    s.commit()
    s.close()


def test_a_keys_snapshot_lists_its_newest_open_tickets_and_counts_every_one(new_session, board):
    from modules.tools.discovery.handlers_analytics import BOARD_SNAPSHOT_KEY_TASK_LIMIT as KEY_LIMIT

    more = KEY_LIMIT + 10
    _open_tickets(new_session, board["ws"], more)
    snapshot = _call(board, "run_action", {"action": "platform_board_snapshot", "params": {}})
    assert snapshot["open_task_count"] == len(snapshot["open_tasks"]) == KEY_LIMIT
    assert snapshot["open_task_total"] == more + 1  # and the failed #0008
    asked = _call(board, "run_action", {"action": "platform_board_snapshot", "params": {"limit": KEY_LIMIT + 5}})
    assert len(asked["open_tasks"]) == KEY_LIMIT + 5 and asked["open_task_total"] == more + 1


def test_a_snapshot_longer_than_one_reply_is_answered_whole_with_its_list_ending_early(new_session, board):
    from modules.tools.discovery.handlers_analytics import BOARD_SNAPSHOT_TASK_LIMIT as MOST
    from services.session_tools import MAX_TOOL_RESULT_CHARS

    _open_tickets(new_session, board["ws"], MOST)
    reply = call_tool(board["client"], board["key"], "run_action",
                      {"action": "platform_board_snapshot", "params": {"limit": MOST}})
    snapshot = tool_json(reply)  # read as JSON: before, the text was cut part-way and marked a success
    listed = snapshot["shortened"]["lists"]["open_tasks"]
    assert reply["isError"] is False and len(tool_text(reply)) <= MAX_TOOL_RESULT_CHARS
    assert listed["of"] == MOST and len(snapshot["open_tasks"]) == listed["listed"] < MOST
    assert snapshot["open_task_total"] == MOST + 1 and snapshot["counts"]["by_status"]["inbox"] == MOST


def test_a_page_longer_than_one_reply_reads_on_after_the_rows_it_lists(new_session, board):
    """A page of tickets that ends early says where the next one starts: after the rows it lists. It
    kept the uncut page's ``next_offset``, so a reader paging on by it never saw the rows left out."""
    from modules.tools.discovery.board_task_list import MAX_LIST_TASKS_LIMIT as MOST

    _open_tickets(new_session, board["ws"], MOST)
    first = _call(board, "run_action", {"action": "platform_list_tasks", "params": {"limit": MOST}})
    listed = first["shortened"]["lists"]["tasks"]
    assert listed["of"] == MOST and len(first["tasks"]) == listed["listed"] < MOST
    assert first["returned"] == first["next_offset"] == listed["listed"] and first["total"] == MOST + 2
    read, page = [], first
    for _ in range(MOST):  # paging on by next_offset reads every ticket, each once
        read += [row["number"] for row in page["tasks"]]
        if page["next_offset"] is None:
            break
        page = _call(board, "run_action", {"action": "platform_list_tasks",
                                           "params": {"limit": MOST, "offset": page["next_offset"]}})
    assert len(read) == len(set(read)) == MOST + 2


def test_waiting_on_a_ticket_is_not_offered(board):
    by_name = call_tool(board["client"], board["key"], "platform_wait_for_task", {"task_id": "#0007"})
    assert (by_name["isError"], tool_text(by_name)) == (True, UNKNOWN_TOOL)
    via_run = call_tool(board["client"], board["key"], "run_action",
                        {"action": "platform_wait_for_task", "params": {"task_id": "#0007"}})
    assert (via_run["isError"], tool_text(via_run)) == (True, SERVER_KEY_REFUSAL)


def test_a_widget_turn_with_tasks_read_keeps_the_visitors_view(new_session, board):
    from core.security.surface import WIDGET, turn_surface
    from modules.tools.discovery import board_task_list as board_list
    from modules.tools.discovery import handlers_analytics as analytics
    from modules.tools.discovery import handlers_board_tasks as tasks

    s = new_session()
    ws = UUID(board["ws"])
    try:
        with turn_surface(WIDGET, ("chat", "tasks:read")):
            one = asyncio.run(tasks.get_board_task(s, ws, {"task_id": board["ids"][7]}))
            listed = asyncio.run(board_list.list_board_tasks(s, ws, {}))
            summary = asyncio.run(analytics.board_summary(s, ws, {}))
    finally:
        s.close()
    assert set(one["task"]) == {"id", "title", "status", "created_at", "started_at", "completed_at"}
    assert all("number" not in row and "description" not in row for row in listed["tasks"])
    assert set(summary) == {"success", "total_tasks", "by_status", "by_priority"}
    assert PRIVATE not in str((one, listed, summary))
