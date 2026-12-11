"""PRD-299 wave 4 (missions-b): platform_delete_task, the board's Delete, for a server key holding tasks:write.

Through POST /api/v1/mcp, with real keys:

- a key's delete of a ticket of its workspace waits for a person: one approval, and the ticket is still there;
- another workspace's ticket, a Mission's card and a ticket in progress are refused with the rule's sentence, and
  nobody is asked;
- a key holding tasks:read alone is refused.

The handler itself, entered on a server key's turn as the granted run enters it (``turn_surface``):

- removes the ticket and answers its id and number;
- holds the rule again: a ticket that went in progress meanwhile is refused and kept.

Off a key's turn the handler removes the ticket the call names; the REST route answers as it did
(``{"success": true, "deleted_id": <id>}``, 404 for a ticket of another workspace).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from fastapi import HTTPException
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.key_ticket_deletes import A_MISSIONS_CARD, IN_PROGRESS
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

DELETE = "platform_delete_task"
WRITER = ("mcp:connect", "tasks:read", "tasks:write")
READER = ("mcp:connect", "tasks:read")
TABLES = ("approval_grants", "tool_execution_logs", "board_tasks", "sdk_api_keys")
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
SEQ_ROW = "SELECT id, status FROM board_tasks WHERE workspace_id = CAST(:w AS uuid) AND workspace_seq = :seq"
# (number, status, source_type)
CARDS = ((41, "inbox", "user"), (42, "in_progress", "user"), (43, "in_progress", "orchestration"),
         (44, "done", "user"))
ELSEWHERE = 77


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _card(s, ws, seq, status, source_type, title=None):
    s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, status, priority, source_type, workspace_seq, "
        "created_by_type, created_by_id) VALUES (CAST(:w AS uuid), :t, :st, 'medium', :src, :seq, 'user', 'owner')"),
        {"w": ws, "t": title or f"Card {seq}", "st": status, "src": source_type, "seq": seq})


@pytest.fixture
def board(new_session, monkeypatch):
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    no_redis(monkeypatch)
    ws, other = make_workspace(new_session, "prd299-w4-delete"), make_workspace(new_session, "prd299-w4-delete-o")
    s = new_session()
    for seq, status, source_type in CARDS:
        _card(s, ws, seq, status, source_type)
    _card(s, other, ELSEWHERE, "inbox", "user", title="Elsewhere")
    s.commit()
    s.close()
    writer, reader = mint_server_key(new_session, ws, WRITER), mint_server_key(new_session, ws, READER)
    yield NS(ws=ws, other=other, key=writer["key"], reader=reader["key"], principal=f"sdk:{writer['id']}",
             client=route_client(monkeypatch), new_session=new_session)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _one(board, sql, params):
    s = board.new_session()
    try:
        return s.execute(text(sql), params).fetchone()
    finally:
        s.close()


def _grants(board):
    return _one(board, GRANTS, {"w": board.ws})[0]


def _card_row(board, seq, ws=None):
    return _one(board, SEQ_ROW, {"w": ws or board.ws, "seq": seq})


def _run(board, params, key=None):
    return call_tool(board.client, key or board.key, "run_action", {"action": DELETE, "params": params})


def _refused(board, ref):
    reply = _run(board, {"task_id": ref})
    assert reply["isError"] is True, tool_text(reply)
    assert _grants(board) == 0
    return tool_text(reply)


def _handler(board, params, *, as_the_key=True):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.handlers_board_task_delete import delete_task

    s = board.new_session()
    try:
        if not as_the_key:
            return asyncio.run(delete_task(s, UUID(board.ws), params))
        with turn_surface(SERVER_KEY, WRITER, key=board.principal):
            return asyncio.run(delete_task(s, UUID(board.ws), params))
    finally:
        s.close()


def test_a_keys_delete_waits_for_a_person_and_deletes_nothing(board):
    reply = _run(board, {"task_id": "#0041"})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", DELETE)
    assert _grants(board) == 1 and _card_row(board, 41) is not None


def test_another_workspaces_ticket_is_not_found_and_nobody_is_asked(board):
    said = _refused(board, f"#00{ELSEWHERE}")
    assert "Elsewhere" not in said
    assert _card_row(board, ELSEWHERE, board.other) is not None


def test_a_missions_card_is_refused_and_nobody_is_asked(board):
    assert _refused(board, "#0043") == A_MISSIONS_CARD.format(label="Ticket #0043")
    assert _card_row(board, 43) is not None


def test_a_ticket_in_progress_is_refused_and_nobody_is_asked(board):
    assert _refused(board, "#0042") == IN_PROGRESS.format(label="Ticket #0042")
    assert _card_row(board, 42) is not None


def test_a_list_or_a_flag_names_no_ticket_and_nobody_is_asked(board):
    for ref in (["#0041"], True):
        _refused(board, ref)
    assert _card_row(board, 41) is not None


def test_tasks_read_alone_is_refused(board):
    reply = _run(board, {"task_id": "#0041"}, key=board.reader)
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
    assert _grants(board) == 0 and _card_row(board, 41) is not None


def test_the_granted_run_on_the_keys_turn_removes_the_ticket(board):
    card = _card_row(board, 44)
    answer = _handler(board, {"task_id": "#0044"})
    assert (answer["success"], answer["deleted_id"], answer["number"]) == (True, card.id, "#0044")
    assert _card_row(board, 44) is None


def test_the_granted_run_holds_the_rule_again(board):
    s = board.new_session()
    s.execute(text("UPDATE board_tasks SET status = 'in_progress' WHERE workspace_id = CAST(:w AS uuid) "
                   "AND workspace_seq = 41"), {"w": board.ws})
    s.commit()
    s.close()
    answer = _handler(board, {"task_id": "#0041"})
    assert answer == {"success": False, "error": IN_PROGRESS.format(label="Ticket #0041")}
    assert _card_row(board, 41) is not None


def test_off_a_keys_turn_the_handler_removes_the_ticket_named(board):
    answer = _handler(board, {"task_id": "#0042"}, as_the_key=False)
    assert answer["success"] is True and answer["number"] == "#0042"
    assert _card_row(board, 42) is None


def test_the_rest_route_answers_as_before(board):
    from api.board_tasks import delete_task

    card = _card_row(board, 41)
    ctx = NS(workspace_id=UUID(board.ws))
    s = board.new_session()
    try:
        assert delete_task(card.id, ctx, s) == {"success": True, "deleted_id": card.id}
        theirs = _card_row(board, ELSEWHERE, board.other)
        with pytest.raises(HTTPException) as refused:
            delete_task(theirs.id, ctx, s)
        assert refused.value.status_code == 404
    finally:
        s.close()
    assert _card_row(board, 41) is None and _card_row(board, ELSEWHERE, board.other) is not None
