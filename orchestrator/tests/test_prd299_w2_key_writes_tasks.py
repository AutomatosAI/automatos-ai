"""PRD-299 wave 2 (US-201, the board): a server key holding tasks:write changes its workspace's tickets over MCP.

Through POST /api/v1/mcp, with real keys:

- platform_create_task files the ticket POST /api/v1/tasks files: the columns ``new_ticket_columns`` gives the
  same body, filed by the key (``API_KEY_FILER``, its principal), due by its priority, with no operator's
  consent; ``auto_approve`` and ``sla_deadline`` are refused and nothing is filed;
- the work a key's change starts later (the dispatcher's wake, a ticket's run) starts with no mark;
- what stands for a person's decision is refused, the card left as it was: Done, moving a card in Review or
  Done on, releasing a Blocked card or one someone else stopped, a send-back, a re-brief of worked cards,
  taking a review away, giving a held card to another agent;
- what is the key's goes through, recorded as the key's: words, priority, tags, a note, a person's review
  added, a stop, a cancel, a close, an assignment, a start;
- tasks:read alone opens none of it; another workspace's card answers as one that does not exist, untouched;
- a widget turn is unchanged.

The pattern is tests/test_prd299_w1_key_reads_tasks.py.
"""
from __future__ import annotations

import asyncio
import json
from datetime import timedelta
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.key_ticket_changes import (
    ACCEPTED,
    DONE_IS_A_PERSONS,
    IN_REVIEW,
    NO_LESS_REVIEW,
    NO_REBRIEF,
    NO_SEND_BACK,
    REOPENING,
    STOPPED,
    WAITS,
)
from modules.tools.discovery.key_ticket_fields import (
    EMPTY_TITLE,
    HOST_TAG,
    NOT_A_TAG_LIST,
    NOTHING_CHANGED,
    NOTHING_FILED,
    STOP_WITH_A_REASON,
)
from modules.tools.discovery.key_ticket_filing import DUE_BY_PRIORITY, NO_APPROVAL
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text

WRITER = ("mcp:connect", "tasks:read", "tasks:write")
READER = ("mcp:connect", "tasks:read")
TABLES = ("tool_execution_logs", "approval_grants", "board_tasks", "agents", "sdk_api_keys")
SOMEONE_ELSE = "user_2someone"
ELSEWHERE = 77
# (number, status, agent, result, review_mode, who stopped it)
CARDS = (
    (41, "inbox", None, "Draft ready", "auto", None),
    (42, "review", "Recruiter", "Draft", "human", None),
    (43, "done", "Recruiter", "Final", "human", None),
    (44, "blocked", "Recruiter", None, "auto", None),
    (45, "assigned", "Recruiter", None, "auto", None),
    (46, "blocked", "Recruiter", None, "auto", SOMEONE_ELSE),
    (47, "review", "Recruiter", "Draft", "human", None),
    (48, "inbox", None, None, "auto", None),
)
ROW = ("SELECT id, title, description, status, priority, review_mode, assigned_agent_id, tags, runtime_ref "
       "FROM board_tasks WHERE workspace_id = CAST(:w AS uuid) AND workspace_seq = :seq")


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _agent(s, ws, name):
    return s.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status) "
                          "VALUES (:n, 'custom', CAST(:w AS uuid), 'active') RETURNING id"), {"n": name, "w": ws}).scalar()


def _card(s, ws, seq, status, agent, result, review_mode, stopped_by, title=None):
    ref = {"operator_stop": {"status": status, "reason": "Held", "by": stopped_by}} if stopped_by else None
    s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, description, status, priority, review_mode, assigned_agent_id, "
        "result, runtime_ref, workspace_seq, created_by_type, created_by_id) "
        "VALUES (CAST(:w AS uuid), :t, 'The brief', :status, 'medium', :rm, :a, :r, CAST(:ref AS jsonb), :seq, "
        "'user', 'owner')"),
        {"w": ws, "t": title or f"Card {seq}", "status": status, "rm": review_mode, "a": agent, "r": result,
         "ref": json.dumps(ref) if ref else None, "seq": seq})


def _seed(new_session, ws, other):
    s = new_session()
    agents = {name: _agent(s, ws, name) for name in ("Recruiter", "Writer")}
    for seq, status, agent, result, review_mode, stopped_by in CARDS:
        _card(s, ws, seq, status, agents.get(agent), result, review_mode, stopped_by)
    _card(s, other, ELSEWHERE, "inbox", None, None, "auto", None, title="Elsewhere")
    s.commit()
    s.close()
    return agents


@pytest.fixture
def board(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-w2-tasks"), make_workspace(new_session, "prd299-w2-tasks-other")
    agents = _seed(new_session, ws, other)
    writer, reader = mint_server_key(new_session, ws, WRITER), mint_server_key(new_session, ws, READER)
    yield {"ws": ws, "other": other, "agents": agents, "key": writer["key"], "reader": reader["key"],
           "principal": f"sdk:{writer['id']}", "client": route_client(monkeypatch)}
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _run(board, action, params, key=None):
    return call_tool(board["client"], key or board["key"], "run_action", {"action": action, "params": params})


def _ok(board, action, params):
    reply = _run(board, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _row(new_session, ws, seq):
    s = new_session()
    try:
        return s.execute(text(ROW), {"w": ws, "seq": seq}).mappings().first()
    finally:
        s.close()


def _notes(row):
    return list((row["runtime_ref"] or {}).get("session_notes") or [])


def _marks(record):
    """A stand-in launcher that records whether it was started under a mark."""
    from core.security.surface import keyed_turn, server_key_turn

    def launcher(*_args, **_kwargs):
        record.append((server_key_turn(), keyed_turn()))
    return launcher


def test_a_ticket_filed_over_mcp_has_the_routes_columns(board, new_session, monkeypatch):
    import api.board_task_create as create
    from core.auth.server_key_gate import API_KEY_FILER
    from core.models.core import BoardTask
    from services.board_sla import PRIORITY_SLA_HOURS

    woken = []
    monkeypatch.setattr(create, "notify_task_available", _marks(woken))
    answer = _ok(board, "platform_create_task", {"title": "Call the supplier", "description": "Ask for the quote",
                                                 "priority": "high", "tags": ["acme"],
                                                 "assigned_agent_name": "Recruiter"})
    # The answer is the ticket, by its number: its unset result column never stands in for the whole answer.
    assert (answer["title"], answer["status"], "result" in answer) == ("Call the supplier", "assigned", False)
    seq = int(answer["number"].lstrip("#"))
    body = {"title": "Call the supplier", "description": "Ask for the quote", "priority": "high", "tags": ["acme"],
            "assigned_agent_id": board["agents"]["Recruiter"]}
    s = new_session()
    try:
        expected = create.new_ticket_columns(s, UUID(board["ws"]), body)
        task = s.query(BoardTask).filter(BoardTask.workspace_id == UUID(board["ws"]),
                                         BoardTask.workspace_seq == seq).one()
        grants = s.execute(text("SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid) "
                                "AND subject_id = :id"), {"w": board["ws"], "id": str(task.id)}).scalar()
    finally:
        s.close()
    assert {name: getattr(task, name) for name in expected} == expected
    assert (task.status, task.created_by_type, task.created_by_id) == ("assigned", API_KEY_FILER, board["principal"])
    due = task.created_at + timedelta(hours=PRIORITY_SLA_HOURS["high"])
    assert abs(task.sla_deadline - due) < timedelta(minutes=1)
    assert grants == 0  # a key is not the operator: no consent is recorded for its ticket
    assert woken == [(False, False)]  # the dispatcher's wake starts as the workspace's own


def test_a_module_keys_ticket_carries_its_module_tag(board, new_session):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.key_ticket_filing import file_as_the_key
    from services.module_host.module_keys import module_tag

    s = new_session()
    try:
        s.execute(text("UPDATE sdk_api_keys SET module_id = 'acme-crm' WHERE id = CAST(:id AS uuid)"),
                  {"id": board["principal"].split(":", 1)[1]})
        s.commit()
        with turn_surface(SERVER_KEY, WRITER, key=board["principal"]):
            answer = asyncio.run(file_as_the_key(s, UUID(board["ws"]), {"title": "From the CRM", "tags": ["lead"]}))
    finally:
        s.close()
    assert answer["success"] is True and answer["tags"] == ["lead", module_tag("acme-crm")]


def test_the_work_a_keys_change_starts_runs_with_no_mark(board, new_session, monkeypatch):
    import api.board_tasks as board_tasks
    import services.board_dispatcher as dispatcher

    woken, launched = [], []
    monkeypatch.setattr(dispatcher, "notify_task_available", _marks(woken))
    monkeypatch.setattr(board_tasks, "_launch_task_execution", _marks(launched))
    assigned = _ok(board, "platform_assign_task", {"task_id": "#0048", "agent_name": "Writer"})
    started = _ok(board, "platform_update_task_status", {"task_id": "#0045", "status": "in_progress"})
    assert assigned["status"] == "assigned" and started["triggered_execution"] is True
    assert (woken, launched) == ([(False, False)], [(False, False)])
    assert _row(new_session, board["ws"], 48)["assigned_agent_id"] == board["agents"]["Writer"]
    assert {note["by"] for note in _notes(_row(new_session, board["ws"], 48))} == {board["principal"]}


@pytest.mark.parametrize("params", [{"auto_approve": True}, {"sla_deadline": "2026-12-24T17:00:00Z"}])
def test_auto_approve_and_a_due_date_are_refused_and_nothing_is_filed(board, new_session, params):
    reply = _run(board, "platform_create_task", {"title": "Publish the post", "description": "On Monday", **params})
    assert reply["isError"] is True
    assert (NO_APPROVAL if "auto_approve" in params else DUE_BY_PRIORITY) in tool_text(reply)
    s = new_session()
    try:
        filed = s.execute(text("SELECT count(*) FROM board_tasks WHERE workspace_id = CAST(:w AS uuid) "
                               "AND title = 'Publish the post'"), {"w": board["ws"]}).scalar()
    finally:
        s.close()
    assert filed == 0


HOST_TAGS = [(["lead", "module:acme-crm"], "module:acme-crm"), (["module-install"], "module-install"),
             ([" Module:other "], " Module:other "), ("module:acme-crm", "module:acme-crm")]


@pytest.mark.parametrize("tags,tag", HOST_TAGS)
def test_a_key_sets_no_tag_only_the_module_host_gives(board, new_session, tags, tag):
    reply = _run(board, "platform_create_task", {"title": "Tagged by the key", "description": "A lead", "tags": tags})
    assert reply["isError"] is True and HOST_TAG.format(tag=tag, outcome=NOTHING_FILED) in tool_text(reply)
    before = dict(_row(new_session, board["ws"], 41))
    edited = _run(board, "platform_update_task", {"task_id": "#0041", "tags": tags if isinstance(tags, list) else [tags]})
    assert edited["isError"] is True and HOST_TAG.format(tag=tag, outcome=NOTHING_CHANGED) in tool_text(edited)
    assert dict(_row(new_session, board["ws"], 41)) == before
    s = new_session()
    try:
        assert s.execute(text("SELECT count(*) FROM board_tasks WHERE workspace_id = CAST(:w AS uuid) "
                              "AND title = 'Tagged by the key'"), {"w": board["ws"]}).scalar() == 0
    finally:
        s.close()


GIVEN_WITH = [
    ({"title": ""}, EMPTY_TITLE),
    ({"title": "   "}, EMPTY_TITLE),
    ({"priority": "whenever"}, "Invalid priority: whenever."),
    ({"review_mode": "sometimes"}, "Invalid review_mode: sometimes."),
    ({"tags": "acme"}, NOT_A_TAG_LIST),
    ({"tags": ["acme", "module:acme-crm"]}, HOST_TAG.format(tag="module:acme-crm", outcome=NOTHING_CHANGED)),
    ({"status": "nowhere"}, "Invalid status: nowhere."),
    ({"status": "blocked"}, STOP_WITH_A_REASON),
]


@pytest.mark.parametrize("fields,refusal", GIVEN_WITH)
def test_an_edit_the_tool_refuses_gives_the_card_to_no_agent(board, new_session, monkeypatch, fields, refusal):
    """An edit that also names an agent gives the card first: the edit's own fields are checked before that, so
    a refused call leaves the card unassigned and wakes nothing."""
    import api.board_tasks as board_tasks
    import services.board_dispatcher as dispatcher

    woken, launched = [], []
    monkeypatch.setattr(dispatcher, "notify_task_available", _marks(woken))
    monkeypatch.setattr(board_tasks, "_launch_task_execution", _marks(launched))
    before = dict(_row(new_session, board["ws"], 48))
    reply = _run(board, "platform_update_task", {"task_id": "#0048", "agent_id": board["agents"]["Writer"], **fields})
    assert reply["isError"] is True and refusal in tool_text(reply)
    assert dict(_row(new_session, board["ws"], 48)) == before
    assert before["assigned_agent_id"] is None and (woken, launched) == ([], [])


REFUSED = [
    ("platform_update_task_status", {"task_id": "#0041", "status": "done"}, 41, DONE_IS_A_PERSONS),
    ("platform_update_task", {"task_id": "#0041", "status": "done"}, 41, DONE_IS_A_PERSONS),
    ("platform_update_task_status", {"task_ids": ["#0041", "#0045"], "status": "done"}, 41, DONE_IS_A_PERSONS),
    ("platform_update_task_status", {"task_id": "#0042", "status": "assigned", "note": "Redo it"}, 42, IN_REVIEW),
    ("platform_update_task_status", {"task_id": "#0042", "status": "in_progress"}, 42, IN_REVIEW),
    ("platform_update_task", {"task_id": "#0042", "send_back": True, "note": "Redo it"}, 42, NO_SEND_BACK),
    ("platform_update_task", {"task_id": "#0042", "description": "A new brief"}, 42, NO_REBRIEF),
    ("platform_update_task", {"task_id": "#0042", "review_mode": "auto"}, 42, NO_LESS_REVIEW),
    ("platform_assign_task", {"task_id": "#0042", "agent_name": "Writer"}, 42, IN_REVIEW),
    ("platform_update_task", {"task_id": "#0042", "agent_name": "Writer"}, 42, IN_REVIEW),
    ("platform_update_task_status", {"task_id": "#0043", "status": "assigned"}, 43, ACCEPTED),
    ("platform_update_task_status", {"task_id": "#0044", "status": "assigned"}, 44, WAITS),
    ("platform_update_task_status", {"task_id": "#0046", "status": "in_progress"}, 46, STOPPED),
    # Stopping a card that already waits would put the key's name on the wait: refused, the hold as it was.
    ("platform_update_task_status", {"task_id": "#0044", "status": "blocked", "blocked_reason": "Mine"}, 44, WAITS),
    ("platform_update_task_status", {"task_id": "#0046", "status": "blocked", "blocked_reason": "Mine"}, 46, STOPPED),
]


@pytest.mark.parametrize("action,params,seq,refusal", REFUSED)
def test_a_key_never_makes_a_persons_decision(board, new_session, action, params, seq, refusal):
    before = dict(_row(new_session, board["ws"], seq))
    reply = _run(board, action, params)
    assert reply["isError"] is True
    assert refusal.format(label=f"Ticket #{seq:04d}") in tool_text(reply)
    assert dict(_row(new_session, board["ws"], seq)) == before


def test_a_key_words_stops_cancels_and_closes_cards_as_its_own(board, new_session):
    who = board["principal"]
    _ok(board, "platform_update_task", {"task_id": "#0041", "title": "Call the supplier", "priority": "urgent",
                                        "tags": ["acme"], "review_mode": "human", "note": "From the CRM"})
    _ok(board, "platform_update_task_status", {"task_id": "#0048", "status": "blocked",
                                               "blocked_reason": "Waiting on the customer"})
    _ok(board, "platform_update_task_status", {"task_id": "#0047", "status": "cancelled", "note": "Withdrawn"})
    _ok(board, "platform_update_task_status", {"task_id": "#0043", "status": "closed"})
    edited, blocked, cancelled, closed = (_row(new_session, board["ws"], seq) for seq in (41, 48, 47, 43))
    assert (edited["title"], edited["priority"], edited["tags"], edited["review_mode"]) == (
        "Call the supplier", "urgent", ["acme"], "human")
    assert {"note": "From the CRM", "by": who} in [{k: n[k] for k in ("note", "by")} for n in _notes(edited)]
    assert (blocked["status"], blocked["runtime_ref"]["operator_stop"]["by"]) == ("blocked", who)
    assert (cancelled["status"], cancelled["runtime_ref"]["operator_stop"]["by"]) == ("cancelled", who)
    assert closed["status"] == "closed"
    for row in (edited, blocked, cancelled, closed):
        assert _notes(row) and {note["by"] for note in _notes(row)} == {who}


def test_a_key_moves_on_a_card_it_stopped_itself(board, new_session, monkeypatch):
    import services.board_dispatcher as dispatcher

    monkeypatch.setattr(dispatcher, "notify_task_available", _marks([]))
    _ok(board, "platform_update_task_status", {"task_id": "#0045", "status": "blocked", "blocked_reason": "Hold"})
    moved = _ok(board, "platform_update_task_status", {"task_id": "#0045", "status": "assigned"})
    assert moved["status"] == "assigned"
    assert "operator_stop" not in (_row(new_session, board["ws"], 45)["runtime_ref"] or {})


REOPENED = [
    ("platform_update_task_status", {"status": "assigned"}),
    ("platform_update_task_status", {"status": "in_progress"}),
    ("platform_update_task_status", {"status": "blocked", "blocked_reason": "Hold"}),
    ("platform_update_task", {"status": "inbox"}),
    ("platform_assign_task", {"agent_name": "Writer"}),
    ("platform_update_task", {"agent_name": "Writer"}),
]


@pytest.mark.parametrize("seq,closing", [(42, "cancelled"), (43, "closed"), (44, "cancelled"), (46, "cancelled"),
                                         (45, "cancelled")])
def test_a_key_never_reopens_a_card_that_is_cancelled_or_closed(board, new_session, seq, closing):
    """A cancel is no way round a wait: a card in Review, Done, waiting or stopped by someone else, once a
    key cancels or closes it, stays so for every key (a card the key cancelled itself included)."""
    ref = f"#{seq:04d}"
    _ok(board, "platform_update_task_status", {"task_id": ref, "status": closing})
    before = dict(_row(new_session, board["ws"], seq))
    assert before["status"] == closing
    for action, params in REOPENED:
        reply = _run(board, action, {"task_id": ref, **params})
        assert reply["isError"] is True, (action, params)
        assert REOPENING.format(label=f"Ticket #{seq:04d}") in tool_text(reply), (action, params)
    assert dict(_row(new_session, board["ws"], seq)) == before


READ_KEY_CALLS = [
    ("platform_create_task", {"title": "Not filed", "description": "By a key that only reads"}),
    ("platform_assign_task", {"task_id": "#0048", "agent_name": "Writer"}),
    ("platform_update_task", {"task_id": "#0041", "title": "Not renamed"}),
    ("platform_update_task_status", {"task_id": "#0041", "status": "cancelled"}),
]


@pytest.mark.parametrize("action,params", READ_KEY_CALLS)
def test_the_read_scope_alone_changes_nothing(board, new_session, action, params):
    before = [dict(_row(new_session, board["ws"], seq)) for seq in (41, 48)]
    reply = _run(board, action, params, key=board["reader"])
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
    assert [dict(_row(new_session, board["ws"], seq)) for seq in (41, 48)] == before
    s = new_session()
    try:
        assert s.execute(text("SELECT count(*) FROM board_tasks WHERE workspace_id = CAST(:w AS uuid)"),
                         {"w": board["ws"]}).scalar() == len(CARDS)
    finally:
        s.close()


def test_another_workspaces_card_answers_as_not_found_and_is_untouched(board, new_session):
    before = dict(_row(new_session, board["other"], ELSEWHERE))
    ref = f"#{ELSEWHERE:04d}"
    for action, params in (("platform_update_task_status", {"task_id": ref, "status": "cancelled"}),
                           ("platform_update_task", {"task_id": ref, "title": "Taken"}),
                           ("platform_assign_task", {"task_id": ref, "agent_name": "Recruiter"}),
                           ("platform_create_task", {"title": "Child", "description": "Of another's card",
                                                     "parent_task_id": ref})):
        reply = _run(board, action, params)
        assert reply["isError"] is True and "Elsewhere" not in tool_text(reply)
        assert "Missing required" not in tool_text(reply), action  # refused for the card, not for the call's shape
    assert dict(_row(new_session, board["other"], ELSEWHERE)) == before
    s = new_session()
    try:
        assert s.execute(text("SELECT count(*) FROM board_tasks WHERE title = 'Child' "
                              "AND workspace_id = CAST(:w AS uuid)"), {"w": board["ws"]}).scalar() == 0
    finally:
        s.close()


def test_a_widget_turn_is_unchanged(board, new_session):
    from core.security.surface import SERVER_KEY, WIDGET, turn_surface
    from core.security.ticket_targets import a_keys_ticket_change
    from modules.tools.discovery import handlers_board_task_done as done
    from modules.tools.discovery.key_ticket_changes import who_changes

    with turn_surface(WIDGET, ("chat", "tasks:write")):
        assert a_keys_ticket_change(None) is False and who_changes("platform_tool") == "platform_tool"
        s = new_session()
        try:
            moved = asyncio.run(done.update_board_task_status(
                s, UUID(board["ws"]), {"task_id": "#0048", "status": "blocked", "blocked_reason": "Hold"}))
        finally:
            s.close()
    assert moved["success"] is True
    assert _row(new_session, board["ws"], 48)["runtime_ref"]["operator_stop"]["by"] == "platform_tool"
    with turn_surface(SERVER_KEY, READER, key=board["principal"]):
        assert a_keys_ticket_change(None) is False  # tasks:read alone
    with turn_surface(SERVER_KEY, WRITER, key=board["principal"]):
        assert a_keys_ticket_change(None) is True and a_keys_ticket_change(7) is False
