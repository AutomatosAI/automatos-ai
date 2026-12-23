"""PRD-299 wave 2 (US-201, the board): the card a server key's call names is the card its rules judge and the card
the tool changes.

Through POST /api/v1/mcp, with a real key holding tasks:write: each card a call names, in ``task_id`` and in each
entry of ``task_ids``, is read once (``key_ticket_refs.cards_named``). A reference that names no card of the
workspace (another spelling of the card's id, a JSON true, a list) answers as a card that does not exist, and
nothing is changed; one such entry in ``task_ids`` refuses the whole call. A reference that does name a card (bare
digits with spaces, a whole JSON number) names it for the rules too, which judge it. The tool is handed the ids
that were read.

The cards' board numbers are far above any id the test database gives, so bare digits of a card's id name that
card by its id and never another card by its number.
"""
from __future__ import annotations

import asyncio
import json
from uuid import UUID

import pytest
from sqlalchemy import text

from services.ticket_refs import NO_TICKET_SAID
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_text

WRITER = ("mcp:connect", "tasks:read", "tasks:write")
TABLES = ("tool_execution_logs", "approval_grants", "board_tasks", "agents", "sdk_api_keys")
REVIEW, WAITING, CANCELLED, INBOX = 900_001, 900_002, 900_003, 900_004
# (number, status, has an agent, result, review_mode)
CARDS = (
    (REVIEW, "review", True, "Draft", "human"),
    (WAITING, "blocked", True, None, "auto"),
    (CANCELLED, "cancelled", True, None, "auto"),
    (INBOX, "inbox", False, None, "auto"),
)
ROW = ("SELECT id, title, description, status, priority, review_mode, assigned_agent_id, tags, result, runtime_ref "
       "FROM board_tasks WHERE workspace_id = CAST(:w AS uuid) AND workspace_seq = :seq")


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _seed(new_session, ws):
    s = new_session()
    agents = {name: s.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status) VALUES "
                                   "(:n, 'custom', CAST(:w AS uuid), 'active') RETURNING id"),
                              {"n": name, "w": ws}).scalar() for name in ("Recruiter", "Writer")}
    for seq, status, has_agent, result, review_mode in CARDS:
        s.execute(text(
            "INSERT INTO board_tasks (workspace_id, title, description, status, priority, review_mode, "
            "assigned_agent_id, result, workspace_seq, created_by_type, created_by_id) VALUES (CAST(:w AS uuid), "
            ":t, 'The brief', :status, 'medium', :rm, :a, :r, :seq, 'user', 'owner')"),
            {"w": ws, "t": f"Card {seq}", "status": status, "rm": review_mode,
             "a": agents["Recruiter"] if has_agent else None, "r": result, "seq": seq})
    s.commit()
    s.close()


@pytest.fixture
def board(new_session, monkeypatch):
    import services.board_dispatcher as dispatcher

    monkeypatch.setattr(dispatcher, "notify_task_available", lambda *_a, **_k: None)
    ws = make_workspace(new_session, "prd299-w2-tasks-refs")
    _seed(new_session, ws)
    writer = mint_server_key(new_session, ws, WRITER)
    yield {"ws": ws, "key": writer["key"], "principal": f"sdk:{writer['id']}", "client": route_client(monkeypatch)}
    drop_workspace(new_session, ws, TABLES)


def _run(board, action, params):
    return call_tool(board["client"], board["key"], "run_action", {"action": action, "params": params})


def _row(new_session, ws, seq):
    s = new_session()
    try:
        return dict(s.execute(text(ROW), {"w": ws, "seq": seq}).mappings().first())
    finally:
        s.close()


# What each rule protects: (action, the card, the call's other fields).
PROTECTED = [
    ("platform_update_task_status", REVIEW, {"status": "done"}),             # Done is a person's approval
    ("platform_update_task_status", WAITING, {"status": "assigned"}),        # a Blocked card waits for a person
    ("platform_update_task_status", CANCELLED, {"status": "assigned"}),      # a cancelled card stays so
    ("platform_assign_task", REVIEW, {"agent_name": "Writer"}),              # a Review card is not given away
    ("platform_assign_task", CANCELLED, {"agent_name": "Writer"}),
    ("platform_update_task", REVIEW, {"review_mode": "auto"}),              # a person's review is not taken off
    ("platform_update_task", REVIEW, {"agent_name": "Writer"}),
    ("platform_update_task", REVIEW, {"status": "done"}),
    ("platform_update_task", WAITING, {"status": "assigned"}),
]
# Spellings of the card's own id that name no card (the tool would read each as that id, or as id 1).
NAMES_NONE = ("plus", "underscore", "true", "list")
# Spellings that name the card itself: the rules judge it.
NAMES_IT = ("spaced", "whole_float")


def _spelling(how, card_id):
    return {"plus": f"+{card_id}", "underscore": f"0_{card_id}", "true": True,
            "list": [f"#{INBOX}", f"+{card_id}"], "spaced": f" {card_id} ", "whole_float": float(card_id)}[how]


def _call(action, ref, fields):
    if action == "platform_update_task_status" and isinstance(ref, list):
        return {"task_ids": ref, **fields}
    return {"task_id": ref, **fields}


@pytest.mark.parametrize("how", NAMES_NONE + NAMES_IT)
@pytest.mark.parametrize("action,seq,fields", PROTECTED)
def test_a_card_named_another_way_is_still_the_card_the_rules_judge(board, new_session, action, seq, fields, how):
    before = {n: _row(new_session, board["ws"], n) for n in (seq, INBOX)}
    ref = _spelling(how, before[seq]["id"])
    reply = _run(board, action, _call(action, ref, fields))
    assert reply["isError"] is True, tool_text(reply)
    if how in NAMES_NONE:  # answered as a card that does not exist: the tool was not called
        odd = ref[-1] if isinstance(ref, list) and action == "platform_update_task_status" else ref
        assert NO_TICKET_SAID.format(ref=odd) in tool_text(reply)
    assert {n: _row(new_session, board["ws"], n) for n in (seq, INBOX)} == before


def test_one_entry_that_names_no_card_refuses_the_whole_bulk_move(board, new_session):
    before = {n: _row(new_session, board["ws"], n) for n in (INBOX, WAITING)}
    odd = f"+{before[WAITING]['id']}"
    reply = _run(board, "platform_update_task_status", {"task_ids": [f"#{INBOX}", odd], "status": "cancelled"})
    assert reply["isError"] is True and NO_TICKET_SAID.format(ref=odd) in tool_text(reply)
    assert {n: _row(new_session, board["ws"], n) for n in (INBOX, WAITING)} == before


def test_the_tool_is_handed_the_card_the_rules_read(board, new_session):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.key_ticket_changes import a_keys_assignment, a_keys_edit, a_keys_move
    from services.ticket_numbers import TicketId

    seen = []

    async def tool(_db, _ws, params):
        seen.append(params)
        return {"success": True}

    card_id = _row(new_session, board["ws"], INBOX)["id"]
    sent = {"task_id": f" {card_id} ", "task_ids": [f"#{INBOX}", card_id], "status": "assigned", "agent_name": "Writer"}
    s = new_session()
    try:
        with turn_surface(SERVER_KEY, WRITER, key=board["principal"]):
            for wrap in (a_keys_move, a_keys_assignment, a_keys_edit):
                asyncio.run(wrap(tool)(s, UUID(board["ws"]), sent))
    finally:
        s.close()
    assert len(seen) == 3
    for params in seen:
        assert type(params["task_id"]) is TicketId and params["task_id"] == card_id
        assert [type(i) for i in params["task_ids"]] == [TicketId, TicketId] and params["task_ids"] == [card_id] * 2
    assert sent["task_id"] == f" {card_id} "  # the call itself is left as it was
    assert json.dumps(seen[0]["task_ids"]) == json.dumps([card_id, card_id])



UNREADABLE = "\u00b2"  # a digit to str.isdigit, and no ticket's number or id (ticket_numbers.plain_digits)


def test_a_parent_no_number_reads_answers_as_no_card_and_nothing_is_filed(board, new_session):
    """The parent a key's new ticket names is read as every other card a key's call names: what is no ticket's
    number is refused in the ticket tools' own sentence."""
    reply = _run(board, "platform_create_task", {"title": "A child", "description": "Of no card",
                                                 "parent_task_id": UNREADABLE})
    assert reply["isError"] is True and NO_TICKET_SAID.format(ref=UNREADABLE) in tool_text(reply)
    s = new_session()
    try:
        assert s.execute(text("SELECT count(*) FROM board_tasks WHERE workspace_id = CAST(:w AS uuid)"),
                         {"w": board["ws"]}).scalar() == len(CARDS)
    finally:
        s.close()


def test_a_keys_new_ticket_names_its_parent_by_number(board, new_session):
    reply = _run(board, "platform_create_task", {"title": "A child", "description": "Of the Inbox card",
                                                 "parent_task_id": f"#{INBOX}"})
    assert reply["isError"] is False, tool_text(reply)
    s = new_session()
    try:
        parent = s.execute(text("SELECT parent_task_id FROM board_tasks WHERE workspace_id = CAST(:w AS uuid) "
                                "AND title = 'A child'"), {"w": board["ws"]}).scalar()
    finally:
        s.close()
    assert parent == _row(new_session, board["ws"], INBOX)["id"]
