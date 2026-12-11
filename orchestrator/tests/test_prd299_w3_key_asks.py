"""PRD-299 wave 3 (governance:write): a server key asks a person a question on a Task's card over MCP.

Through POST /api/v1/mcp, with real keys (``modules/tools/discovery/ask_key_writes.py``):

- a key holding governance:write and tasks:write asks on a card it may move: the card is put on hold, one
  question row is filed, recorded as the key's (``details.asked_by``, nothing as an agent's), and what the
  person reads opens with the key's name; the bell and Telegram notice goes out as for an agent's question;
- without tasks:write, on a card in Review or Done, one a person stopped or that waits for a person, one
  cancelled, or past the question's bound, it is refused and nothing is asked or changed;
- another workspace's card answers as one that does not exist, and is not changed;
- a key has at most ``OPEN_QUESTIONS_PER_KEY`` questions waiting at once;
- a key without governance:write is refused; an agent's question is unchanged;
- the key reads its own question through the approval reads, and the answer's words once a person gave
  them, never who answered; another key of the workspace does not read it, and nobody's else's question
  is listed to this key.

The notice is recorded at ``NotificationDispatcher.dispatch`` (the bell) and ``channels.sender.send_to_channel``
(the one point a message leaves the install).
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.ask_key_writes import (
    NEEDS_TASKS_WRITE,
    NOT_FOUND,
    OPEN_QUESTIONS_PER_KEY,
    OVER_THE_CAP,
    QUESTION_MAX_CHARS,
    QUESTION_TOO_LONG,
)
from modules.tools.discovery.key_ticket_changes import ACCEPTED, IN_REVIEW, REOPENING, STOPPED, WAITS
from services.ticket_refs import NO_SUCH_NUMBER
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

ASKER = ("mcp:connect", "governance:write", "tasks:write", "approvals:read")
APPROVALS_ONLY = ("mcp:connect", "approvals:read")
NO_TASKS = ("mcp:connect", "governance:write")
READER = ("mcp:connect", "tasks:read")
TABLES = ("tool_execution_logs", "approval_grants", "board_tasks", "agents", "sdk_api_keys")
SAID = "A server key, 'acme backend', asked for this. "
SOMEONE_ELSE = "user_2someone"
ELSEWHERE = 77
# (number, status, who stopped it)
CARDS = ((51, "in_progress", None), (52, "review", None), (53, "done", None), (54, "blocked", None),
         (55, "blocked", SOMEONE_ELSE), (56, "cancelled", None), (57, "assigned", None))
CARD = ("SELECT id, status, blocked_reason FROM board_tasks WHERE workspace_id = CAST(:w AS uuid) "
        "AND workspace_seq = :seq")
QUESTIONS = ("SELECT kind, subject_type, subject_id, status, question_md, asked_by_agent_id, agent_id, details "
             "FROM approval_grants WHERE workspace_id = CAST(:w AS uuid) ORDER BY id")


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _card(s, ws, seq, status, agent, stopped_by):
    ref = {"operator_stop": {"status": status, "reason": "Held", "by": stopped_by}} if stopped_by else None
    return s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, description, status, priority, review_mode, assigned_agent_id, "
        "runtime_ref, workspace_seq, created_by_type, created_by_id) VALUES (CAST(:w AS uuid), :t, 'The brief', "
        ":status, 'medium', 'auto', :a, CAST(:ref AS jsonb), :seq, 'user', 'owner') RETURNING id"),
        {"w": ws, "t": f"Card {seq}", "status": status, "a": agent, "ref": json.dumps(ref) if ref else None,
         "seq": seq}).scalar()


def _seed(new_session, ws, other):
    s = new_session()
    agent = s.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status) "
                           "VALUES ('Recruiter', 'custom', CAST(:w AS uuid), 'active') RETURNING id"), {"w": ws}).scalar()
    for seq, status, stopped_by in CARDS:
        _card(s, ws, seq, status, agent, stopped_by)
    elsewhere = _card(s, other, ELSEWHERE, "in_progress", None, None)
    s.commit()
    s.close()
    return agent, elsewhere


@pytest.fixture
def heard(monkeypatch):
    """The bell notices (``dispatch``'s arguments) and the messages sent out (platform, text)."""
    import channels.sender as sender
    from channels.drivers.base import SendResult
    from core.services.notification_dispatcher import NotificationDispatcher

    state = NS(bells=[], sent=[])

    async def dispatch(self, **kwargs):
        state.bells.append(kwargs)
        return {"dispatched_to": ["in_app"]}

    async def send_to_channel(*, db, workspace_id, platform, text, **_kwargs):
        state.sent.append((platform, text))
        return SendResult(ok=True, latency_ms=1, message_id="m-1", target="chat-1")

    monkeypatch.setattr(NotificationDispatcher, "dispatch", dispatch)
    monkeypatch.setattr(sender, "send_to_channel", send_to_channel)
    no_redis(monkeypatch)
    return state


@pytest.fixture
def board(new_session, monkeypatch, heard):
    ws, other = make_workspace(new_session, "prd299-w3-asks"), make_workspace(new_session, "prd299-w3-asks-other")
    agent, elsewhere = _seed(new_session, ws, other)
    asker = mint_server_key(new_session, ws, ASKER)
    keys = {"no_tasks": mint_server_key(new_session, ws, NO_TASKS)["key"],
            "reader": mint_server_key(new_session, ws, READER)["key"]}
    yield NS(ws=ws, other=other, agent=agent, elsewhere=elsewhere, key=asker["key"], keys=keys,
             principal=f"sdk:{asker['id']}", client=route_client(monkeypatch), heard=heard)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _ask(board, seq, question="Which supplier should we use?", key=None, **extra):
    params = {"subject_type": "board_task", "subject_id": f"#00{seq}", "question": question, **extra}
    return call_tool(board.client, key or board.key, "run_action", {"action": "platform_ask_human", "params": params})


def _read(new_session, sql, **values):
    s = new_session()
    try:
        return [dict(row) for row in s.execute(text(sql), values).mappings().all()]
    finally:
        s.close()


def _questions(new_session, ws):
    return _read(new_session, QUESTIONS, w=ws)


def _the_card(new_session, ws, seq):
    return _read(new_session, CARD, w=ws, seq=seq)[0]


def test_a_keys_question_holds_the_card_and_is_recorded_as_the_keys(board, new_session):
    reply = _ask(board, 51, options=["Acme", "Globex"])
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert answer["parked"] is True and answer["subject_id"] == "#0051"
    card = _the_card(new_session, board.ws, 51)
    [question] = _questions(new_session, board.ws)
    assert (question["kind"], question["subject_type"], question["subject_id"], question["status"]) == (
        "question", "board_task", str(card["id"]), "pending")
    assert question["question_md"] == f"{SAID}Which supplier should we use?"
    assert (question["asked_by_agent_id"], question["agent_id"]) == (None, None)  # nothing is an agent's
    assert question["details"]["asked_by"] == {"kind": "api_key", "key": board.principal, "said": SAID}
    assert card["status"] == "blocked" and card["blocked_reason"].startswith("Awaiting human answer")


def test_the_owner_is_told_as_for_an_agents_question_with_the_keys_name(board):
    _ask(board, 51)
    [bell] = board.heard.bells
    assert (bell["event_type"], bell["title"], bell["agent_id"], bell["agent_name"]) == (
        "question_pending", "A question needs your answer", None, None)
    assert bell["message"] == f"{SAID}Which supplier should we use?"
    [(platform, sent)] = board.heard.sent
    assert platform == "telegram" and f"{SAID}Which supplier should we use?" in sent


def test_a_key_without_tasks_write_is_refused_by_the_scopes_name(board, new_session):
    reply = _ask(board, 51, key=board.keys["no_tasks"])
    assert reply["isError"] is True and NEEDS_TASKS_WRITE in tool_text(reply) and "tasks:write" in NEEDS_TASKS_WRITE
    assert _questions(new_session, board.ws) == [] and _the_card(new_session, board.ws, 51)["status"] == "in_progress"
    assert board.heard.bells == board.heard.sent == []


def test_a_key_without_governance_write_is_refused(board, new_session):
    reply = _ask(board, 51, key=board.keys["reader"])
    assert reply["isError"] is True and SERVER_KEY_REFUSAL in tool_text(reply)
    assert _questions(new_session, board.ws) == []


HELD = [(52, "review", IN_REVIEW), (53, "done", ACCEPTED), (54, "blocked", WAITS), (55, "blocked", STOPPED),
        (56, "cancelled", REOPENING)]


@pytest.mark.parametrize("seq,status,why", HELD)
def test_a_card_the_key_may_not_move_is_never_asked_about(board, new_session, seq, status, why):
    reply = _ask(board, seq)
    assert reply["isError"] is True and why.split("{label}", 1)[1] in tool_text(reply)
    assert _questions(new_session, board.ws) == [] and _the_card(new_session, board.ws, seq)["status"] == status
    assert board.heard.bells == board.heard.sent == []


def test_another_workspaces_card_answers_as_one_that_does_not_exist(board, new_session):
    elsewhere, nowhere = _ask(board, ELSEWHERE), _ask(board, 99)
    assert elsewhere["isError"] is True and NO_SUCH_NUMBER.format(ref=f"#00{ELSEWHERE}") in tool_text(elsewhere)
    assert tool_text(nowhere).replace("#0099", "#0077") == tool_text(elsewhere)
    assert _questions(new_session, board.other) == []
    assert _the_card(new_session, board.other, ELSEWHERE)["status"] == "in_progress"


def test_another_workspaces_card_by_its_id_is_not_found(board, new_session):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.ask_key_writes import key_question_refusal
    from services.ticket_numbers import TicketId

    params = {"subject_type": "board_task", "subject_id": TicketId(board.elsewhere), "question": "Which?"}
    s = new_session()
    try:
        with turn_surface(SERVER_KEY, ASKER, key=board.principal):
            assert key_question_refusal(s, UUID(board.ws), params, board.principal) == NOT_FOUND
    finally:
        s.close()


def test_a_question_past_its_bound_is_refused(board, new_session):
    reply = _ask(board, 51, question="q" * (QUESTION_MAX_CHARS + 1))
    assert reply["isError"] is True and QUESTION_TOO_LONG in tool_text(reply)
    assert f"{QUESTION_MAX_CHARS:,} characters" in QUESTION_TOO_LONG
    assert _questions(new_session, board.ws) == []


def _earlier_questions(new_session, ws, principal):
    """Open questions of the key's, one short of its cap, and three that do not count: one past its expiry,
    one answered, and one of another key's."""
    now = datetime.now(timezone.utc)
    rows = [(principal, "pending", now + timedelta(hours=1))] * (OPEN_QUESTIONS_PER_KEY - 1) + [
        (principal, "pending", now - timedelta(minutes=1)), (principal, "granted", now + timedelta(hours=1)),
        ("sdk:another-key", "pending", now + timedelta(hours=1))]
    s = new_session()
    for key, status, expires in rows:
        s.execute(text("INSERT INTO approval_grants (workspace_id, subject_type, subject_id, status, kind, question_md, "
                       "expires_at, details) VALUES (CAST(:w AS uuid), 'board_task', '1', :st, 'question', 'Earlier?', "
                       ":ex, CAST(:d AS jsonb))"),
                  {"w": ws, "st": status, "ex": expires, "d": json.dumps({"asked_by": {"kind": "api_key", "key": key}})})
    s.commit()
    s.close()
    return len(rows)


def test_a_key_has_at_most_its_cap_of_questions_waiting(board, new_session):
    earlier = _earlier_questions(new_session, board.ws, board.principal)
    assert _ask(board, 51)["isError"] is False
    reply = _ask(board, 57)
    assert reply["isError"] is True and OVER_THE_CAP in tool_text(reply)
    assert len(_questions(new_session, board.ws)) == earlier + 1
    assert _the_card(new_session, board.ws, 57)["status"] == "assigned"


def test_an_agents_question_is_unchanged(board, new_session):
    from modules.tools.discovery.handlers_asks import ask_human

    s = new_session()
    try:
        answer = asyncio.run(ask_human(s, UUID(board.ws), {
            "subject_type": "board_task", "subject_id": "#0057", "question": "Which supplier?",
            "_agent_id": board.agent, "_agent_name": "Recruiter"}))
    finally:
        s.close()
    assert answer["success"] is True and answer["parked"] is True
    [question] = _questions(new_session, board.ws)
    assert (question["question_md"], question["asked_by_agent_id"]) == ("Which supplier?", board.agent)
    assert not (question["details"] or {}).get("asked_by")
    assert board.heard.bells[0]["title"] == "Question from Recruiter"


def _answered(new_session, ws, words):
    """A person answers the workspace's open question, as the answer route records it
    (``answer_pending_grant``: the answer and when, no granted_at)."""
    from core.services.approval_grants import answer_pending_grant

    s = new_session()
    try:
        grant_id = s.execute(text("SELECT id FROM approval_grants WHERE workspace_id = CAST(:w AS uuid) "
                                  "AND kind = 'question'"), {"w": ws}).scalar()
        assert answer_pending_grant(s, grant_id, answer_text=words, answered_by="user:7")
        s.commit()
    finally:
        s.close()


def _approvals(board, key, name, **arguments):
    reply = call_tool(board.client, key, name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def test_a_key_reads_its_own_question_and_then_the_answer_never_who_gave_it(board, new_session):
    assert _ask(board, 51, options=["Acme", "Globex"])["isError"] is False
    [listed] = _approvals(board, board.key, "list_approvals")["approvals"]
    assert (listed["kind"], listed["yours"], listed["status"], listed["action"]) == ("question", True, "pending", None)
    assert listed["asked"]["subject"] == "Which supplier should we use?"  # its own words, less the key's name
    assert (listed["options"], listed["answer"]) == (["Acme", "Globex"], None)
    _answered(new_session, board.ws, "Acme, on the usual terms")
    one = _approvals(board, board.key, "get_approval", approval_id=listed["id"])["approval"]
    assert one["status"] == "approved" and one["answer"]["text"] == "Acme, on the usual terms"
    assert one["answer"]["answered_at"] and set(one["answer"]) == {"text", "answered_at"}
    assert one["decided_at"] == one["answer"]["answered_at"]  # decided when it was answered
    assert "user:7" not in json.dumps(one)  # never who answered
    assert [row["id"] for row in _approvals(board, board.key, "list_approvals", status="approved")["approvals"]] == [
        listed["id"]]


def test_another_key_of_the_workspace_never_reads_this_keys_question(board, new_session):
    assert _ask(board, 51)["isError"] is False
    [mine] = _approvals(board, board.key, "list_approvals", mine=True)["approvals"]
    other = mint_server_key(new_session, board.ws, APPROVALS_ONLY)["key"]
    assert _approvals(board, other, "list_approvals", status="all")["approvals"] == []
    refused = call_tool(board.client, other, "get_approval", {"approval_id": mine["id"]})
    assert refused["isError"] is True and "no approval with that id" in tool_text(refused)


def test_an_agents_question_is_never_listed_to_a_key(board, new_session):
    from modules.tools.discovery.handlers_asks import ask_human

    s = new_session()
    try:
        asked = asyncio.run(ask_human(s, UUID(board.ws), {
            "subject_type": "board_task", "subject_id": "#0057", "question": "Which supplier?",
            "_agent_id": board.agent, "_agent_name": "Recruiter"}))
    finally:
        s.close()
    assert asked["success"] is True
    assert _approvals(board, board.key, "list_approvals", status="all")["approvals"] == []

