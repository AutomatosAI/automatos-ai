"""Approve on a ticket held for approval gives that approval (``api/board_ticket_holds.py``, 18 Dec 2026).

The policy "Ask before a Mission runs, or a ticket an agent or a key filed" parks a ticket blocked on a
pending approval grant whose subject is the ticket. The board's Approve answered 422 ("it is waiting
for something"), so the owner approved the ticket and then granted the same hold again in Governance. Now a person's Approve
gives the hold through the grant route's own path (``api.approval_grants.give_the_approval``):

* a person's Approve grants the ticket's pending approval and re-queues the ticket, audited;
* Auto (an in-process call), the local anonymous operator and every key are refused, nothing given;
* a person who may not decide approvals (a viewer) is refused by the grant route's own rule;
* a question held on the ticket is never approved: 422 that says to answer it;
* another ticket's hold is untouched, and a ticket held by nothing pending keeps its old answer;
* ``POST /approval-grants/{id}/grant`` still grants and re-queues, and still refuses a question.

Against Postgres; each seed commits to a savepoint so a route's own commit or rollback never takes it.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import text

from core.auth import workspace_admin as admin
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.approval_grants import KIND_APPROVAL, KIND_QUESTION, ApprovalGrant

POLICY = "Ask before a Mission runs, or a ticket an agent or a key filed"


class _Req:
    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body


@pytest.fixture
def db_session(test_engine):
    """The suite's session, joined by SAVEPOINT: the routes commit to the last savepoint only."""
    from sqlalchemy.orm import Session

    connection = test_engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    yield session
    session.close()
    transaction.rollback()
    connection.close()


@pytest.fixture
def board(db_session, seed_workspace, monkeypatch):
    """A workspace, its owner signed in with Clerk, and what a grant does beyond its rows, recorded."""
    from api import approval_grants
    from services import board_dispatcher

    ws = uuid.UUID(seed_workspace())
    db_session.commit()
    seen = NS(audits=[], notified=[])
    monkeypatch.setattr(approval_grants, "_audit", lambda db, ctx, action, grant: seen.audits.append((action, grant.id)))
    monkeypatch.setattr(board_dispatcher, "notify_task_available",
                        lambda db, *, workspace_id, task_id: seen.notified.append(task_id))
    owner = _person(db_session, ws)
    db_session.execute(text("UPDATE workspaces SET owner_id = :uid WHERE id = CAST(:ws AS uuid)"),
                       {"uid": owner.pk, "ws": str(ws)})
    agent = db_session.execute(
        text("INSERT INTO agents (name, agent_type, workspace_id, status, configuration) "
             "VALUES ('Field Writer', 'custom', CAST(:w AS uuid), 'active', CAST('{}' AS json)) RETURNING id"),
        {"w": str(ws)}).scalar()
    db_session.commit()
    return NS(db=db_session, ws=ws, owner=owner, seen=seen, agent=agent)


def _person(db, workspace_id, role=None) -> NS:
    """A users row with a Clerk id; a ``role`` member of ``workspace_id`` when a role is given."""
    tag = uuid.uuid4().hex[:12]
    email, clerk_id = f"held-approve-{tag}@t.test", f"user_held_approve_{tag}"
    pk = db.execute(
        text("INSERT INTO users (username, email, is_active, clerk_user_id) VALUES (:u, :e, true, :c) RETURNING id"),
        {"u": f"held-approve-{tag}", "e": email, "c": clerk_id}).scalar()
    if role:
        db.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                        "VALUES (CAST(:ws AS uuid), :uid, :role, true)"),
                   {"ws": str(workspace_id), "uid": pk, "role": role})
    db.commit()
    return NS(pk=pk, email=email, clerk_id=clerk_id)


def _clerk(board, person=None) -> RequestContext:
    person = person or board.owner
    user = UserContext(id=person.clerk_id, email=person.email, system_role="user", clerk_user_id=person.clerk_id)
    return RequestContext(workspace_id=board.ws, user=user, auth_type="clerk")


def _held(board, kind=KIND_APPROVAL, *, agent=True):
    """A ticket the policy parked (its agent on it unless ``agent`` is False), and the pending grant
    (of ``kind``) that holds it."""
    from core.models.core import BoardTask

    task = BoardTask(workspace_id=board.ws, title="Weekly field note draft", priority="medium", source_type="user",
                     status="blocked", review_mode="auto", runtime_ref={}, planning_data={},
                     assigned_agent_id=board.agent if agent else None)
    board.db.add(task)
    board.db.flush()
    asks = kind == KIND_QUESTION
    grant = ApprovalGrant(workspace_id=board.ws, kind=kind, status="pending", subject_type="board_task",
                          subject_id=str(task.id), reason=None if asks else POLICY,
                          question_md="Which café goes first?" if asks else None)
    board.db.add(grant)
    board.db.flush()
    task.blocked_reason = _held_by(grant)
    board.db.commit()
    return task, grant


def _held_by(grant) -> str:
    return f"Awaiting human approval (grant #{grant.id}): {POLICY}"


def _approve(board, task, ctx, body=None):
    from api.board_tasks import approve_task

    return asyncio.run(approve_task(task.id, _Req(body or {}), ctx=ctx, db=board.db))


def _state(board, task, grant):
    from core.models.core import BoardTask

    board.db.expire_all()
    row = board.db.get(BoardTask, task.id)
    return row.status, row.blocked_reason, board.db.get(ApprovalGrant, grant.id).status


def test_a_persons_approve_grants_the_hold_and_the_ticket_runs(board):
    task, grant = _held(board)

    answer = _approve(board, task, _clerk(board))

    assert answer["applied"] is True and answer["granted"] == [grant.id]      # was: 422 "waiting for something"
    assert answer["status"] == "assigned"
    assert answer["message"].endswith(f"is approved (grant #{grant.id}) and runs now.")
    assert _state(board, task, grant) == ("assigned", None, "granted")
    assert board.seen.notified == [task.id]
    assert board.seen.audits == [("approval_grant:granted", grant.id)]


def test_approves_note_is_kept_on_the_ticket(board):
    from core.models.core import BoardTask

    task, grant = _held(board)

    _approve(board, task, _clerk(board), {"note": "Keep it under 300 words."})

    board.db.expire_all()
    notes = [n["note"] for n in (board.db.get(BoardTask, task.id).runtime_ref or {}).get("session_notes") or []]
    assert notes == ["Approved: Keep it under 300 words."]                     # the note was dropped
    assert _state(board, task, grant)[2] == "granted"


def test_a_ticket_with_no_agent_is_approved_but_not_said_to_run(board):
    task, grant = _held(board, agent=False)

    answer = _approve(board, task, _clerk(board))

    assert _state(board, task, grant)[2] == "granted"
    assert answer["message"].endswith(f"is approved (grant #{grant.id}), but no agent is on it: assign one and it runs.")


@pytest.mark.parametrize("caller", [
    lambda ws: NS(workspace_id=ws, user_id="2"),                                       # Auto, in process
    lambda ws: NS(workspace_id=ws, user_id="2", auth_type="anonymous", user=NS(id="2")),  # local, no credential
    lambda ws: NS(workspace_id=ws, user_id=None, auth_type="api_key", user=NS(id="api_key")),
    lambda ws: NS(workspace_id=ws, user_id=None, auth_type="sdk_key", user=NS(id="sdk_key")),
], ids=["auto-in-process", "anonymous-operator", "api-key", "sdk-key"])
def test_no_caller_but_a_person_gives_the_hold(board, caller):
    task, grant = _held(board)

    with pytest.raises(HTTPException) as refused:
        _approve(board, task, caller(board.ws))

    assert refused.value.status_code == 403
    assert "Only a person can give it" in refused.value.detail and f"grant #{grant.id}" in refused.value.detail
    assert _state(board, task, grant) == ("blocked", _held_by(grant), "pending")
    assert (board.seen.notified, board.seen.audits) == ([], [])


def test_a_person_who_may_not_decide_approvals_is_refused_by_the_grant_routes_rule(board):
    task, grant = _held(board)
    viewer = _person(board.db, board.ws, "viewer")

    with pytest.raises(HTTPException) as refused:
        _approve(board, task, _clerk(board, viewer))

    assert (refused.value.status_code, refused.value.detail) == (403, admin.ANSWERER_ONLY)
    assert _state(board, task, grant)[2] == "pending" and board.seen.notified == []


def test_a_question_holding_the_ticket_is_not_approved(board):
    task, question = _held(board, KIND_QUESTION)

    with pytest.raises(HTTPException) as refused:
        _approve(board, task, _clerk(board))

    assert refused.value.status_code == 422
    assert f"waiting on a question (grant #{question.id}): answer it in Questions" in refused.value.detail
    assert _state(board, task, question) == ("blocked", _held_by(question), "pending")
    assert board.seen.notified == []


def test_another_tickets_hold_is_untouched(board):
    task, grant = _held(board)
    other, others_grant = _held(board)

    _approve(board, task, _clerk(board))

    assert _state(board, task, grant)[2] == "granted"
    assert _state(board, other, others_grant) == ("blocked", _held_by(others_grant), "pending")
    assert board.seen.notified == [task.id]


def test_a_ticket_blocked_on_nothing_pending_keeps_its_answer(board):
    from core.models.core import BoardTask

    task = BoardTask(workspace_id=board.ws, title="Waits on a host", priority="medium", source_type="user",
                     status="blocked", review_mode="auto", runtime_ref={}, planning_data={},
                     blocked_reason="Waiting for a Claude Code host")
    board.db.add(task)
    board.db.commit()

    with pytest.raises(HTTPException) as refused:
        _approve(board, task, _clerk(board))

    assert refused.value.status_code == 422 and "is blocked: it is waiting for something" in refused.value.detail


def _client(board, ctx) -> TestClient:
    from api import approval_grants

    app = FastAPI()
    app.include_router(approval_grants.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: board.db
    return TestClient(app)


def test_the_grant_route_still_grants_and_requeues_the_ticket(board):
    task, grant = _held(board)

    response = _client(board, _clerk(board)).post(f"/api/v1/approval-grants/{grant.id}/grant")

    assert response.status_code == 200, response.text
    assert response.json()["grant"]["status"] == "granted"
    assert _state(board, task, grant) == ("assigned", None, "granted")
    assert board.seen.notified == [task.id] and board.seen.audits == [("approval_grant:granted", grant.id)]


def test_the_grant_route_still_refuses_a_question(board):
    task, question = _held(board, KIND_QUESTION)

    response = _client(board, _clerk(board)).post(f"/api/v1/approval-grants/{question.id}/grant")

    assert response.status_code == 422 and "is a question, not an approval" in response.json()["detail"]
    assert _state(board, task, question)[2] == "pending"
