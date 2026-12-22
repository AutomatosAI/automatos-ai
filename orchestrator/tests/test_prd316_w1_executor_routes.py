"""PRD-316 Wave 1 (§11): what the Executor may send, and what its key reaches, against Postgres.

* A draft that is unreadable, or is not what was asked for, ends the change with the reason and raises no card. A
  document already kept is accepted again; another one is not.
* An Executor reaches only the changes asked of it, in its own workspace. It reports only on a signed change, under
  that change's own approval, and an old or repeated report changes nothing.
* The four routes take a server key that holds ``changes:execute`` and nothing else (real keys, the real gate).
"""
# ruff: noqa: F811 -- the fixtures are imported, then named as arguments
from __future__ import annotations

import json

import pytest

from services.changes.executor_calls import ALREADY_DRAFTED, NOT_SIGNED, WRONG_APPROVAL
from services.changes.records import NO_SUCH_CHANGE
from tests.helpers_prd299 import drop_workspace, make_workspace, mint_server_key
from tests.helpers_prd316 import CHANGES, EXECUTOR, board, db_session, draft_of, hello_of, template  # noqa: F401

EXECUTES, ANOTHER_SCOPE = "changes:execute", "tasks:write"
JSON_BODY = {"content-type": "application/json"}  # as the Executor sends it


# ── the hello and the work ────────────────────────────────────────────────────


def test_an_executor_is_asked_for_its_hello_when_core_has_not_got_that_one(board):
    asks = board.client()
    params = {"executor_id": EXECUTOR, "hello": "sha256:other"}
    assert asks.get(f"{CHANGES}/work", params=params).json() == {"hello_wanted": True, "requests": [], "approved": []}
    board.introduce()
    board.ask(board.editor)
    assert asks.get(f"{CHANGES}/work", params=params).json()["hello_wanted"] is True
    assert len(board.work()["requests"]) == 1


def test_a_paused_executor_is_given_nothing_to_do(board):
    board.introduce()
    board.ask(board.editor)
    board.introduce(paused=True)
    assert board.work() == {"hello_wanted": False, "requests": [], "approved": []}


def test_a_hello_with_anything_the_contract_does_not_name_is_refused(board):
    says = board.client()
    for wrong in ({"patch": "x"}, {"executor_id": ""}, {"templates": [{**template(), "query": "up"}]}, {"paused": 0.5}):
        assert says.post(f"{CHANGES}/hello", json={**hello_of(), **wrong}).status_code == 422
    assert "change:executor_hello" not in board.audited()


def test_the_request_is_exactly_what_was_asked(board):
    board.introduce()
    change_id = board.ask(board.editor)
    [request] = board.work()["requests"]
    assert request.pop("change_id") == change_id and request.pop("ticket")
    wanted = {k: v for k, v in board.wanted().items() if k != "task_id"}
    assert request == {**wanted, "option": "A", "proposed_by": f"user:{board.editor.pk}"}


# ── drafts ────────────────────────────────────────────────────────────────────


def _waiting(board) -> tuple:
    board.introduce()
    change_id = board.ask(board.editor)
    return change_id, board.work()["requests"][0]


def _send(board, change_id, **body):
    return board.client().post(f"{CHANGES}/{change_id}/draft", json={"executor_id": EXECUTOR, **body})


def test_the_executor_says_why_it_will_not_draft_and_no_card_is_raised(board):
    change_id, _ = _waiting(board)
    refused = {"code": "path_not_allowed", "detail": "deploy/api.yaml is outside this template."}
    assert _send(board, change_id, refused=refused).json() == {"state": "refused"}
    assert _send(board, change_id, refused=refused).json() == {"state": "refused"}
    seen = board.read(board.editor, change_id)
    assert (seen["outcome"], seen["approval_grant_id"], board.told) == (refused, None, [])
    assert board.work()["requests"] == []


@pytest.mark.parametrize("field, value", [
    ("template", "restart-service"), ("params", {"replicas": 20, "service": "payments-api", "tag": "v1.2"}),
    ("proposed_by", "user:1"), ("blast_radius", "None."), ("ticket", "#9999"),
])
def test_a_draft_of_something_else_ends_the_change(board, field, value):
    change_id, asked = _waiting(board)
    assert _send(board, change_id, document=draft_of(asked, **{field: value})).json() == {"state": "refused"}
    row = board.row(change_id)
    assert (row.outcome_code, row.approval_grant_id, row.document) == ("invalid_proposal", None, None)
    assert f"a different {field}" in row.outcome_detail and board.told == []


@pytest.mark.parametrize("text", ["", "{}", "not json", '{"a": 1.5}'])
def test_a_draft_that_cannot_be_read_ends_the_change(board, text):
    change_id, _ = _waiting(board)
    assert _send(board, change_id, document=text).json() == {"state": "refused"}
    assert board.row(change_id).outcome_code == "invalid_proposal"


def test_the_same_document_again_is_accepted_and_another_is_not(board):
    change_id, asked = _waiting(board)
    first = draft_of(asked)
    assert _send(board, change_id, document=first).json() == {"state": "drafted"}
    assert _send(board, change_id, document=first).json() == {"state": "drafted"}
    again = _send(board, change_id, document=draft_of(asked, risk="medium"))
    assert (again.status_code, again.json()["detail"]) == (409, ALREADY_DRAFTED)
    assert _send(board, change_id, refused={"code": "x", "detail": "y"}).status_code == 409
    assert board.row(change_id).risk == "low"


def test_a_draft_is_a_document_or_a_refusal_and_never_both(board):
    change_id, asked = _waiting(board)
    both = {"document": draft_of(asked), "refused": {"code": "x", "detail": "y"}}
    for body in ({}, both, {"document": draft_of(asked), "approved": True}):
        assert _send(board, change_id, **body).status_code == 422
    assert board.row(change_id).state == "requested"


# ── whose change, and reports ─────────────────────────────────────────────────


def test_another_executor_and_another_workspace_reach_nothing(board):
    change_id, asked = _waiting(board)
    body = {"executor_id": "staging", "document": draft_of(asked)}
    answer = board.client().post(f"{CHANGES}/{change_id}/draft", json=body)
    assert (answer.status_code, answer.json()["detail"]) == (404, NO_SUCH_CHANGE)
    theirs = board.client(workspace_id=board._workspace())
    assert theirs.post(f"{CHANGES}/{change_id}/draft", json={**body, "executor_id": EXECUTOR}).status_code == 404
    assert theirs.get(f"{CHANGES}/work", params={"executor_id": EXECUTOR, "hello": board.hello}).json()["requests"] == []
    assert board.client().post(f"{CHANGES}/not-an-id/draft", json=body).status_code == 404


def test_a_report_needs_a_signed_change_and_its_own_approval(board):
    change_id = board.drafted(board.editor, board.owner)
    early = board.report(change_id, "applied")
    assert (early.status_code, early.json()["detail"]) == (409, NOT_SIGNED)
    board.sign(board.owner, change_id)
    wrong = board.report(change_id, "applied", grant_id="chg-another")
    assert (wrong.status_code, wrong.json()["detail"]) == (409, WRONG_APPROVAL)
    assert board.report(change_id, "signed").status_code == 422
    assert board.report(change_id, "done").status_code == 422
    assert board.row(change_id).state == "signed"


def test_an_old_or_repeated_report_changes_nothing(board):
    change_id = board.drafted(board.editor, board.owner)
    board.sign(board.owner, change_id)
    board.report(change_id, "applied")
    steps = len(board.row(change_id).history)
    for late in ("applying", "applied"):
        assert board.report(change_id, late).json() == {"state": "applied"}
    assert len(board.row(change_id).history) == steps


def test_the_executor_can_refuse_what_was_signed(board):
    change_id = board.drafted(board.editor, board.owner)
    board.sign(board.owner, change_id)
    board.report(change_id, "refused", code="base_moved", detail="The file changed since this was written.")
    assert board.read(board.owner, change_id)["outcome"]["code"] == "base_moved"
    assert board.work()["approved"] == []


# ── the key ───────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def test_only_a_server_key_that_may_execute_changes_reaches_the_four_routes(new_session):
    """Real keys through the real gate, on committed rows: the route reads the key on a session of its own."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from api import changes_executor

    app = FastAPI()
    app.include_router(changes_executor.router)
    client, ws = TestClient(app), make_workspace(new_session, "prd316-executor")
    try:
        good = mint_server_key(new_session, ws, [EXECUTES])["key"]
        others = (None, "ak_srv_nobody", mint_server_key(new_session, ws, [ANOTHER_SCOPE])["key"])
        body, change = json.dumps(hello_of()), f"{CHANGES}/00000000-0000-4000-8000-000000000001"
        calls = (("GET", f"{CHANGES}/work?executor_id={EXECUTOR}"), ("POST", f"{CHANGES}/hello"),
                 ("POST", f"{change}/draft"), ("POST", f"{change}/report"))
        for method, path in calls:
            for key in others:
                headers = {**JSON_BODY, "authorization": f"Bearer {key}"} if key else JSON_BODY
                assert client.request(method, path, content=body, headers=headers).status_code in (401, 403), (path, key)
        ours = {**JSON_BODY, "authorization": f"Bearer {good}"}
        said = client.post(f"{CHANGES}/hello", content=body, headers=ours)
        assert said.status_code == 200, said.text
        asks = client.get(f"{CHANGES}/work", params={"executor_id": EXECUTOR, "hello": said.json()["hello"]}, headers=ours)
        assert asks.json() == {"hello_wanted": False, "requests": [], "approved": []}
    finally:
        drop_workspace(new_session, ws, ("audit_logs", "change_executors", "sdk_api_keys"))
