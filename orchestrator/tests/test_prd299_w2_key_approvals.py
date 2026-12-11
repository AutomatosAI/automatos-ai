"""PRD-299 US-202 (section 5.5): a server key's call that needs a person waits for one.

Through POST /api/v1/mcp with real keys, and the approval route's own function for the person's yes:

- a delete called by a key holding documents:write does not run: the document is still there, the answer is
  not an error and names a pending approval, and one pending grant names the key; the same in a workspace
  dialled to full autonomy;
- the same call again is the same approval; a key's 21st distinct pending ask is refused and makes none,
  and one key's asks are counted one at a time;
- a write on WAITS_FOR_A_PERSON (platform_schedule_playbook) waits the same way, and on an agent's lane it
  is not changed: no card, and the dial still skips a delete's card there;
- granted, the delete runs once, as the key (the tool log's source and key), the outcome is on the grant,
  and a second resume runs nothing;
- granted after the key was revoked, after it lost documents:write or with the MCP route switched off,
  nothing runs and the outcome says why; an approved call that does not succeed keeps none of its work;
- deciding a key's card stores no memory in the owner's name;
- a person's yes to the same call does not open the key's, and one key's approval does not open another's;
- a widget key's turn is unchanged.

The reads of approvals are in tests/test_prd299_w2_key_approval_reads.py. Stood in for: the vector store a
document's delete cleans (no S3 in CI), the approval notice's dispatch, the memory of a click and the audit
row (each its own store, not the code under test).
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
from fastapi import HTTPException
from sqlalchemy import text

from modules.tools.execution.key_asks import CAP_UNREAD, MAX_PENDING_ASKS_PER_KEY, OVER_THE_CAP
from services.mcp_server.approvals import DID_NOT_RUN, KEY_OFF, NOT_OPENED, ROUTE_OFF, WAITING
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text

WRITER = ("mcp:connect", "documents:write")
PLAYBOOKS = ("mcp:connect", "playbooks:write")
DELETE, SCHEDULE = "platform_delete_document", "platform_schedule_playbook"
TABLES = ("approval_grants", "tool_execution_logs", "documents", "workflow_recipes", "board_tasks", "sdk_api_keys")
CONSUMED = "system:consumed"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


class _NoVectors:
    """The vector store a document's delete cleans, stood in for: CI has no S3."""

    def delete_documents(self, document_id):
        return 0


@pytest.fixture
def shop(new_session, monkeypatch):
    import api.approval_grants as ag

    notices = []
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending",
                        lambda grant, ws: notices.append(grant.reason))
    monkeypatch.setattr("modules.search.vector_store.backends.s3_vectors_backend.S3VectorsBackend", _NoVectors)
    monkeypatch.setattr("services.click_memory.remember_the_click", AsyncMock(return_value=None))
    monkeypatch.setattr(ag, "_audit", lambda *a, **k: None)
    logged = []
    monkeypatch.setattr("modules.tools.execution.unified_executor.fire_telemetry", lambda **kw: logged.append(kw))
    ws = make_workspace(new_session, "prd299-key-approvals")
    yield NS(ws=ws, client=route_client(monkeypatch), new_session=new_session, notices=notices, logged=logged)
    drop_workspace(new_session, ws, TABLES)


def _document(shop, filename="plan.csv"):
    from core.models import Document

    s = shop.new_session()
    doc = Document(workspace_id=UUID(shop.ws), filename=filename, original_filename=filename, status="completed",
                   is_shared=True, team_access=[])
    s.add(doc)
    s.commit()
    s.close()
    return doc.id


def _playbook(shop):
    from core.models.core import WorkflowTemplate

    s = shop.new_session()
    playbook = WorkflowTemplate(template_id=f"prd299-{uuid.uuid4().hex[:10]}", name="Weekly offers", description="d",
                                workspace_id=UUID(shop.ws), template_definition={"steps": []}, tags=[],
                                created_by="prd299", steps=[])
    s.add(playbook)
    s.commit()
    s.close()
    return playbook.id


def _key(shop, scopes=WRITER):
    key = mint_server_key(shop.new_session, shop.ws, scopes)
    return NS(token=key["key"], principal=f"sdk:{key['id']}", id=key["id"])


def _ask(shop, key, document_id, action=DELETE, params=None):
    return call_tool(shop.client, key.token, "run_action",
                     {"action": action, "params": params or {"document_id": document_id}})


def _waits(reply, action=DELETE):
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert set(answer) == {"waiting_on_a_person", "approval_id", "status", "action", "message"}
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"], answer["message"]) == (
        True, "pending", action, WAITING)
    return answer["approval_id"]


def _scalar(shop, sql, **params):
    s = shop.new_session()
    try:
        return s.execute(text(sql), {"w": shop.ws, **params}).scalar()
    finally:
        s.close()


def _documents(shop):
    return _scalar(shop, "SELECT count(*) FROM documents WHERE workspace_id = CAST(:w AS uuid)")


def _grant(shop, grant_id):
    from core.models.approval_grants import ApprovalGrant

    s = shop.new_session()
    try:
        return s.get(ApprovalGrant, grant_id)
    finally:
        s.close()


def _grants(shop):
    return _scalar(shop, "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)")


def _grant_it(shop, grant_id):
    import api.approval_grants as ag

    ctx = NS(workspace_id=UUID(shop.ws), user=NS(id=7, clerk_user_id=None, email="owner@shop.test"))
    s = shop.new_session()
    try:
        return asyncio.run(ag.grant_approval(grant_id, ctx=ctx, db=s))
    finally:
        s.close()


# ── the ask ─────────────────────────────────────────────────────────────────

def test_a_keys_delete_does_not_run_and_waits_on_a_named_approval(shop):
    key, doc = _key(shop), _document(shop)
    approval_id = _waits(_ask(shop, key, doc))
    assert _documents(shop) == 1 and _grants(shop) == 1
    grant = _grant(shop, approval_id)
    assert (grant.status, grant.tool_name, grant.subject_type) == ("pending", DELETE, "tool_call")
    assert grant.details["asked_by"]["kind"] == "api_key" and grant.details["asked_by"]["key"] == key.principal
    assert grant.details["lane"] == "api_key" and grant.details["params"] == {"document_id": doc}
    assert grant.reason.startswith("A server key, 'acme backend', asked for this. Confirmation required")
    assert shop.notices == [grant.reason]  # the person who decides is told which key asked


def test_a_workspace_on_full_autonomy_still_waits_for_a_person(shop):
    s = shop.new_session()
    s.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
              {"s": '{"autonomy": {"level": "full"}}', "w": shop.ws})
    s.commit()
    s.close()
    key, doc = _key(shop), _document(shop)
    _waits(_ask(shop, key, doc))
    assert _documents(shop) == 1 and _grants(shop) == 1


def test_the_same_call_again_is_the_same_approval(shop):
    key, doc = _key(shop), _document(shop)
    assert _waits(_ask(shop, key, doc)) == _waits(_ask(shop, key, doc))
    assert _grants(shop) == 1


def _seed_pending(shop, key, count):
    from datetime import datetime, timedelta, timezone

    from core.models.approval_grants import ApprovalGrant

    s = shop.new_session()
    later = datetime.now(timezone.utc) + timedelta(hours=1)
    s.add_all([ApprovalGrant(workspace_id=UUID(shop.ws), subject_type="tool_call", subject_id=f"{DELETE}:seed{n}",
                             tool_name=DELETE, status="pending", expires_at=later,
                             details={"asked_by": {"kind": "api_key", "key": key.principal}})
               for n in range(count)])
    s.commit()
    s.close()


def test_a_keys_asks_are_capped_and_the_next_new_one_makes_no_grant(shop):
    key, first, second = _key(shop), _document(shop), _document(shop, "other.csv")
    approval_id = _waits(_ask(shop, key, first))
    _seed_pending(shop, key, MAX_PENDING_ASKS_PER_KEY - 1)
    refused = _ask(shop, key, second)
    assert (refused["isError"], tool_text(refused)) == (True, OVER_THE_CAP)
    assert _grants(shop) == MAX_PENDING_ASKS_PER_KEY
    assert _waits(_ask(shop, key, first)) == approval_id  # asking again for what waits is that same ask
    other = _key(shop)  # the cap is each key's own
    _waits(_ask(shop, other, second))
    assert _documents(shop) == 2


def test_one_keys_asks_are_counted_one_at_a_time(shop):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.execution import key_asks

    key, other, params = _key(shop), _key(shop), {"document_id": 1}
    first, second = shop.new_session(), shop.new_session()

    def asks(session, asker):
        with turn_surface(SERVER_KEY, WRITER, key=asker.principal):
            return key_asks.refused_over_the_cap(session, shop.ws, DELETE, params)

    try:
        assert asks(first, key) is None  # the key's first call is counting, its transaction still open
        assert asks(second, key) == {"success": False, "error": CAP_UNREAD, "action": DELETE}
        second.rollback()
        assert asks(second, other) is None  # another key's asks are its own
        second.rollback()
        first.rollback()
        assert asks(second, key) is None  # the first call ended, so the next one is counted
    finally:
        first.close()
        second.close()


def test_a_write_that_waits_for_a_person_waits_the_same_way(shop):
    key, playbook = _key(shop, PLAYBOOKS), _playbook(shop)
    params = {"playbook_id": playbook, "cron_expression": "0 9 * * 1", "timezone": "Europe/Lisbon"}
    approval_id = _waits(_ask(shop, key, None, SCHEDULE, params), SCHEDULE)
    assert _grant(shop, approval_id).details["asked_by"]["key"] == key.principal
    assert _scalar(shop, "SELECT schedule_config FROM workflow_recipes WHERE id = :p", p=playbook) is None


def _clear(shop, action, params, context=None):
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    s = shop.new_session()
    try:
        return PlatformActionExecutor(s, UUID(shop.ws)).clear(action, params, context)
    finally:
        s.rollback()
        s.close()


def test_on_an_agents_lane_the_same_actions_are_as_they_were(shop):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.platform_executor import Cleared

    playbook, doc = _playbook(shop), _document(shop)
    timer = {"playbook_id": playbook, "cron_expression": "0 9 * * 1"}
    assert isinstance(_clear(shop, SCHEDULE, timer, {"mission_id": "m-1"}), Cleared)  # no card on an agent's lane
    with turn_surface(SERVER_KEY, PLAYBOOKS, key="sdk:test"):
        assert _clear(shop, SCHEDULE, timer)["requires_confirmation"] is True
    assert _clear(shop, DELETE, {"document_id": doc}, {"mission_id": "m-1"})["requires_confirmation"] is True
    s = shop.new_session()
    s.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
              {"s": '{"autonomy": {"level": "full"}}', "w": shop.ws})
    s.commit()
    s.close()
    skipped = _clear(shop, DELETE, {"document_id": doc}, {"mission_id": "m-1"})
    assert isinstance(skipped, Cleared) and skipped.full_autonomy is True  # the dial still skips an agent's card


# ── the yes ─────────────────────────────────────────────────────────────────

def test_granted_the_delete_runs_once_as_the_key_and_the_outcome_is_on_the_grant(shop):
    import api.approval_grants as ag

    key, doc = _key(shop), _document(shop)
    approval_id = _waits(_ask(shop, key, doc))
    shop.logged.clear()
    _grant_it(shop, approval_id)
    assert _documents(shop) == 0
    grant = _grant(shop, approval_id)
    assert (grant.status, grant.revoked_by) == ("revoked", CONSUMED)  # one yes, one run
    assert grant.details["executed_result"]["success"] is True
    [run] = shop.logged
    assert run["tool_name"] == "platform_execute" and run["agent_id"] == 0
    assert run["caller_context"]["telemetry_source"] == "server_key"
    assert (run["caller_context"]["server_key"], run["caller_context"]["server_key_action"]) == (key.principal, DELETE)

    with pytest.raises(HTTPException):
        _grant_it(shop, approval_id)  # a second click is refused
    s = shop.new_session()
    asyncio.run(ag._resume_tool_call(s, s.get(type(grant), approval_id)))  # a second resume runs nothing
    s.commit()
    s.close()
    assert len(shop.logged) == 1 and _grants(shop) == 1
    assert _grant(shop, approval_id).details["executed_result"]["success"] is True


def test_granted_after_the_key_was_revoked_nothing_runs_and_the_outcome_says_why(shop):
    key, doc = _key(shop), _document(shop)
    approval_id = _waits(_ask(shop, key, doc))
    s = shop.new_session()
    s.execute(text("UPDATE sdk_api_keys SET is_active = false WHERE id = CAST(:k AS uuid)"), {"k": key.id})
    s.commit()
    s.close()
    shop.logged.clear()
    _grant_it(shop, approval_id)
    assert _documents(shop) == 1 and shop.logged == []
    result = _grant(shop, approval_id).details["executed_result"]
    assert (result["success"], result["error"]) == (False, KEY_OFF)


def test_granted_after_the_key_lost_its_write_scope_nothing_runs(shop):
    key, doc = _key(shop), _document(shop)
    approval_id = _waits(_ask(shop, key, doc))
    s = shop.new_session()
    s.execute(text("UPDATE sdk_api_keys SET permissions = ARRAY['mcp:connect', 'documents:read'] "
                   "WHERE id = CAST(:k AS uuid)"), {"k": key.id})
    s.commit()
    s.close()
    _grant_it(shop, approval_id)
    assert _documents(shop) == 1
    result = _grant(shop, approval_id).details["executed_result"]
    assert (result["success"], result["error"]) == (False, NOT_OPENED.format(action=DELETE))


def test_granted_with_the_mcp_route_switched_off_nothing_runs(shop, monkeypatch):
    from config import config

    key, doc = _key(shop), _document(shop)
    approval_id = _waits(_ask(shop, key, doc))
    monkeypatch.setattr(config, "MCP_SERVER_ENABLED", False)
    shop.logged.clear()
    _grant_it(shop, approval_id)
    assert _documents(shop) == 1 and shop.logged == []
    result = _grant(shop, approval_id).details["executed_result"]
    assert (result["success"], result["error"]) == (False, ROUTE_OFF)


@pytest.mark.parametrize("ends", ["answers a failure", "raises"])
def test_an_approved_call_that_does_not_succeed_keeps_none_of_its_work(shop, monkeypatch, ends):
    from core.models import Document

    async def half_done(db, grant_id, caller, action, params):
        db.add(Document(workspace_id=UUID(shop.ws), filename="half.csv", original_filename="half.csv",
                        status="completed", is_shared=True, team_access=[]))
        db.flush()
        if ends == "raises":
            raise RuntimeError("it broke half way")
        return {"success": False, "error": "It stopped half way."}

    key, doc = _key(shop), _document(shop)
    approval_id = _waits(_ask(shop, key, doc))
    monkeypatch.setattr("services.mcp_server.runner.resume_for_key", half_done)
    _grant_it(shop, approval_id)
    assert _documents(shop) == 1  # the row the call made before it stopped is not kept
    result = _grant(shop, approval_id).details["executed_result"]
    assert result["success"] is False
    assert result["error"] == (DID_NOT_RUN if ends == "raises" else "It stopped half way.")


def test_deciding_a_keys_card_stores_no_memory_in_the_owners_name(shop):
    from modules.tools.execution.tool_grants import issue_tool_grant
    from services.click_memory import _a_calls_card

    key, doc = _key(shop), _document(shop)
    approval_id = _waits(_ask(shop, key, doc))
    s = shop.new_session()
    try:
        persons = issue_tool_grant(s, shop.ws, action=DELETE, params={"document_id": doc},
                                   permission_level="destructive", description="Delete a document",
                                   caller_context={"conversation_id": str(uuid.uuid4()), "turn_id": "t-1",
                                                   "driving_user_id": 7})
        s.commit()
        assert _a_calls_card(s, UUID(shop.ws), approval_id) is None  # the card's words are a key's
        assert _a_calls_card(s, UUID(shop.ws), persons.id).id == persons.id  # a person's card is remembered
    finally:
        s.close()


def test_a_persons_yes_to_the_same_call_does_not_open_the_keys(shop):
    from core.services.approval_grants import grant_grant
    from modules.tools.execution.tool_grants import issue_tool_grant

    key, doc = _key(shop), _document(shop)
    s = shop.new_session()
    persons = issue_tool_grant(s, shop.ws, action=DELETE, params={"document_id": doc}, permission_level="destructive",
                               description="Delete a document",
                               caller_context={"conversation_id": str(uuid.uuid4()), "turn_id": "t-1",
                                               "driving_user_id": 7})
    grant_grant(persons, granted_by="user:7")
    s.commit()
    s.close()
    approval_id = _waits(_ask(shop, key, doc))
    assert approval_id != persons.id and _documents(shop) == 1
    assert _grant(shop, approval_id).subject_id != persons.subject_id
    assert _grant(shop, persons.id).status == "granted"  # the person's yes is theirs, unused


def test_one_keys_approval_does_not_open_another_keys_call(shop):
    first, second, doc = _key(shop), _key(shop), _document(shop)
    firsts, seconds = _waits(_ask(shop, first, doc)), _waits(_ask(shop, second, doc))
    assert firsts != seconds and _grants(shop) == 2
    shop.logged.clear()
    _grant_it(shop, seconds)
    assert _documents(shop) == 0
    assert [run["caller_context"]["server_key"] for run in shop.logged] == [second.principal]
    assert _grant(shop, firsts).status == "pending"


def test_a_widget_keys_turn_is_unchanged():
    from core.security.surface import WIDGET, turn_surface
    from modules.tools.discovery import get_action_registry
    from modules.tools.execution import key_asks
    from modules.tools.execution.tool_grants import _lane_for, tool_call_subject_id

    ws, params = uuid.uuid4(), {"document_id": 5}
    outside = tool_call_subject_id(ws, DELETE, params)
    with turn_surface(WIDGET, ("chat",), key="sdk:widget"):
        assert tool_call_subject_id(ws, DELETE, params) == outside
        assert key_asks.asking_key() is None and key_asks.opens_on_this_call(None, ws, DELETE, params, None)
        assert not key_asks.a_key_must_ask(get_action_registry().get(SCHEDULE))
        assert _lane_for({}) == "agent" and key_asks.refused_over_the_cap(None, ws, DELETE, params) is None
