"""PRD-299 US-202: a server key holding approvals:read reads its workspace's approvals, and decides none.

Through POST /api/v1/mcp with real keys (services/mcp_server/approval_reads.py):

- list_approvals and get_approval are listed only to a key holding approvals:read, and refused to any other
  in the executor's words; no tool of the route decides an approval, whatever the key's scopes;
- a key reads each approval's id, action, level, status, the kind of its asker, whether it asked it, and
  the times; nothing names a person or who decided;
- the words of what was asked, and the outcome, only for an approval the key asked: no read scope opens
  another caller's words, which can name a record the key may not read;
- another workspace's approval is never listed, and it, a question and an id nobody has read as not found;
- a room's card is shown as the room shows it to anyone but its asker.

The approvals are seeded as the gate writes them (tests/test_prd299_w2_key_approvals.py raises real ones).
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from core.auth.scopes import VALID_PERMISSIONS
from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from services.mcp_server.approval_reads import NOT_FOUND
from tests.helpers_prd299 import call_tool, drop_workspace, list_tools, make_workspace, mint_server_key, \
    route_client, tool_json, tool_text

READER = ("mcp:connect", "approvals:read")
CATEGORY_READER = ("mcp:connect", "approvals:read", "documents:read")
ASKER = ("mcp:connect", "approvals:read", "documents:write")
WRITER_ONLY = ("mcp:connect", "documents:write")
DELETE = "platform_delete_document"
SAID = "A server key, 'acme backend', asked for this. "
PERSONS_FILE = "salaries.csv"
TABLES = ("approval_grants", "tool_execution_logs", "sdk_api_keys")
DECIDING_WORDS = {"approve", "grant", "deny", "answer", "revoke", "decide", "dismiss", "reject"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _key(new_session, ws, scopes):
    key = mint_server_key(new_session, ws, scopes)
    return NS(token=key["key"], principal=f"sdk:{key['id']}")


def _grant(ws, minutes_ago, **fields):
    from core.models.approval_grants import ApprovalGrant

    now = datetime.now(timezone.utc)
    base = {"workspace_id": UUID(ws), "subject_type": "tool_call", "subject_id": f"{DELETE}:{uuid.uuid4().hex[:12]}",
            "tool_name": DELETE, "status": "pending", "requested_at": now - timedelta(minutes=minutes_ago),
            "expires_at": now + timedelta(hours=1)}
    return ApprovalGrant(**{**base, **fields})


def _seed(new_session, ws, other, asker):
    """The key's own approved delete (it ran), a person's pending delete, an agent's denied one, a pending one
    past its expiry, a question, and another workspace's pending delete."""
    now = datetime.now(timezone.utc)
    rows = {
        "mine": _grant(ws, 5, status="revoked", revoked_by="system:consumed", granted_at=now, granted_by="user:7",
                       reason=f"{SAID}Confirmation required before running {DELETE} on 'plan.csv'",
                       details={"params": {"document_id": 5}, "lane": "api_key",
                                "asked_by": {"kind": "api_key", "key": asker.principal, "said": SAID},
                                "executed_result": {"success": True, "executed_at": now.isoformat(),
                                                    "ids": {"document_id": "5"}}}),
        "persons": _grant(ws, 4, reason=f"Confirmation required before running {DELETE} on '{PERSONS_FILE}'",
                          details={"params": {"document_id": 6}, "lane": "chat",
                                   "caller_context": {"driving_user_id": 4242, "conversation_id": str(uuid.uuid4())}}),
        "agents": _grant(ws, 3, status="denied", revoked_by="user:7", revoked_at=now, tool_name="platform_delete_memory",
                         details={"params": {"memory_id": "m-1"}, "lane": "agent"}),
        "lapsed": _grant(ws, 2, expires_at=now - timedelta(minutes=1), details={"lane": "agent"}),
        "question": _grant(ws, 1, kind="question", question_md="Which file?"),
        "elsewhere": _grant(other, 1, details={"lane": "agent"}),
    }
    s = new_session()
    s.add_all(list(rows.values()))
    s.commit()
    ids = {name: row.id for name, row in rows.items()}
    s.close()
    return ids


@pytest.fixture
def desk(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-approval-reads"), make_workspace(new_session, "prd299-elsewhere")
    asker = _key(new_session, ws, ASKER)
    keys = NS(asker=asker, reader=_key(new_session, ws, READER),
              category=_key(new_session, ws, CATEGORY_READER), writer=_key(new_session, ws, WRITER_ONLY))
    yield NS(ws=ws, ids=_seed(new_session, ws, other, asker), keys=keys, client=route_client(monkeypatch))
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _read(desk, key, name, arguments=None):
    reply = call_tool(desk.client, key.token, name, arguments or {})
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _listed(desk, key, **arguments):
    return {row["id"]: row for row in _read(desk, key, "list_approvals", arguments)["approvals"]}


def test_the_reads_are_listed_only_to_a_key_holding_approvals_read(desk):
    names = [tool["name"] for tool in list_tools(desk.client, desk.keys.reader.token)]
    assert names == ["list_approvals", "get_approval"]
    writers = [tool["name"] for tool in list_tools(desk.client, desk.keys.writer.token, list_all=True)]
    assert "list_approvals" not in writers and "get_approval" not in writers
    for name, arguments in (("list_approvals", {}), ("get_approval", {"approval_id": desk.ids["mine"]})):
        refused = call_tool(desk.client, desk.keys.writer.token, name, arguments)
        assert (refused["isError"], tool_text(refused)) == (True, SERVER_KEY_REFUSAL)


def test_no_tool_of_the_route_decides_an_approval(new_session, desk):
    every = _key(new_session, desk.ws, VALID_PERMISSIONS)
    names = [tool["name"] for tool in list_tools(desk.client, every.token, list_all=True)]
    assert "list_approvals" in names and "get_approval" in names
    assert not [name for name in names if DECIDING_WORDS & set(name.split("_"))], names


def test_pending_is_the_default_and_another_workspaces_approval_is_never_listed(desk):
    listed = _listed(desk, desk.keys.reader)
    assert set(listed) == {desk.ids["persons"]}
    every = _listed(desk, desk.keys.reader, status="all", limit=50)
    assert set(every) == {desk.ids[name] for name in ("mine", "persons", "agents", "lapsed")}
    assert list(every) == [desk.ids[name] for name in ("lapsed", "agents", "persons", "mine")]  # newest first


def test_a_key_reads_the_state_and_the_kind_of_asker_and_no_person(desk):
    every = _listed(desk, desk.keys.reader, status="all")
    persons, mine, agents = every[desk.ids["persons"]], every[desk.ids["mine"]], every[desk.ids["agents"]]
    assert set(persons) == {"id", "action", "permission_level", "status", "asked_at", "decided_at", "expires_at",
                            "asked_by", "yours"}
    assert (persons["status"], persons["asked_by"], persons["yours"], persons["permission_level"]) == (
        "pending", "person", False, "destructive")
    assert (mine["status"], mine["asked_by"], mine["yours"]) == ("approved", "api_key", False)
    assert (agents["status"], agents["asked_by"]) == ("denied", "agent")
    assert every[desk.ids["lapsed"]]["status"] == "expired"
    text = json.dumps(every)
    assert "driving_user_id" not in text and "caller_context" not in text and "user:7" not in text
    assert PERSONS_FILE not in text and "acme backend" not in text


def test_no_read_scope_opens_the_words_of_an_approval_another_caller_asked(desk):
    every = _listed(desk, desk.keys.category, status="all")  # the key reads documents, and asked none of these
    for name in ("persons", "mine", "agents", "lapsed"):
        assert "asked" not in every[desk.ids[name]] and "outcome" not in every[desk.ids[name]], name
    text = json.dumps(every)
    assert PERSONS_FILE not in text and "document_id" not in text and "acme backend" not in text
    one = _read(desk, desk.keys.category, "get_approval", {"approval_id": desk.ids["persons"]})["approval"]
    assert one == every[desk.ids["persons"]] and one["yours"] is False


def test_the_key_that_asked_reads_its_words_and_its_outcome(desk):
    mine = _listed(desk, desk.keys.asker, status="approved", mine=True)
    assert set(mine) == {desk.ids["mine"]}
    row = mine[desk.ids["mine"]]
    assert row["yours"] is True and row["asked"]["params"] == {"document_id": 5}
    assert row["outcome"]["success"] is True and row["outcome"]["result"] == {"document_id": "5"}
    assert _read(desk, desk.keys.asker, "get_approval", {"approval_id": desk.ids["mine"]})["approval"] == row


def test_another_workspaces_approval_a_question_and_no_approval_read_alike(desk):
    for approval_id in (desk.ids["elsewhere"], desk.ids["question"], 987654321):
        reply = call_tool(desk.client, desk.keys.reader.token, "get_approval", {"approval_id": approval_id})
        assert (reply["isError"], tool_text(reply)) == (True, NOT_FOUND), approval_id


def test_a_list_asked_for_wrongly_is_refused_in_plain_words(desk):
    for arguments in ({"limit": 0}, {"limit": 51}, {"status": "granted"}, {"mine": "yes"}, {"room": "x"}):
        reply = call_tool(desk.client, desk.keys.reader.token, "list_approvals", arguments)
        assert reply["isError"] is True, arguments


def test_a_rooms_card_is_shown_as_the_room_shows_it_to_others():
    from services.mcp_server.approval_views import key_view
    from services.rooms.approvals import SHOWN_TO_OTHERS

    now = datetime.now(timezone.utc)
    card = NS(id=9, tool_name=DELETE, status="pending", requested_at=now, expires_at=now + timedelta(hours=1),
              granted_at=None, revoked_at=None, revoked_by=None, reason="Delete 'room notes'", question_md=None,
              details={"params": {"document_id": 1}, "caller_context": {"driving_user_id": 3}})
    caller = NS(principal="sdk:x", scopes=CATEGORY_READER)
    view = key_view(card, caller, in_a_room=True, now=now)
    shown = {"id": "id", "action": "tool_name", "status": "status", "asked_at": "requested_at",
             "expires_at": "expires_at", "decided_at": "granted_at"}
    assert set(view) - {"permission_level"} == set(shown) and set(shown.values()) <= set(SHOWN_TO_OTHERS)
    assert "room notes" not in json.dumps(view) and "asked_by" not in view
