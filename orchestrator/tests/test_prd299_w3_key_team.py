"""PRD-299 US-301/US-302 (team): a server key reads the workspace's members, and asks a person to remove one.

Through POST /api/v1/mcp with real keys, and the handler itself entered on a key's turn as a granted run
enters it:

- a key holding team:read lists each active member of its own workspace with member_id, name, email, role and
  joining date, and never the internal account id; another workspace's member and one who left are not
  listed; off a key's turn the listing answers as before (with the account id);
- a key holding team:write that asks to remove a member waits for a person: one approval, its card naming the
  member by name and role (not their email), and the member is still active with no audit row written;
- the rule refuses, before anybody is asked, a call naming no member, a member id that is no number (a
  fraction, or a whole number written as one, too), the owner, another workspace's member and one who left:
  each in the handler's own sentence (the owner's in the people service's), no approval made;
- the handler entered on a key's turn (the granted run) removes the member, answers without the account id,
  says what changed, and its audit row names the key, not the owner; it still refuses the owner and another
  workspace's member, changing nothing; off a key's turn the audit row names who the call is made for, else
  the owner; on every turn the membership ends through the people service, as the Team page's removal does;
- a key without the scope is refused each action.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.team_key_view import MEMBER_FIELDS
from core.auth.people import OWNER_NOT_REMOVABLE_MESSAGE as OWNER_NOT_REMOVABLE
from modules.tools.discovery.team_key_writes import (KEY_ACTOR, MEMBER_ID_REQUIRED, MEMBER_NOT_FOUND, NOT_A_NUMBER,
                                                     REMOVED_HERE)
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

READ = ("mcp:connect", "team:read")
WRITE = ("mcp:connect", "team:write")
OTHER = ("mcp:connect", "analytics:read")
LIST, REMOVE = "platform_list_members", "platform_remove_member"
TABLES = ("approval_grants", "audit_logs", "tool_execution_logs", "workspace_members", "sdk_api_keys")
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
AUDITS = "SELECT count(*) FROM audit_logs WHERE workspace_id = CAST(:w AS uuid) AND action = 'member:removed'"
A_KEY = "sdk:00000000-0000-4000-8000-000000000301"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _person(s, name):
    tag = uuid.uuid4().hex[:12]
    return s.execute(text(
        "INSERT INTO users (username, email, name, is_active, clerk_user_id) VALUES (:u, :e, :n, true, :c) "
        "RETURNING id"), {"u": f"prd299-team-{tag}", "e": f"prd299-team-{tag}@example.invalid", "n": name,
                          "c": f"user_prd299_team_{tag}"}).scalar()


def _member(s, ws, person, role, active=True):
    return s.execute(text(
        "INSERT INTO workspace_members (workspace_id, user_id, role, joined_at, is_active) VALUES "
        "(CAST(:w AS uuid), :u, :r, now(), :a) RETURNING id"), {"w": ws, "u": person, "r": role, "a": active}).scalar()


def _seed(new_session, ws, other):
    """The owner, an editor and a viewer who left, in ``ws``; one member of ``other``; a person a call can be
    made for."""
    s = new_session()
    people = {name: _person(s, name) for name in ("Olive Owner", "Ed Editor", "Lee Left", "Elsa Elsewhere",
                                                  "Dee Driver")}
    ids = {"owner": _member(s, ws, people["Olive Owner"], "owner"),
           "editor": _member(s, ws, people["Ed Editor"], "editor"),
           "left": _member(s, ws, people["Lee Left"], "viewer", active=False),
           "elsewhere": _member(s, other, people["Elsa Elsewhere"], "editor")}
    s.commit()
    s.close()
    return ids, people


def _count(new_session, sql, **values):
    s = new_session()
    try:
        return int(s.execute(text(sql), values).scalar() or 0)
    finally:
        s.close()


def _one(new_session, sql, **values):
    s = new_session()
    try:
        return s.execute(text(sql), values).first()
    finally:
        s.close()


@pytest.fixture
def team(new_session, monkeypatch):
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    no_redis(monkeypatch)
    ws, other = make_workspace(new_session, "prd299-team"), make_workspace(new_session, "prd299-team-other")
    ids, people = _seed(new_session, ws, other)
    yield NS(ws=ws, other=other, ids=ids, people=people, client=route_client(monkeypatch), new_session=new_session)
    for each in (ws, other):
        drop_workspace(new_session, each, TABLES)
    s = new_session.sweep()
    s.execute(text("DELETE FROM users WHERE id = ANY(:ids)"), {"ids": list(people.values())})
    s.commit()
    s.close()


def _run(team, key, action, params):
    return call_tool(team.client, key, "run_action", {"action": action, "params": params})


def _active(team, member_id):
    return bool(_one(team.new_session, "SELECT is_active FROM workspace_members WHERE id = :id", id=member_id)[0])


# ── platform_list_members ──────────────────────────────────────────────────────


def test_a_key_holding_team_read_lists_each_active_member_with_email_and_no_account_id(team):
    key = mint_server_key(team.new_session, team.ws, READ)["key"]
    reply = call_tool(team.client, key, LIST, {})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    by_name = {member["name"]: member for member in answer["members"]}
    assert set(by_name) == {"Olive Owner", "Ed Editor"} and answer["count"] == 2
    editor = by_name["Ed Editor"]
    assert tuple(editor) == MEMBER_FIELDS
    assert (editor["member_id"], editor["role"]) == (team.ids["editor"], "editor")
    assert editor["email"].endswith("@example.invalid") and editor["joined_at"]
    assert "user_id" not in tool_text(reply)


def test_off_a_keys_turn_the_member_list_answers_as_before(team):
    from modules.tools.discovery.handlers_members import list_members

    s = team.new_session()
    try:
        answer = asyncio.run(list_members(s, UUID(team.ws), {}))
    finally:
        s.close()
    editor = next(member for member in answer["members"] if member["name"] == "Ed Editor")
    assert editor["user_id"] == team.people["Ed Editor"]


# ── platform_remove_member: the key's call waits for a person ────────────────


def test_a_keys_removal_waits_for_a_person_and_changes_nothing(team):
    key = mint_server_key(team.new_session, team.ws, WRITE)["key"]
    reply = _run(team, key, REMOVE, {"member_id": team.ids["editor"]})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["action"]) == (True, REMOVE)
    assert _count(team.new_session, GRANTS, w=team.ws) == 1
    assert _active(team, team.ids["editor"]) is True
    assert _count(team.new_session, AUDITS, w=team.ws) == 0


def test_the_card_names_the_member_by_name_and_role_never_their_email(team):
    key = mint_server_key(team.new_session, team.ws, WRITE)["key"]
    _run(team, key, REMOVE, {"member_id": team.ids["editor"]})
    reason = _one(team.new_session, "SELECT reason FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)",
                  w=team.ws)[0]
    assert f"'Ed Editor, editor' (member #{team.ids['editor']})" in reason
    assert "@example.invalid" not in reason


def test_the_asking_key_reads_the_members_name_back_only_with_team_read(team):
    from services.mcp_server.approval_views import PERSON_NOT_NAMED

    for scopes, named in ((WRITE + ("approvals:read",), False), (WRITE + ("approvals:read", "team:read"), True)):
        key = mint_server_key(team.new_session, team.ws, scopes)["key"]
        asked = tool_json(_run(team, key, REMOVE, {"member_id": team.ids["editor"]}))
        reply = call_tool(team.client, key, "get_approval", {"approval_id": asked["approval_id"]})
        assert reply["isError"] is False, tool_text(reply)
        subject = tool_json(reply)["approval"]["asked"]["subject"]
        assert ("Ed Editor" in subject) is named
        assert (subject == PERSON_NOT_NAMED) is (not named)


def test_a_removal_the_rule_refuses_is_answered_in_its_sentence_and_nobody_is_asked(team):
    key = mint_server_key(team.new_session, team.ws, WRITE)["key"]
    cases = ((MEMBER_ID_REQUIRED, {"member_id": None}),  # sent as null: left out, the executor refuses it first
             (NOT_A_NUMBER.format(said="ed"), {"member_id": "ed"}),
             (OWNER_NOT_REMOVABLE, {"member_id": team.ids["owner"]}),
             (MEMBER_NOT_FOUND, {"member_id": team.ids["elsewhere"]}),
             (MEMBER_NOT_FOUND, {"member_id": team.ids["left"]}))
    for sentence, params in cases:
        reply = _run(team, key, REMOVE, params)
        assert (reply["isError"], tool_text(reply)) == (True, sentence), params
    assert _count(team.new_session, GRANTS, w=team.ws) == 0
    assert _active(team, team.ids["elsewhere"]) is True


def test_a_removal_that_names_no_member_is_refused_by_the_executor_and_nobody_is_asked(team):
    """A call that leaves a required parameter out is refused by the executor, naming it, before the key's rule."""
    key = mint_server_key(team.new_session, team.ws, WRITE)["key"]
    reply = _run(team, key, REMOVE, {})
    assert reply["isError"] is True and "Missing required params" in tool_text(reply)
    assert "member_id" in tool_text(reply) and _count(team.new_session, GRANTS, w=team.ws) == 0


def test_a_member_id_that_is_not_a_whole_number_is_refused_before_anybody_is_asked(team):
    key = mint_server_key(team.new_session, team.ws, WRITE)["key"]
    editor = team.ids["editor"]
    for said in (editor + 0.9, float(editor), f"{editor}.0", f" {editor}"):
        reply = _run(team, key, REMOVE, {"member_id": said})
        assert (reply["isError"], tool_text(reply)) == (True, NOT_A_NUMBER.format(said=said)), said
    assert _count(team.new_session, GRANTS, w=team.ws) == 0
    assert _active(team, editor) is True


def test_a_key_without_the_scope_is_refused_each_action(team):
    key = mint_server_key(team.new_session, team.ws, OTHER)["key"]
    for action, params in ((LIST, {}), (REMOVE, {"member_id": team.ids["editor"]})):
        reply = _run(team, key, action, params)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    reader = mint_server_key(team.new_session, team.ws, READ)["key"]
    reply = _run(team, reader, REMOVE, {"member_id": team.ids["editor"]})
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
    assert _count(team.new_session, GRANTS, w=team.ws) == 0


# ── platform_remove_member: the granted run, on the key's turn ───────────────


def _granted(team, ws, member_id):
    """``remove_member`` entered on a server key's turn, as the run after a person's yes enters it."""
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.handlers_members import remove_member

    s = team.new_session()
    try:
        with turn_surface(SERVER_KEY, WRITE, key=A_KEY):
            return asyncio.run(remove_member(s, UUID(ws), {"member_id": member_id}))
    finally:
        s.close()


def test_the_granted_run_removes_the_member_and_records_the_key(team):
    answer = _granted(team, team.ws, team.ids["editor"])
    assert answer == {"success": True, "member_id": team.ids["editor"], "message": REMOVED_HERE}
    assert _active(team, team.ids["editor"]) is False
    row = _one(team.new_session, "SELECT user_id, actor_type, details FROM audit_logs WHERE workspace_id = "
               "CAST(:w AS uuid) AND action = 'member:removed'", w=team.ws)
    details = row.details if isinstance(row.details, dict) else json.loads(row.details)
    assert (row.user_id, row.actor_type, details["asked_by"]) == (None, KEY_ACTOR, A_KEY)


def test_the_granted_run_still_refuses_the_owner_and_another_workspaces_member(team):
    assert _granted(team, team.ws, team.ids["owner"]) == {"success": False, "error": OWNER_NOT_REMOVABLE}
    assert _granted(team, team.ws, team.ids["elsewhere"]) == {"success": False, "error": MEMBER_NOT_FOUND}
    assert _active(team, team.ids["owner"]) is True and _active(team, team.ids["elsewhere"]) is True
    assert _count(team.new_session, AUDITS, w=team.ws) == 0


def test_off_a_keys_turn_the_removal_is_recorded_as_the_owners_as_before(team):
    from modules.tools.discovery.handlers_members import remove_member

    s = team.new_session()
    try:
        answer = asyncio.run(remove_member(s, UUID(team.ws), {"member_id": team.ids["editor"]}))
    finally:
        s.close()
    assert answer["removed_user_id"] == team.people["Ed Editor"]
    row = _one(team.new_session, "SELECT user_id, actor_type FROM audit_logs WHERE workspace_id = CAST(:w AS uuid) "
               "AND action = 'member:removed'", w=team.ws)
    assert (row.user_id, row.actor_type) == (team.people["Olive Owner"], "user")


def _off_a_keys_turn(team, params):
    from modules.tools.discovery.handlers_members import remove_member

    s = team.new_session()
    try:
        return asyncio.run(remove_member(s, UUID(team.ws), params))
    finally:
        s.close()


def test_off_a_keys_turn_the_removal_names_who_the_call_is_made_for(team):
    driver = team.people["Dee Driver"]
    answer = _off_a_keys_turn(team, {"member_id": team.ids["editor"], "_driving_user_id": driver})
    assert answer["success"] is True and _active(team, team.ids["editor"]) is False
    row = _one(team.new_session, "SELECT user_id FROM audit_logs WHERE workspace_id = CAST(:w AS uuid) "
               "AND action = 'member:removed'", w=team.ws)
    assert row.user_id == driver


def test_the_executor_stamps_who_a_removal_is_made_for_and_never_takes_it_from_the_caller():
    from modules.tools.discovery.platform_executor import _DRIVER_AWARE_ACTIONS

    assert REMOVE in _DRIVER_AWARE_ACTIONS


def test_every_turns_removal_ends_the_membership_through_the_people_service(team, monkeypatch):
    from core.auth import people

    ended = []
    real = people.end_membership

    def end_membership(db, workspace_id, member_id):
        ended.append(member_id)
        return real(db, workspace_id, member_id)

    monkeypatch.setattr(people, "end_membership", end_membership)
    assert _granted(team, team.ws, team.ids["editor"])["success"] is True
    s = team.new_session()
    s.execute(text("UPDATE workspace_members SET is_active = true WHERE id = :id"), {"id": team.ids["editor"]})
    s.commit()
    s.close()
    assert _off_a_keys_turn(team, {"member_id": team.ids["editor"]})["success"] is True
    assert ended == [team.ids["editor"], team.ids["editor"]] and _active(team, team.ids["editor"]) is False
