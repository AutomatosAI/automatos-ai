"""PRD-299 US-301 (scheduling): a server key holding scheduling:read reads its workspace's scheduled work over MCP.

No keyed REST route reads scheduled tasks or the calendar, so the bar is what a caller with no person reads
today, less what no key reads. Through POST /api/v1/mcp:

- platform_list_scheduled_tasks answers the workspace's scheduled tasks, at most a page of them, without who
  made each (``created_by_user_id``) and with a stored error replaced by one sentence; a person's follow-ups
  and a room's tasks stay out, as for every caller with no person;
- platform_get_schedule gives each kind of entry only where the key also holds that kind's read scope (an
  agent's routine agents:read, a Playbook's timer playbooks:read, a Mission's deadline missions:read, a
  ticket's deadline tasks:read, a social post socials:read); a scheduled task needs scheduling:read alone;
- another workspace's work is never listed, named or counted;
- a key without scheduling:read is listed neither and is refused each;
- any other turn reads both answers as before.

The patterns are tests/test_prd299_w1_key_reads_tasks.py and tests/test_prd299_w1_key_reads_agents.py (the
route, real keys, the second workspace). The kitchen is tests/helpers_prd299_w3_scheduling.py.
"""
from __future__ import annotations

import asyncio
from uuid import UUID

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.schedule_key_view import ENTRY_SCOPE, KEY_TASKS_PAGE, RUN_FAILED
from tests.helpers_prd299 import call_tool, list_tools, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w3_scheduling import (
    OWNER,
    PRIVATE,
    STORED_ERROR,
    drop,
    drop_scheduled_tasks_table,
    more_tasks,
    scheduled_tasks_table,
    seed,
)

SCHEDULING = ("mcp:connect", "scheduling:read")
OFFERED = ("platform_get_schedule", "platform_list_scheduled_tasks")
KIND_SCOPES = tuple((kind, scope) for kind, scope in ENTRY_SCOPE.items() if scope != "scheduling:read")
EVERY_KIND = SCHEDULING + tuple(scope for _, scope in KIND_SCOPES)
KINDS = {"routine", "recipe", "mission", "task_due", "social", "task"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    made = scheduled_tasks_table(eng)
    yield eng
    drop_scheduled_tasks_table(eng, made)
    eng.dispose()


@pytest.fixture
def kitchen(new_session, monkeypatch):
    from modules.socials import settings as socials_settings

    monkeypatch.setattr(socials_settings, "read_system_setting", lambda category, key: "true")  # Socials on
    ws, other = make_workspace(new_session, "prd299-scheduling"), make_workspace(new_session, "prd299-sched-other")
    ids, elsewhere = seed(new_session, ws), seed(new_session, other, prefix="Elsewhere ")
    key = mint_server_key(new_session, ws, SCHEDULING)
    yield {"ws": ws, "ids": ids, "elsewhere": elsewhere, "key": key["key"], "client": route_client(monkeypatch),
           "new_session": new_session}
    drop(new_session, ws, ids["person"])
    drop(new_session, other, elsewhere["person"])


def _call(kitchen, name, arguments=None, key=None):
    reply = call_tool(kitchen["client"], key or kitchen["key"], name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _run(kitchen, name, params=None, key=None):
    return _call(kitchen, "run_action", {"action": name, "params": params or {}}, key=key)


def _key(kitchen, scopes):
    return mint_server_key(kitchen["new_session"], kitchen["ws"], scopes)["key"]


def _kinds(answer):
    return {item["type"] for item in answer["scheduled"]}


def test_a_key_is_listed_both_and_reads_its_tasks_without_who_made_each_or_a_stored_error(kitchen):
    listed = {tool["name"] for tool in list_tools(kitchen["client"], kitchen["key"], list_all=True)}
    assert set(OFFERED) <= listed
    answer = _call(kitchen, "platform_list_scheduled_tasks")
    rows = {row["id"]: row for row in answer["tasks"]}
    assert set(rows) == {kitchen["ids"]["ticket_task"], kitchen["ids"]["chat_task"]} and answer["total"] == 2
    ticket, chat = rows[kitchen["ids"]["ticket_task"]], rows[kitchen["ids"]["chat_task"]]
    assert (ticket["title"], ticket["deliver_as"], ticket["target_agent"]) == ("Weekly offers", "board_task", "Recruiter")
    assert ticket["last_error"] == RUN_FAILED and chat["last_error"] is None
    assert (chat["description"], chat["creator_agent"], chat["schedule"]) == (
        "Check the proofing room", "Recruiter", "0 9 * * 1")
    assert all("created_by_user_id" not in row for row in rows.values())
    assert OWNER not in str(answer) and PRIVATE not in str(answer) and STORED_ERROR not in str(answer)
    again = _run(kitchen, "platform_list_scheduled_tasks", {"status": "active", "agent_name": "Recruiter"})
    assert {row["id"] for row in again["tasks"]} == set(rows)


def test_a_persons_follow_up_and_a_rooms_task_stay_out_of_both_answers(kitchen):
    listed = _call(kitchen, "platform_list_scheduled_tasks")
    calendar = _call(kitchen, "platform_get_schedule", key=_key(kitchen, EVERY_KIND))
    shown = {item.get("scheduled_task_id") for item in calendar["scheduled"] if item["type"] == "task"}
    for left_out in (kitchen["ids"]["follow_up"], kitchen["ids"]["rooms_task"]):
        assert left_out not in {row["id"] for row in listed["tasks"]} and left_out not in shown
    for words in ("Ask the chef how the trial went", "Remind the room of the tasting"):
        assert words not in str(listed) and words not in str(calendar)


def test_the_page_a_key_reads_is_bounded(kitchen):
    more_tasks(kitchen["new_session"], kitchen["ws"], KEY_TASKS_PAGE)
    answer = _call(kitchen, "platform_list_scheduled_tasks")
    assert len(answer["tasks"]) == KEY_TASKS_PAGE and answer["total"] == KEY_TASKS_PAGE + 2


def test_another_workspaces_work_is_never_listed_or_named(kitchen):
    listed = _call(kitchen, "platform_list_scheduled_tasks")
    calendar = _call(kitchen, "platform_get_schedule", key=_key(kitchen, EVERY_KIND))
    assert "Elsewhere" not in str(listed) and "Elsewhere" not in str(calendar)
    theirs = {kitchen["elsewhere"]["ticket_task"], kitchen["elsewhere"]["chat_task"]}
    assert not theirs & {item.get("scheduled_task_id") for item in calendar["scheduled"]}
    by_name = call_tool(kitchen["client"], kitchen["key"], "platform_list_scheduled_tasks",
                        {"agent_name": "Elsewhere Recruiter"})
    assert by_name["isError"] is True and "Check the proofing room" not in tool_text(by_name)


def test_a_key_with_scheduling_read_alone_reads_only_the_scheduled_tasks_on_the_calendar(kitchen):
    calendar = _call(kitchen, "platform_get_schedule", {"range_days": 30})
    assert _kinds(calendar) == {"task"} and calendar["count"] == len(calendar["scheduled"])
    assert {item["scheduled_task_id"] for item in calendar["scheduled"]} == {
        kitchen["ids"]["ticket_task"], kitchen["ids"]["chat_task"]}
    for words in ("Recruiter Routine", "Offer letters", "Hire the head chef", "Offer letter", "Harvest Club"):
        assert words not in {item["name"] for item in calendar["scheduled"]}


@pytest.mark.parametrize(("kind", "scope"), KIND_SCOPES)
def test_each_kind_of_entry_is_given_with_its_scope_and_absent_without_it(kitchen, kind, scope):
    given = _run(kitchen, "platform_get_schedule", key=_key(kitchen, SCHEDULING + (scope,)))
    assert _kinds(given) == {"task", kind} and given["count"] == len(given["scheduled"])
    without = _run(kitchen, "platform_get_schedule", key=_key(kitchen, tuple(s for s in EVERY_KIND if s != scope)))
    assert kind not in _kinds(without) and _kinds(without) == KINDS - {kind}


def test_a_key_holding_every_kinds_scope_reads_the_calendar_the_owners_tool_reads(new_session, kitchen):
    from modules.tools.discovery import handlers_scheduling

    keyed = _call(kitchen, "platform_get_schedule", key=_key(kitchen, EVERY_KIND))
    s = new_session()
    try:
        owners = asyncio.run(handlers_scheduling.get_schedule(s, UUID(kitchen["ws"]), {}))
    finally:
        s.close()
    assert _kinds(keyed) == KINDS == _kinds(owners)
    assert sorted(item["id"] for item in keyed["scheduled"]) == sorted(item["id"] for item in owners["scheduled"])


def test_a_key_without_scheduling_read_is_listed_neither_and_refused_each(kitchen):
    key = _key(kitchen, ("mcp:connect", "tasks:read", "agents:read"))
    listed = {tool["name"] for tool in list_tools(kitchen["client"], key, list_all=True)}
    assert listed and not listed & set(OFFERED)
    for name in OFFERED:
        by_name = call_tool(kitchen["client"], key, name, {})
        via_run = call_tool(kitchen["client"], key, "run_action", {"action": name, "params": {}})
        for reply in (by_name, via_run):
            assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), name


def test_any_other_turn_reads_both_answers_as_before(new_session, kitchen):
    from modules.tools.discovery import handlers_scheduling

    s = new_session()
    ws = UUID(kitchen["ws"])
    try:
        listed = asyncio.run(handlers_scheduling.list_scheduled_tasks(s, ws, {}))
        calendar = asyncio.run(handlers_scheduling.get_schedule(s, ws, {}))
    finally:
        s.close()
    rows = {row["id"]: row for row in listed["tasks"]}
    ticket = rows[kitchen["ids"]["ticket_task"]]
    assert (ticket["created_by_user_id"], ticket["last_error"]) == (OWNER, STORED_ERROR)
    assert set(rows) == {kitchen["ids"]["ticket_task"], kitchen["ids"]["chat_task"]}
    assert _kinds(calendar) == KINDS


def test_a_kind_the_map_does_not_name_is_left_out_on_a_key_turn_and_kept_on_any_other():
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.schedule_key_view import schedule_as_a_key_reads_it, tasks_as_a_key_reads_them

    items = [{"type": "task", "id": "task-1"}, {"type": "something_new", "id": "new-1"}, "not an entry"]
    with turn_surface(SERVER_KEY, EVERY_KIND, key="sdk:test"):
        assert schedule_as_a_key_reads_it(items) == [items[0]]
        seen = tasks_as_a_key_reads_them({"tasks": [{"id": 1, "created_by_user_id": OWNER, "last_error": ""}]})
    assert seen == {"tasks": [{"id": 1, "last_error": ""}]}
    assert schedule_as_a_key_reads_it(items) == items
    assert set(ENTRY_SCOPE) == KINDS
