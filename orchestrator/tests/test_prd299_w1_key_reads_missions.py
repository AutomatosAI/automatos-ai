"""PRD-299 US-103 (Missions): a server key holding missions:read reads its workspace's Missions over MCP.

No keyed REST route reads Missions, so the bar is the owner's view, less what no key reads. Through
POST /api/v1/mcp:

- platform_list_missions and platform_get_mission answer the owner's view: the goal, the plan's steps and
  each step's result; another workspace's Mission is never listed or read;
- never what a Mission keeps about a person: who started it, its settings and chat (``config``) or a
  replan's notes; a step parked on a question to the owner reads as the step stores it (the question is
  the step's own record, which Studio shows to every member of the workspace);
- a Mission's card number, and naming a Mission by it or by its card's title, come only with tasks:read
  as well (a card is the board's);
- a key without missions:read is listed none of them and is refused each;
- a widget turn holding missions:read keeps the visitor's view.

The patterns are tests/test_prd299_w1_key_reads_tasks.py (the route, real keys, the second workspace) and
tests/test_prd299_w1_server_key_surface.py (the Mission rows, seeded as it seeds them).
"""
from __future__ import annotations

import asyncio
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from tests.helpers_prd299 import (
    call_tool,
    drop_workspace,
    list_tools,
    make_workspace,
    mint_server_key,
    route_client,
    tool_json,
    tool_text,
)

MISSIONS = ("mcp:connect", "missions:read")
GOAL = "Hire the new head chef"
PRIVATE = "£42k"
OWNER = "user_owner"
SETTING = "check each step with me"
NOTE = "the owner's own words on the replan"
QUESTION = "Is the ceiling 51k?"
# orchestration_tasks go with their Mission (ON DELETE CASCADE): it has no workspace_id of its own.
TABLES = ("tool_execution_logs", "board_tasks", "orchestration_runs", "sdk_api_keys")
OFFERED = ("platform_get_mission", "platform_list_missions")
PLAN = {"tasks": [{"title": "Draft the offer", "description": "Draft it"},
                  {"title": "Agree the salary", "description": "Agree it"}],
        "dependencies": [[1, 0]], "replan_1": {"user_notes": NOTE}}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _seed(new_session, ws, goal=GOAL):
    """A running Mission with two steps, one done and one parked on a question to the owner, and its
    card #0021."""
    from core.models.orchestration import OrchestrationRun, OrchestrationTask

    s = new_session()
    run = OrchestrationRun(workspace_id=ws, goal=goal, state="running", created_by=OWNER, plan=PLAN,
                           config={"check_each_step": SETTING,
                                   "context_messages": [{"role": "user", "content": SETTING}]})
    s.add(run)
    s.flush()
    s.add_all([
        OrchestrationTask(run_id=run.id, sequence_number=1, title="Draft the offer", state="verified",
                          output=f"Dear chef, we offer {PRIVATE}."),
        OrchestrationTask(run_id=run.id, sequence_number=2, title="Agree the salary", state="stalled",
                          output=f"Draft so far. {QUESTION}", failure_detail=f"Asked the owner: {QUESTION}",
                          input_context={"clarification_pending": {"ask_id": 1, "question": QUESTION}}),
    ])
    s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, status, priority, source_type, orchestration_run_id, "
        "workspace_seq, created_by_type, created_by_id) VALUES (CAST(:w AS uuid), :t, 'in_progress', 'medium', "
        "'orchestration', CAST(:r AS uuid), 21, 'api_key', 'sdk:test')"), {"w": str(ws), "t": goal, "r": str(run.id)})
    run_id = str(run.id)
    s.commit()
    s.close()
    return run_id


@pytest.fixture
def desk(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-missions"), make_workspace(new_session, "prd299-missions-other")
    run, elsewhere = _seed(new_session, UUID(ws)), _seed(new_session, UUID(other), goal="Elsewhere hire")
    key = mint_server_key(new_session, ws, MISSIONS)
    yield {"ws": ws, "run": run, "elsewhere": elsewhere, "key": key["key"], "client": route_client(monkeypatch),
           "new_session": new_session}
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _call(desk, name, arguments=None, key=None):
    reply = call_tool(desk["client"], key or desk["key"], name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _run_action(desk, name, params=None, key=None):
    return _call(desk, "run_action", {"action": name, "params": params or {}}, key=key)


def test_a_key_lists_and_reads_its_missions_as_the_owner_does(desk):
    listed = _call(desk, "platform_list_missions")
    assert [(row["id"], row["goal"], row["task_count"]) for row in listed["missions"]] == [(desk["run"], GOAL, 2)]
    mission = _run_action(desk, "platform_get_mission", {"mission_id": desk["run"]})["mission"]
    assert mission["goal"] == GOAL and mission["state"] == "running"
    assert mission["plan"] == {"tasks": PLAN["tasks"], "dependencies": PLAN["dependencies"]}
    assert mission["tasks"][0]["result_summary"] == f"Dear chef, we offer {PRIVATE}."
    assert _call(desk, "platform_get_mission", {"mission_id": desk["run"]})["mission"]["tasks"][0]["title"] == \
        "Draft the offer"
    assert "Elsewhere" not in str((listed, mission))


def test_another_workspaces_mission_is_never_read(desk):
    board_key = mint_server_key(desk["new_session"], desk["ws"], MISSIONS + ("tasks:read",))["key"]
    for key in (desk["key"], board_key):
        for said in (desk["elsewhere"], "Elsewhere hire"):
            reply = call_tool(desk["client"], key, "platform_get_mission", {"mission_id": said})
            assert '"goal"' not in tool_text(reply) and PRIVATE not in tool_text(reply), said
        listed = _call(desk, "platform_list_missions", key=key)["missions"]
        assert [row["id"] for row in listed] == [desk["run"]]


def test_a_key_never_reads_what_a_mission_keeps_about_a_person(desk):
    listed = _run_action(desk, "platform_list_missions")
    mission = _call(desk, "platform_get_mission", {"mission_id": desk["run"]})["mission"]
    assert "created_by" not in listed["missions"][0] and {"created_by", "config"}.isdisjoint(mission)
    for private in (OWNER, SETTING, NOTE):
        assert private not in str((listed, mission)), private


def test_a_key_reads_a_parked_step_with_the_question_it_put_to_the_owner(desk):
    """The question is the step's own record: the key that reads the Mission reads it as the step stores
    it. Nothing over this route answers it."""
    parked = _call(desk, "platform_get_mission", {"mission_id": desk["run"]})["mission"]["tasks"][1]
    assert parked["state"] == "stalled"
    assert parked["result_summary"] == f"Draft so far. {QUESTION}"
    assert parked["error"] == f"Asked the owner: {QUESTION}"


def test_a_missions_card_number_and_title_only_with_tasks_read(desk):
    listed = _call(desk, "platform_list_missions")["missions"]
    mission = _call(desk, "platform_get_mission", {"mission_id": desk["run"]})["mission"]
    assert "number" not in listed[0] and "number" not in mission
    for said in ("#0021", GOAL):
        reply = call_tool(desk["client"], desk["key"], "platform_get_mission", {"mission_id": said})
        assert f"Dear chef, we offer {PRIVATE}." not in tool_text(reply), said

    board_key = mint_server_key(desk["new_session"], desk["ws"], MISSIONS + ("tasks:read",))["key"]
    for said in ("#0021", GOAL):
        numbered = _run_action(desk, "platform_get_mission", {"mission_id": said}, key=board_key)["mission"]
        assert (numbered["id"], numbered["number"]) == (desk["run"], "#0021"), said
    assert _call(desk, "platform_list_missions", key=board_key)["missions"][0]["number"] == "#0021"


def test_a_key_without_missions_read_is_listed_none_and_refused_each(desk):
    key = mint_server_key(desk["new_session"], desk["ws"], ("mcp:connect", "tasks:read"))["key"]
    listed = {tool["name"] for tool in list_tools(desk["client"], key, list_all=True)}
    assert listed and not listed & set(OFFERED)
    for name in OFFERED:
        params = {"mission_id": desk["run"]}
        by_name = call_tool(desk["client"], key, name, params)
        via_run = call_tool(desk["client"], key, "run_action", {"action": name, "params": params})
        for reply in (by_name, via_run):
            assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), name


def test_a_widget_turn_with_missions_read_keeps_the_visitors_view(new_session, desk):
    """Stays as it was: a widget turn's view does not change."""
    from core.security.surface import WIDGET, turn_surface
    from modules.tools.discovery.handlers_missions import get_mission, list_missions

    s = new_session()
    ws = UUID(desk["ws"])
    try:
        with turn_surface(WIDGET, ("chat", "missions:read")):
            listed = asyncio.run(list_missions(s, ws, {}))
            mission = asyncio.run(get_mission(s, ws, {"mission_id": desk["run"]}))["mission"]
    finally:
        s.close()
    visitor = {"id", "goal", "state", "task_count", "created_at", "completed_at"}
    assert [set(row) for row in listed["missions"]] == [visitor] and set(mission) == visitor | {"tasks_done"}
    assert PRIVATE not in str((listed, mission)) and OWNER not in str(listed)
