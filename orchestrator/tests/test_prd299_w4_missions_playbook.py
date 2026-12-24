"""PRD-299 wave 4 (missions-b): platform_save_mission_as_playbook, for a server key holding playbooks:write.

Through POST /api/v1/mcp, with real keys, on a workspace with a completed Mission and a running one, and another
workspace with a completed Mission of its own:

- a key holding playbooks:write and missions:read saves the completed Mission as a Playbook recorded as the key's
  (``created_by`` its ``sdk:<key id>``, no person), with the service's fixed run settings, the Mission's steps in
  order and its goal as ``{{goal}}``;
- without missions:read it is refused, and nothing is saved;
- a running Mission, another workspace's Mission, a 256-character name and a step prompt longer than a key's
  Playbook step are refused, and nothing is saved;
- a card's number names the Mission only for a key that also holds tasks:read.

Off a key's turn the handler records the platform and the person the call is made for; the REST route answers as
it did and records the signed-in person. The words a user reads say Playbook: a Playbook saved with no
description says which Mission it came from, and a Mission with no steps is refused naming a Playbook.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.models.core import Agent
from modules.tools.discovery.handlers_mission_playbook import NUMBER_NEEDS_TASKS
from modules.tools.discovery.mission_playbook_key_writes import NEEDS_MISSIONS_READ
from services.mission_to_playbook import DEFAULT_DESCRIPTION, EXECUTION_CONFIG, NO_TASKS, NOT_COMPLETED, NOT_FOUND
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text
from tests.helpers_prd299_w2_missions import seed_mission
from tests.helpers_prd299_w2_playbooks import no_redis

SAVE = "platform_save_mission_as_playbook"
SAVER = ("mcp:connect", "playbooks:write", "missions:read")
WITH_TASKS = SAVER + ("tasks:read",)
NO_MISSIONS = ("mcp:connect", "playbooks:write")
TABLES = ("tool_execution_logs", "workflow_recipes", "agents", "board_tasks", "orchestration_runs", "sdk_api_keys")
STEPS = (("Draft the offer", "completed", None), ("Agree the salary", "completed", None))
PLAYBOOKS = "SELECT count(*) FROM workflow_recipes WHERE workspace_id = CAST(:w AS uuid)"
ROW = ("SELECT name, created_by, created_by_user_id, execution_config, inputs, steps, tags, schedule_config "
       "FROM workflow_recipes WHERE id = :id")


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _describe(new_session, run_id, description):
    """Each step's description, as the planner wrote it."""
    s = new_session()
    s.execute(text("UPDATE orchestration_tasks SET description = :d WHERE run_id = CAST(:r AS uuid)"),
              {"d": description, "r": run_id})
    s.commit()
    s.close()


@pytest.fixture
def floor(new_session, monkeypatch):
    no_redis(monkeypatch)
    ws, other = make_workspace(new_session, "prd299-w4-save"), make_workspace(new_session, "prd299-w4-save-o")
    done = seed_mission(new_session, ws, "completed", steps=STEPS, card_seq=101)
    running = seed_mission(new_session, ws, "running", steps=STEPS, card_seq=102)
    theirs = seed_mission(new_session, other, "completed", steps=STEPS, card_seq=103)
    _describe(new_session, done, "Write up the offer for: Hire the new head chef 101")
    yield NS(ws=ws, other=other, done=done, running=running, theirs=theirs, client=route_client(monkeypatch),
             new_session=new_session)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _count(floor):
    s = floor.new_session()
    try:
        return s.execute(text(PLAYBOOKS), {"w": floor.ws}).scalar()
    finally:
        s.close()


def _row(floor, playbook_id):
    s = floor.new_session()
    try:
        return s.execute(text(ROW), {"id": playbook_id}).mappings().first()
    finally:
        s.close()


def _call(floor, scopes, params):
    key = mint_server_key(floor.new_session, floor.ws, scopes)
    reply = call_tool(floor.client, key["key"], "run_action", {"action": SAVE, "params": params})
    return reply, f"sdk:{key['id']}"


def _refused(floor, scopes, params):
    reply, _ = _call(floor, scopes, params)
    assert reply["isError"] is True, tool_text(reply)
    assert _count(floor) == 0
    return tool_text(reply)


def test_a_key_saves_a_completed_mission_as_a_playbook_recorded_as_the_keys(floor):
    reply, principal = _call(floor, SAVER, {"mission_id": floor.done, "name": "Hiring a chef W4B", "tags": ["hiring"]})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["name"], answer["task_count"]) == ("Hiring a chef W4B", 2)
    assert answer["template_id"] == "mission-hiring-a-chef-w4b"
    row = _row(floor, answer["playbook_id"])
    assert (row["created_by"], row["created_by_user_id"]) == (principal, None)
    assert row["execution_config"] == EXECUTION_CONFIG and row["schedule_config"] in (None, {})
    assert list(row["inputs"]) == ["goal"] and row["tags"] == ["hiring"]
    assert [step["prompt_template"] for step in row["steps"]] == ["Write up the offer for: {{goal}}"] * 2


def test_without_missions_read_a_key_is_refused(floor):
    assert _refused(floor, NO_MISSIONS, {"mission_id": floor.done, "name": "Hiring"}) == NEEDS_MISSIONS_READ


def test_a_running_mission_is_refused(floor):
    said = _refused(floor, SAVER, {"mission_id": floor.running, "name": "Hiring"})
    assert said == NOT_COMPLETED.format(state="running")


def test_another_workspaces_mission_is_not_found(floor):
    assert _refused(floor, SAVER, {"mission_id": floor.theirs, "name": "Hiring"}) == NOT_FOUND


def test_a_name_of_256_characters_is_refused(floor):
    _refused(floor, SAVER, {"mission_id": floor.done, "name": "n" * 256})


def test_a_step_prompt_longer_than_a_keys_playbook_step_is_refused(floor):
    from modules.tools.discovery.playbook_key_fields import KEY_PROMPT_CHARS

    _describe(floor.new_session, floor.done, "x" * (KEY_PROMPT_CHARS + 1))
    _refused(floor, SAVER, {"mission_id": floor.done, "name": "Hiring"})


def test_a_cards_number_names_the_mission_only_with_tasks_read(floor):
    assert _refused(floor, SAVER, {"mission_id": "#0101", "name": "Hiring"}) == NUMBER_NEEDS_TASKS
    reply, _ = _call(floor, WITH_TASKS, {"mission_id": "#0101", "name": "Hiring"})
    assert reply["isError"] is False, tool_text(reply)
    assert tool_json(reply)["task_count"] == 2 and _count(floor) == 1


def test_off_a_keys_turn_the_playbook_is_the_platforms_made_for_the_caller(floor):
    from modules.tools.discovery.handlers_mission_playbook import save_mission_as_playbook

    s = floor.new_session()
    try:
        answer = asyncio.run(save_mission_as_playbook(s, UUID(floor.ws), {"mission_id": floor.done, "name": "Chef"}))
    finally:
        s.close()
    assert answer["success"] is True
    row = _row(floor, answer["playbook_id"])
    assert (row["created_by"], row["created_by_user_id"]) == ("platform", None)


def test_the_words_a_user_reads_say_playbook(floor):
    from modules.tools.discovery.handlers_mission_playbook import save_mission_as_playbook

    empty = seed_mission(floor.new_session, floor.ws, "completed", card_seq=104)
    s = floor.new_session()
    try:
        made = asyncio.run(save_mission_as_playbook(s, UUID(floor.ws), {"mission_id": floor.done, "name": "Chef"}))
        refused = asyncio.run(save_mission_as_playbook(s, UUID(floor.ws), {"mission_id": empty, "name": "Nothing"}))
        description = s.execute(text("SELECT description FROM workflow_recipes WHERE id = :id"),
                                {"id": made["playbook_id"]}).scalar()
    finally:
        s.close()
    assert description == DEFAULT_DESCRIPTION.format(goal="Hire the new head chef 101")
    assert description == "Playbook created from Mission: Hire the new head chef 101"
    assert refused == {"success": False, "error": NO_TASKS} and NO_TASKS.endswith("into a Playbook")


def test_on_a_persons_chat_the_save_is_owner_only_and_its_card_names_the_mission(floor):
    from modules.tools.discovery import owner_only
    from modules.tools.discovery.card_question import READERS

    assert owner_only.is_owner_only(SAVE, {"mission_id": floor.done, "name": "Chef"})
    assert owner_only.VERBS[SAVE] == "save a mission as a playbook"
    s = floor.new_session()
    try:
        lines = READERS[SAVE](s, UUID(floor.ws), SAVE, {"mission_id": floor.done, "name": "Chef", "tags": ["hiring"]})
    finally:
        s.close()
    assert lines[0].startswith("- mission: 'Hire the new head chef 101'") and "0101" in lines[0]
    assert lines[1:] == ["- playbook: Chef", "- tags: hiring"]


def _agent(floor, workspace_id, name, status="active"):
    s = floor.new_session()
    try:
        agent = Agent(name=name, agent_type="custom", status=status, workspace_id=UUID(workspace_id))
        s.add(agent)
        s.commit()
        return agent.id
    finally:
        s.close()


def _staff(floor, *agent_ids):
    """Each step of the completed Mission, in order, assigned to the next of ``agent_ids``."""
    s = floor.new_session()
    try:
        for sequence, agent_id in enumerate(agent_ids, 1):
            s.execute(text("UPDATE orchestration_tasks SET assigned_agent_id = :a WHERE run_id = CAST(:r AS uuid) "
                           "AND sequence_number = :n"), {"a": agent_id, "r": floor.done, "n": sequence})
        s.commit()
    finally:
        s.close()


def _delete_agent(floor, agent_id):
    s = floor.new_session()
    try:
        s.execute(text("DELETE FROM agents WHERE id = :a"), {"a": agent_id})
        s.commit()
    finally:
        s.close()


def _saved(floor, name="Chef"):
    from modules.tools.discovery.handlers_mission_playbook import save_mission_as_playbook

    s = floor.new_session()
    try:
        answer = asyncio.run(save_mission_as_playbook(s, UUID(floor.ws), {"mission_id": floor.done, "name": name}))
    finally:
        s.close()
    assert answer["success"] is True, answer
    return answer


def test_the_steps_keep_their_agents_and_the_playbook_runs_with_no_edit(floor):
    from api.playbook_run_start import runnable_playbook
    from core.services.playbook_inputs import contract_of, missing_inputs, with_defaults

    cook, host = _agent(floor, floor.ws, "Cook"), _agent(floor, floor.ws, "Host")
    _staff(floor, cook, host)

    answer = _saved(floor)

    assert answer["steps_without_agent"] == []
    assert [step["agent_id"] for step in _row(floor, answer["playbook_id"])["steps"]] == [cook, host]
    s = floor.new_session()
    try:
        playbook = runnable_playbook(s, UUID(floor.ws), str(answer["playbook_id"]))
        contract = contract_of(playbook)
        assert missing_inputs(contract, with_defaults(contract, {})) == []
    finally:
        s.close()


@pytest.mark.parametrize("whose, status", [("ws", "inactive"), ("ws", "paused"), ("other", "active"),
                                           ("deleted", "active")])
def test_an_agent_that_is_not_active_here_is_not_kept_and_its_step_is_named(floor, whose, status):
    cook = _agent(floor, floor.ws, "Cook")
    gone = _agent(floor, floor.ws if whose == "deleted" else getattr(floor, whose), "Gone", status)
    _staff(floor, cook, gone)
    if whose == "deleted":
        _delete_agent(floor, gone)

    answer = _saved(floor)

    assert answer["steps_without_agent"] == [2]
    assert [step["agent_id"] for step in _row(floor, answer["playbook_id"])["steps"]] == [cook, None]


def test_steps_a_new_plan_replaced_are_left_out(floor):
    s = floor.new_session()
    try:
        s.execute(text("UPDATE orchestration_tasks SET state = 'skipped', failure_reason_code = 'replaced_by_replan' "
                       "WHERE run_id = CAST(:r AS uuid) AND sequence_number = 1"), {"r": floor.done})
        s.commit()
    finally:
        s.close()

    answer = _saved(floor)

    assert (answer["task_count"], answer["steps_without_agent"]) == (1, [1])
    assert [step["order"] for step in _row(floor, answer["playbook_id"])["steps"]] == [1]


def test_the_goal_fills_the_prompt_and_is_the_inputs_default(floor):
    from core.services.playbook_placeholders import fill_step_placeholders

    row = _row(floor, _saved(floor)["playbook_id"])

    goal = "Hire the new head chef 101"
    assert row["inputs"] == {"goal": {"type": "string", "required": True, "default": goal}}
    filled = fill_step_placeholders(row["steps"][0]["prompt_template"], {"goal": goal})
    assert filled == f"Write up the offer for: {goal}"


def _marked(goal, said):
    """``said`` as a saved step's prompt holds it, for a Mission with ``goal``."""
    from services.mission_to_playbook import extract_routine_template

    task = NS(id=1, sequence_number=1, agent_role=None, title=said, description=said, verification_criteria=None)
    return extract_routine_template([task], [], goal)["task_templates"][0]["description_pattern"]


@pytest.mark.parametrize("goal, said, marked", [
    ("report", "Write the report on reporting, report.", "Write the {{goal}} on reporting, {{goal}}."),
    ("cost (\\1)", "Cut cost (\\1) now", "Cut {{goal}} now"),
    ("", "Draft the offer", "Draft the offer"),
    ("   ", "Draft   the offer", "Draft   the offer"),
])
def test_the_goal_is_replaced_only_where_it_stands_alone(goal, said, marked):
    assert _marked(goal, said) == marked


def test_the_rest_route_answers_as_before(floor, monkeypatch):
    from api.missions import SaveAsRoutineRequest, save_as_routine

    monkeypatch.setattr("core.auth.principal.resolve_user_pk", lambda db, ctx: None)
    ctx = NS(workspace_id=UUID(floor.ws), user=NS(id="user_owner"))
    s = floor.new_session()
    try:
        saved = save_as_routine(UUID(floor.done), SaveAsRoutineRequest(name="Chef W4B route", tags=[" kitchen ", " "]), ctx, s)
    finally:
        s.close()
    assert (saved.template_id, saved.name, saved.task_count) == ("mission-chef-w4b-route", "Chef W4B route", 2)
    assert saved.steps_without_agent == [1, 2]  # the seeded Mission's steps were never staffed
    s = floor.new_session()
    try:
        row = s.execute(text("SELECT created_by, tags FROM workflow_recipes WHERE template_id = 'mission-chef-w4b-route'"))
        assert tuple(row.fetchone()) == ("user_owner", ["kitchen"])
    finally:
        s.close()
