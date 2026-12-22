"""PRD-299 US-103 (Playbooks): a server key holding playbooks:read reads its workspace's Playbooks over MCP.

No keyed REST route reads Playbooks, so the bar is the owner's view, less what no key reads. Through
POST /api/v1/mcp:

- platform_list_playbooks and platform_get_playbook answer the owner's view: the steps' prompts, the tags
  and each timer; another workspace's Playbook is never listed or read;
- platform_get_playbook_execution answers a run's results (its final output, each step's preview) and why
  it stopped: a run that stopped to ask the owner reads as the run stores it, its question included (the
  question is the run's own record, and its card carries the same words for tasks:read); a run's card
  number, and finding a run by it, come only with tasks:read as well (a card is the board's);
- a key without playbooks:read is listed none of them and is refused each;
- a widget turn holding playbooks:read keeps the visitor's view.

The patterns are tests/test_prd299_w1_key_reads_tasks.py (the route, real keys, the second workspace) and
tests/test_prd299_w1_server_key_surface.py (the Playbook rows, seeded as it seeds them).
"""
from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta, timezone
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

PLAYBOOKS = ("mcp:connect", "playbooks:read")
PRIVATE = "£42k"
QUESTION = "Is the ceiling 51k?"
TABLES = ("tool_execution_logs", "board_tasks", "recipe_executions", "workflow_recipes", "sdk_api_keys")
OFFERED = ("platform_get_playbook", "platform_get_playbook_execution", "platform_list_playbooks")
CRON = {"type": "cron", "cron_expression": "0 9 * * 1-5", "timezone": "Europe/Lisbon", "enabled": True}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _run(ws, playbook_id, status, *, at, **fields):
    from core.models.core import RecipeExecution

    return RecipeExecution(execution_id=f"exec-prd299-{uuid.uuid4().hex[:10]}", recipe_id=playbook_id,
                           workspace_id=ws, status=status, current_step=1, attempt_count=1, triggered_by="prd299",
                           started_at=at, **fields)


def _seed(new_session, ws, name="Offer letters"):
    """A Playbook with a timer and three runs: one done (its card #0012), one waiting on the owner's
    answer, one the owner dismissed."""
    from core.models.core import WorkflowTemplate

    s = new_session()
    playbook = WorkflowTemplate(template_id=f"prd299-{uuid.uuid4().hex[:10]}", name=name, description="Drafts offers",
                                workspace_id=ws, template_definition={"steps": []}, tags=["hr"], created_by="prd299",
                                steps=[{"order": 1, "prompt_template": f"Offer {PRIVATE}"}], schedule_config=CRON)
    s.add(playbook)
    s.flush()
    now = datetime.now(timezone.utc)
    done = _run(ws, playbook.id, "completed", at=now - timedelta(minutes=3),
                output_data={"final_output": f"Dear chef, {PRIVATE}"},
                step_results=[{"order": 1, "agent_name": "Recruiter", "status": "completed",
                               "output_preview": f"Dear chef, {PRIVATE}"}])
    waiting = _run(ws, playbook.id, "failed", at=now - timedelta(minutes=2), error_message=f"Needs you: {QUESTION}",
                   execution_metadata={"needs_owner": {"step": 1, "card_id": 0}},
                   step_results=[{"order": 1, "status": "completed", "output_preview": f"NEEDS YOU: {QUESTION}"}])
    dismissed = _run(ws, playbook.id, "cancelled", at=now - timedelta(minutes=1),
                     error_message=f"Dismissed by the owner: {QUESTION}",
                     execution_metadata={"needs_owner": {"step": 1, "dismissed_at": now.isoformat()}})
    s.add_all([done, waiting, dismissed])
    s.flush()
    s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, status, priority, source_type, source_id, workspace_seq, "
        "created_by_type, created_by_id) VALUES (CAST(:w AS uuid), :t, 'done', 'medium', 'recipe', :e, 12, "
        "'api_key', 'sdk:test')"), {"w": str(ws), "t": f"{name} run", "e": done.execution_id})
    ids = {"playbook": playbook.id, "done": done.execution_id, "waiting": waiting.execution_id,
           "dismissed": dismissed.execution_id}
    s.commit()
    s.close()
    return ids


@pytest.fixture
def shelf(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-playbooks"), make_workspace(new_session, "prd299-playbooks-other")
    ids, elsewhere = _seed(new_session, UUID(ws)), _seed(new_session, UUID(other), name="Elsewhere offers")
    key = mint_server_key(new_session, ws, PLAYBOOKS)
    yield {"ws": ws, "ids": ids, "elsewhere": elsewhere, "key": key["key"], "client": route_client(monkeypatch),
           "new_session": new_session}
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _call(shelf, name, arguments=None, key=None):
    reply = call_tool(shelf["client"], key or shelf["key"], name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _run_action(shelf, name, params=None, key=None):
    return _call(shelf, "run_action", {"action": name, "params": params or {}}, key=key)


def test_a_key_lists_and_reads_its_playbooks_as_the_owner_does(shelf):
    listed = _call(shelf, "platform_list_playbooks")
    assert [row["name"] for row in listed["playbooks"]] == ["Offer letters"] and listed["count"] == 1
    row = listed["playbooks"][0]
    assert row["tags"] == ["hr"] and row["step_count"] == 1 and row["timer"]["cron"] == CRON["cron_expression"]
    playbook = _run_action(shelf, "platform_get_playbook", {"playbook_id": shelf["ids"]["playbook"]})["playbook"]
    assert playbook["steps"][0]["prompt_preview"] == f"Offer {PRIVATE}" and playbook["total_executions"] == 3
    assert playbook["timer"]["timezone"] == "Europe/Lisbon"
    assert _call(shelf, "platform_get_playbook", {"playbook_name": "Offer letters"})["playbook"]["id"] == \
        shelf["ids"]["playbook"]
    assert "Elsewhere" not in str((listed, playbook))


def test_another_workspaces_playbook_and_runs_are_never_read(shelf):
    for name, params in (("platform_get_playbook", {"playbook_id": shelf["elsewhere"]["playbook"]}),
                         ("platform_get_playbook", {"playbook_name": "Elsewhere offers"}),
                         ("platform_get_playbook_execution", {"execution_id": shelf["elsewhere"]["done"]}),
                         ("platform_get_playbook_execution", {"playbook_id": shelf["elsewhere"]["playbook"]})):
        said = tool_text(call_tool(shelf["client"], shelf["key"], name, params))
        assert "Elsewhere" not in said and PRIVATE not in said, (name, params)
        # Their run's id comes back only where the key itself sent it.
        assert "execution_id" in params or shelf["elsewhere"]["done"] not in said, (name, params)


def test_another_workspaces_run_answers_as_a_run_that_does_not_exist(shelf):
    """Word for word, apart from the id the key sent: the answer does not say the run is anyone's."""
    def answer(execution_id):
        reply = call_tool(shelf["client"], shelf["key"], "platform_get_playbook_execution",
                          {"execution_id": execution_id})
        return reply["isError"], tool_text(reply).replace(execution_id, "<the id sent>")

    theirs, no_such_run = answer(shelf["elsewhere"]["done"]), answer("exec-prd299-0000000000")
    assert theirs == no_such_run and theirs[0] is True


def test_a_key_reads_a_runs_results_and_its_card_only_with_tasks_read(shelf):
    run = _call(shelf, "platform_get_playbook_execution", {"execution_id": shelf["ids"]["done"]})["execution"]
    assert run["final_output"] == f"Dear chef, {PRIVATE}" and run["status"] == "completed"
    assert run["step_results"][0]["output_preview"] == f"Dear chef, {PRIVATE}" and "number" not in run
    by_card = call_tool(shelf["client"], shelf["key"], "platform_get_playbook_execution", {"execution_id": "#0012"})
    assert PRIVATE not in tool_text(by_card)

    board_key = mint_server_key(shelf["new_session"], shelf["ws"], PLAYBOOKS + ("tasks:read",))["key"]
    numbered = _run_action(shelf, "platform_get_playbook_execution", {"execution_id": "#0012"}, key=board_key)
    assert numbered["execution"]["execution_id"] == shelf["ids"]["done"] and numbered["execution"]["number"] == "#0012"


def test_a_key_reads_why_a_run_stopped_with_the_question_it_put_to_the_owner(shelf):
    """The question is the run's own record: the key that reads the run reads it as the run stores it, in
    the run's error and in the step that asked. Nothing over this route answers it."""
    waiting = _run_action(shelf, "platform_get_playbook_execution",
                          {"execution_id": shelf["ids"]["waiting"], "step": 1})["execution"]
    assert waiting["error_message"] == f"Needs you: {QUESTION}"
    assert waiting["step_results"][0]["output_preview"] == f"NEEDS YOU: {QUESTION}"
    assert waiting["step_output"]["output_preview"] == f"NEEDS YOU: {QUESTION}"
    runs = _call(shelf, "platform_get_playbook_execution", {"playbook_id": shelf["ids"]["playbook"]})["executions"]
    errors = {run["execution_id"]: run["error_message"] for run in runs}
    assert errors == {shelf["ids"]["done"]: None, shelf["ids"]["waiting"]: f"Needs you: {QUESTION}",
                      shelf["ids"]["dismissed"]: f"Dismissed by the owner: {QUESTION}"}


def test_a_key_without_playbooks_read_is_listed_none_and_refused_each(shelf):
    key = mint_server_key(shelf["new_session"], shelf["ws"], ("mcp:connect", "tasks:read"))["key"]
    listed = {tool["name"] for tool in list_tools(shelf["client"], key, list_all=True)}
    assert listed and not listed & set(OFFERED)
    for name in OFFERED:
        params = {"playbook_id": shelf["ids"]["playbook"]}
        by_name = call_tool(shelf["client"], key, name, params)
        via_run = call_tool(shelf["client"], key, "run_action", {"action": name, "params": params})
        for reply in (by_name, via_run):
            assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), name


def test_a_widget_turn_with_playbooks_read_keeps_the_visitors_view(new_session, shelf):
    """Stays as it was: a widget turn's view does not change."""
    from core.security.surface import WIDGET, turn_surface
    from modules.tools.discovery import handlers_playbooks as playbooks

    s = new_session()
    ws = UUID(shelf["ws"])
    try:
        with turn_surface(WIDGET, ("chat", "playbooks:read")):
            listed = asyncio.run(playbooks.list_playbooks(s, ws, {}))
            one = asyncio.run(playbooks.get_playbook(s, ws, {"playbook_id": shelf["ids"]["playbook"]}))
            run = asyncio.run(playbooks.get_playbook_execution(s, ws, {"execution_id": shelf["ids"]["done"]}))
    finally:
        s.close()
    visitor = {"id", "name", "description", "step_count", "created_at"}
    assert [set(row) for row in listed["playbooks"]] == [visitor] and set(one["playbook"]) == visitor
    assert set(run["execution"]) == {"execution_id", "playbook_id", "status", "current_step", "started_at",
                                     "completed_at"}
    assert PRIVATE not in str((listed, one, run))
