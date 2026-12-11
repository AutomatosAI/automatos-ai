"""PRD-299 wave 4 (agents): a server key reads the agents' org chart, an agent's Mission history and its usage.

Through POST /api/v1/mcp with real keys, the real handlers and the real database:

- agents:read: platform_get_agent_org_chart lists the workspace's active agents with their reporting lines and
  the workspace's teams, the route's own chart; another workspace's agent is never on it;
- missions:read: platform_get_agent_mission_history gives the agent's Mission figures and its latest steps; the
  agent's name only with agents:read, and the tokens only with analytics:read; who started a Mission is never in
  it; another workspace's agent answers as one that is not there, and an id or a limit out of shape is refused;
- analytics:read: platform_get_agent_usage gives the stored totals by their documented names and the figures,
  never the stored blobs whole nor the in-process runtime; the name, status and model only with agents:read;
  an agent with no stored figures answers no score, as the performance route does;
- off a key's turn each handler answers whole, as the routes do;
- a key without the scope is refused each, in the gate's words.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.agent_read_args import LIMIT_RANGE, NOT_AN_ID, NOT_FOUND
from modules.tools.discovery.agent_usage_key_view import FIELDS as USAGE_ANSWER, USAGE_FIELDS
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text

CHART = "platform_get_agent_org_chart"
HISTORY = "platform_get_agent_mission_history"
USAGE = "platform_get_agent_usage"
AGENTS = ("mcp:connect", "agents:read")
MISSIONS = ("mcp:connect", "missions:read")
MISSIONS_NAMED = MISSIONS + ("agents:read", "analytics:read")
ANALYTICS = ("mcp:connect", "analytics:read")
ANALYTICS_NAMED = ANALYTICS + ("agents:read",)
OTHER = ("mcp:connect", "team:read")
TABLES = ("tool_execution_logs", "orchestration_runs", "teams", "agents", "sdk_api_keys")
OWNER = "user_mission_owner"
GOAL = "Open the second kitchen on the river"
METRICS = {"success_rate": 0.8, "total_tasks_executed": 10, "avg_execution_time_ms": 2500,
           "avg_tokens_per_task": 400}
STATS = {"total_tokens": 1200, "total_cost": 0.42, "total_requests": 6, "avg_tokens_per_request": 200,
         "last_used_at": "2026-12-01T09:00:00", "stored_note": "kept in the row"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _agent(s, ws, name, **fields):
    return s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, configuration, model_config, is_system_agent, "
        "reports_to_id, team, job_title, performance_metrics, model_usage_stats) VALUES (:n, :t, CAST(:w AS uuid), "
        "'active', CAST('{}' AS json), CAST(:m AS json), :s, :r, :team, :job, CAST(:p AS json), CAST(:u AS json)) "
        "RETURNING id"),
        {"n": name, "t": "system" if fields.get("system") else "custom", "w": ws, "s": bool(fields.get("system")),
         "m": json.dumps({"provider": "openrouter", "model_id": "openai/gpt-4o-mini", "temperature": 0.3}),
         "r": fields.get("reports_to"), "team": fields.get("team"), "job": fields.get("job"),
         "p": json.dumps(fields["metrics"]) if fields.get("metrics") else None,
         "u": json.dumps(fields["stats"]) if fields.get("stats") else None}).scalar()


def _mission(s, ws, agent):
    """A Mission with two steps of ``agent``'s: one verified (300 tokens), one failed (100 tokens)."""
    from core.models.orchestration import OrchestrationRun, OrchestrationTask

    run = OrchestrationRun(workspace_id=UUID(ws), goal=GOAL, state="running", created_by=OWNER)
    s.add(run)
    s.flush()
    s.add_all([
        OrchestrationTask(run_id=run.id, sequence_number=1, title="Find the site", state="verified",
                          assigned_agent_id=agent, tokens_used=300, completed_at=datetime.now(timezone.utc)),
        OrchestrationTask(run_id=run.id, sequence_number=2, title="Sign the lease", state="failed",
                          assigned_agent_id=agent, tokens_used=100),
    ])
    return str(run.id)


def _seed(new_session, ws, other):
    s = new_session()
    auto = _agent(s, ws, "Auto", system=True)
    chef = _agent(s, ws, "Head Chef", team="Kitchen", job="Runs the pass", metrics=METRICS, stats=STATS)
    cook = _agent(s, ws, "Line Cook", reports_to=chef, team="Kitchen")
    elsewhere = _agent(s, other, "Elsewhere Chef", metrics=METRICS, stats=STATS)
    s.execute(text("INSERT INTO teams (workspace_id, name, normalized_name) VALUES (CAST(:w AS uuid), 'Kitchen', "
                   "'kitchen')"), {"w": ws})
    run = _mission(s, ws, chef)
    _mission(s, other, elsewhere)
    s.commit()
    s.close()
    return {"auto": auto, "chef": chef, "cook": cook, "elsewhere": elsewhere, "run": run}


@pytest.fixture
def kitchen(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-w4-agents"), make_workspace(new_session, "prd299-w4-other")
    ids = _seed(new_session, ws, other)
    keys = {scopes: mint_server_key(new_session, ws, scopes)["key"]
            for scopes in (AGENTS, MISSIONS, MISSIONS_NAMED, ANALYTICS, ANALYTICS_NAMED, OTHER)}
    yield NS(ws=ws, other=other, ids=ids, keys=keys, client=route_client(monkeypatch), new_session=new_session)
    for each in (ws, other):
        drop_workspace(new_session, each, TABLES)


def _reply(kitchen, scopes, action, params=None):
    return call_tool(kitchen.client, kitchen.keys[scopes], "run_action", {"action": action, "params": params or {}})


def _done(kitchen, scopes, action, params=None):
    reply = _reply(kitchen, scopes, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _refused(kitchen, scopes, action, params=None):
    reply = _reply(kitchen, scopes, action, params)
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


def _off_a_keys_turn(kitchen, handler, params):
    s = kitchen.new_session()
    try:
        return asyncio.run(handler(s, UUID(kitchen.ws), params))
    finally:
        s.close()


def _by_id(node):
    return node["id"]


# ── platform_get_agent_org_chart ──────────────────────────────────────────────


def test_a_key_reads_the_org_chart_the_route_draws(kitchen):
    from services.agent_org_chart import org_chart

    answer = _done(kitchen, AGENTS, CHART)
    ids = kitchen.ids
    by_id = {node["id"]: node for node in answer["nodes"]}
    assert set(by_id) == {ids["auto"], ids["chef"], ids["cook"]}
    assert by_id[ids["cook"]]["reports_to_id"] == ids["chef"] and by_id[ids["chef"]]["reports_to_id"] == ids["auto"]
    assert by_id[ids["chef"]]["direct_reports_count"] == 1 and by_id[ids["chef"]]["job_title"] == "Runs the pass"
    assert {"from": ids["chef"], "to": ids["cook"]} in answer["edges"] and answer["teams"] == ["Kitchen"]
    s = kitchen.new_session()
    try:
        drawn = json.loads(json.dumps(org_chart(s, UUID(kitchen.ws))))
    finally:
        s.close()
    assert sorted(answer["nodes"], key=_by_id) == sorted(drawn["nodes"], key=_by_id)
    assert answer["teams"] == drawn["teams"]
    assert "Elsewhere" not in json.dumps(answer)


# ── platform_get_agent_mission_history ────────────────────────────────────────


def test_a_key_reads_an_agents_mission_figures_without_its_name_or_tokens_unless_it_holds_their_scopes(kitchen):
    chef = kitchen.ids["chef"]
    bare = _done(kitchen, MISSIONS, HISTORY, {"agent_id": chef})
    assert (bare["agent_id"], bare["tasks_completed"], bare["failure_rate"]) == (chef, 1, 0.5)
    assert "agent_name" not in bare and "avg_tokens_per_task" not in bare
    steps = bare["recent_missions"]
    assert {step["task_title"] for step in steps} == {"Find the site", "Sign the lease"}
    assert all("tokens_used" not in step for step in steps) and steps[0]["goal"] == GOAL
    named = _done(kitchen, MISSIONS_NAMED, HISTORY, {"agent_id": chef, "limit": 1})
    assert (named["agent_name"], named["avg_tokens_per_task"], len(named["recent_missions"])) == ("Head Chef", 300, 1)
    assert "tokens_used" in named["recent_missions"][0]
    assert OWNER not in json.dumps([bare, named])


def test_a_mission_history_out_of_shape_or_of_another_workspace_is_refused(kitchen):
    chef = kitchen.ids["chef"]
    assert _refused(kitchen, MISSIONS, HISTORY, {"agent_id": kitchen.ids["elsewhere"]}) == NOT_FOUND
    assert _refused(kitchen, MISSIONS, HISTORY, {"agent_id": f"{chef}.0"}) == NOT_AN_ID.format(said=f"{chef}.0")
    assert _refused(kitchen, MISSIONS, HISTORY, {"agent_id": chef, "limit": 11}) == LIMIT_RANGE.format(most=10)


def test_off_a_keys_turn_the_mission_history_answers_whole(kitchen):
    from modules.tools.discovery.handlers_agent_history import get_agent_mission_history

    answer = _off_a_keys_turn(kitchen, get_agent_mission_history, {"agent_id": kitchen.ids["chef"]})
    assert (answer["agent_name"], answer["avg_tokens_per_task"]) == ("Head Chef", 300)
    assert {step["tokens_used"] for step in answer["recent_missions"]} == {300, 100}


# ── platform_get_agent_usage ──────────────────────────────────────────────────


def test_a_key_reads_an_agents_usage_by_the_documented_names_only(kitchen):
    answer = _done(kitchen, ANALYTICS, USAGE, {"agent_id": kitchen.ids["chef"]})
    assert {*USAGE_ANSWER, "usage_stats"} <= set(answer) <= {*USAGE_ANSWER, "usage_stats", "success"}
    assert tuple(answer["usage_stats"]) == USAGE_FIELDS and answer["usage_stats"]["total_tokens"] == 1200
    assert (answer["overall_score"], answer["success_rate"], answer["total_tasks"]) == (80, 80.0, 10)
    assert "stored_note" not in tool_text(_reply(kitchen, ANALYTICS, USAGE, {"agent_id": kitchen.ids["chef"]}))
    named = _done(kitchen, ANALYTICS_NAMED, USAGE, {"agent_id": kitchen.ids["chef"]})
    assert (named["agent_name"], named["status"]) == ("Head Chef", "active")
    assert named["current_model"]["model_id"] == "openai/gpt-4o-mini"
    assert {"raw_performance_metrics", "raw_model_stats", "runtime", "llm_info"}.isdisjoint(named)


def test_an_agent_with_no_stored_figures_answers_no_score(kitchen):
    answer = _done(kitchen, ANALYTICS, USAGE, {"agent_id": kitchen.ids["cook"]})
    assert answer["overall_score"] is None and answer["total_tasks"] == 0


def test_the_performance_route_gives_no_score_for_an_agent_with_no_figures():
    from services.agent_usage_view import performance_of

    agent = NS(name="Line Cook", status="active", performance_metrics=None, model_usage_stats=None)
    answer = performance_of(7, agent, {})
    assert answer["overall_score"] is None and answer["success_rate"] == 0 and answer["total_tasks"] == 0


def test_figures_with_no_success_rate_count_no_task_as_completed():
    from services.agent_usage_view import performance_of

    agent = NS(name="Line Cook", status="active", performance_metrics={"total_tasks_executed": 4},
               model_usage_stats=None)
    answer = performance_of(7, agent, {})
    assert (answer["overall_score"], answer["success_rate"]) == (0, 0)
    assert (answer["total_tasks"], answer["completed_tasks"], answer["failed_tasks"]) == (4, 0, 4)


def test_off_a_keys_turn_the_usage_answers_whole(kitchen, monkeypatch):
    import api.agent_endpoints as endpoints
    from modules.tools.discovery.handlers_agent_history import get_agent_usage

    class Factory:
        async def get_agent_status(self, agent_id):
            return {"status": "active", "runtime": {"busy": False}, "llm": {"model": "gpt-4o-mini"}}

    monkeypatch.setattr(endpoints, "get_agent_factory", lambda: Factory())
    answer = _off_a_keys_turn(kitchen, get_agent_usage, {"agent_id": kitchen.ids["chef"]})
    assert answer["raw_model_stats"]["stored_note"] == "kept in the row"
    assert answer["runtime"] == {"busy": False} and answer["agent_name"] == "Head Chef"


def test_a_usage_of_another_workspaces_agent_is_refused(kitchen):
    assert _refused(kitchen, ANALYTICS, USAGE, {"agent_id": kitchen.ids["elsewhere"]}) == NOT_FOUND


# ── scopes ───────────────────────────────────────────────────────────────────


def test_a_key_without_the_scope_is_refused_each_read(kitchen):
    chef = kitchen.ids["chef"]
    for action, params in ((CHART, {}), (HISTORY, {"agent_id": chef}), (USAGE, {"agent_id": chef})):
        assert _refused(kitchen, OTHER, action, params) == SERVER_KEY_REFUSAL, action
    assert _refused(kitchen, AGENTS, HISTORY, {"agent_id": chef}) == SERVER_KEY_REFUSAL
    assert _refused(kitchen, MISSIONS, USAGE, {"agent_id": chef}) == SERVER_KEY_REFUSAL


def test_the_handler_table_holds_each_read():
    from modules.tools.discovery import handlers_agent_history as handlers
    from modules.tools.discovery.route_handlers_agents_b import HANDLERS

    assert HANDLERS[CHART] is handlers.get_agent_org_chart
    assert HANDLERS[HISTORY] is handlers.get_agent_mission_history
    assert HANDLERS[USAGE] is handlers.get_agent_usage
