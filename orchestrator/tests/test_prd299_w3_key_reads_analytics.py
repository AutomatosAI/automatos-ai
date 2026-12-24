"""PRD-299 US-301 (analytics): a server key holding analytics:read reads its workspace's numbers over MCP.

The analytics actions count, sum and average the workspace's model calls (``llm_usage``), runs
(``workflow_executions``) and, for the success rate, Missions (``orchestration_runs``, PRD-315 3.2); an answer
carries no team and no person. Through POST /api/v1/mcp:

- each of the fourteen actions answers the key's own workspace's numbers, and another workspace's model,
  agent or agent type never appears in an answer;
- platform_workspace_stats counts only the documents the key can read (no team limits them, no person keeps
  them); every other caller counts every document, as before;
- platform_get_agent_ranking names an agent and gives its type only to a key that also holds agents:read;
  otherwise each row is the agent's id and its numbers; every other caller reads the names, as before;
- platform_get_error_rates gives its rates by agent type only to a key that also holds agents:read; otherwise one
  overall entry (analytics_key_reads.ALL_AGENT_TYPES), its runs summed over every type and its rate worked out from
  the sums; every other caller reads the rates by type, as before;
- platform_fleet_status gives an agent's cost to a key holding agents:read only where it also holds
  analytics:read;
- a key without analytics:read is listed none of them and is refused each.

The pattern is tests/test_prd299_w1_key_reads_agents.py (the route, real keys, the second workspace).
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.analytics_key_reads import ALL_AGENT_TYPES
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

ANALYTICS = ("mcp:connect", "analytics:read")
ANALYTICS_AND_AGENTS = ("mcp:connect", "analytics:read", "agents:read")
AGENTS = ("mcp:connect", "agents:read")
TABLES = ("tool_execution_logs", "orchestration_runs", "workflow_executions", "llm_usage", "documents", "agents",
          "sdk_api_keys")
OWN_TYPE, OWN_MODEL = "recruiting", "own-model"
SECOND_TYPE = "writing"
ELSEWHERE = "elsewhere"  # every name, model and type seeded in the other workspace carries it
RUN_SECONDS = 120
TIMED = "platform_get_bottlenecks"  # its answer says when it was read
ACTIONS = {  # each action, with the parameters it declares
    "platform_get_llm_usage": {"period": "30d"},
    "platform_get_cost_breakdown": {"days": 30, "group_by": "agent"},
    "platform_workspace_stats": {"period": "7d"},
    "platform_get_success_rate": {},
    "platform_get_completion_time": {},
    "platform_get_error_rates": {"days": 30},
    "platform_get_queue_depth": {},
    "platform_get_efficiency_score": {},
    "platform_get_cost_per_execution": {"days": 30},
    "platform_get_peak_hours": {"days": 30},
    "platform_get_bottlenecks": {},
    "platform_get_predictive_alerts": {"threshold": 0},
    "platform_get_agent_ranking": {"limit": 10},
    "platform_get_sla_compliance": {"days": 30},
}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _now():
    """Naive UTC, as llm_usage.created_at and workflow_executions.started_at are stored."""
    return datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(minutes=10)


def _agent(s, ws, name, agent_type, status="active"):
    return s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status) VALUES (:n, :t, CAST(:w AS uuid), :s) "
        "RETURNING id"), {"n": name, "t": agent_type, "w": ws, "s": status}).scalar()


def _usage(s, ws, agent, model, rows, cost):
    for number in range(rows):
        s.execute(text(
            "INSERT INTO llm_usage (workspace_id, model_id, provider, tier, agent_id, execution_id, request_type, "
            "input_tokens, output_tokens, total_tokens, input_cost, output_cost, total_cost, created_at) VALUES "
            "(CAST(:w AS uuid), :m, :p, 'direct', :a, :e, 'chat', 40, 60, 100, :ic, :oc, :tc, :at)"),
            {"w": ws, "m": model, "p": f"{model}-provider", "a": agent, "e": f"{model}-run-{number}",
             "ic": cost * 0.4, "oc": cost * 0.6, "tc": cost, "at": _now()})


def _runs(s, ws, agent, completed, failed, pending, seconds=RUN_SECONDS):
    from core.models import WorkflowExecution

    started = _now()
    plan = [("completed", started + timedelta(seconds=seconds))] * completed
    plan += [("failed", None)] * failed + [("pending", None)] * pending
    s.add_all([WorkflowExecution(workspace_id=UUID(ws), agent_id=agent, status=status, started_at=started,
                                 completed_at=done) for status, done in plan])


def _missions(s, ws, *states):
    from core.models.orchestration import OrchestrationRun

    s.add_all([OrchestrationRun(workspace_id=UUID(ws), goal="Fill the open roles", state=state, config={},
                                created_by="user_owner", plan={"tasks": []}) for state in states])


def _documents(s, ws, visibilities):
    from core.models import Document

    s.add_all([Document(workspace_id=UUID(ws), filename=f"doc-{n}.md", original_filename=f"doc-{n}.md",
                        status="completed", team_access=teams, is_shared=shared)
               for n, (teams, shared) in enumerate(visibilities)])


def _seed_own(new_session, ws):
    """One recruiter; two model calls of 100 tokens and $0.25 each; five runs: three of two minutes, one
    failed, one pending; five Missions: three completed, one failed, one running; three documents: one shared, one
    a team's, one a person's."""
    s = new_session()
    recruiter = _agent(s, ws, "Recruiter", OWN_TYPE)
    _usage(s, ws, recruiter, OWN_MODEL, rows=2, cost=0.25)
    _runs(s, ws, recruiter, completed=3, failed=1, pending=1)
    _missions(s, ws, "completed", "completed", "completed", "failed", "running")
    _documents(s, ws, [([], True), (["finance"], True), ([], False)])
    s.commit()
    s.close()
    return recruiter


def _seed_elsewhere(new_session, ws):
    """Another workspace's busier, costlier and slower floor, so any of its rows would move a number."""
    s = new_session()
    agent = _agent(s, ws, f"{ELSEWHERE} Recruiter", f"{ELSEWHERE}-type")
    _agent(s, ws, f"{ELSEWHERE} Idle", f"{ELSEWHERE}-type", status="inactive")
    _usage(s, ws, agent, f"{ELSEWHERE}-model", rows=3, cost=7.0)
    _runs(s, ws, agent, completed=1, failed=4, pending=2, seconds=600)
    _missions(s, ws, "completed", "failed", "failed")
    _documents(s, ws, [([], True)])
    s.commit()
    s.close()
    return agent


@pytest.fixture
def floor(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-analytics"), make_workspace(new_session, "prd299-analytics-other")
    recruiter, elsewhere = _seed_own(new_session, ws), _seed_elsewhere(new_session, other)
    key = mint_server_key(new_session, ws, ANALYTICS)
    yield {"ws": ws, "recruiter": recruiter, "elsewhere": elsewhere, "key": key["key"],
           "client": route_client(monkeypatch), "new_session": new_session}
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _call(floor, name, params, key=None):
    reply = call_tool(floor["client"], key or floor["key"], name, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _run(floor, name, params, key=None):
    return _call(floor, "run_action", {"action": name, "params": params}, key=key)


def _answers(floor):
    """Each action's answer to the analytics key: by its own name, and through run_action alike (the
    bottlenecks' answer carries the time it was read, so it is compared by what it found)."""
    answers = {name: _call(floor, name, params) for name, params in ACTIONS.items()}
    for name, params in ACTIONS.items():
        again = _run(floor, name, params)
        if name == TIMED:
            again, first = again["bottlenecks"], answers[name]["bottlenecks"]
            assert again == first, name
            continue
        assert again == answers[name], name
    return answers


def test_a_key_is_listed_every_analytics_read(floor):
    listed = {tool["name"] for tool in list_tools(floor["client"], floor["key"], list_all=True)}
    assert set(ACTIONS) <= listed


def test_a_key_reads_its_own_workspaces_usage_and_cost_and_never_anothers(floor):
    answers = _answers(floor)
    usage = answers["platform_get_llm_usage"]
    assert (usage["total_requests"], usage["total_tokens"]) == (2, 200)
    assert [(row["key"], row["request_count"], row["total_tokens"]) for row in usage["groups"]] == [
        (f"{OWN_MODEL}@{OWN_MODEL}-provider", 2, 200)]
    cost = answers["platform_get_cost_breakdown"]
    assert cost["total_cost"] == 0.5 and cost["plan_requests"] == 0
    assert [(row["agent"], row["requests"], row["billing"]) for row in cost["breakdown"]] == [
        (str(floor["recruiter"]), 2, "metered")]
    stats = answers["platform_workspace_stats"]
    assert stats["usage"] == {"total_requests": 2, "total_tokens": 200, "total_cost": 0.5}
    assert [row["model"] for row in stats["top_models"]] == [OWN_MODEL]
    assert [row["agent_id"] for row in stats["top_agents"]] == [floor["recruiter"]]
    per_run = answers["platform_get_cost_per_execution"]
    assert sum(day["total_executions"] for day in per_run["monthly_data"]) == 2
    assert round(sum(day["total_cost"] for day in per_run["monthly_data"]), 4) == 0.5
    assert sum(hour["api_calls"] for hour in answers["platform_get_peak_hours"]["hourly_pattern"]) == 2
    alerts = answers["platform_get_predictive_alerts"]["predictive_alerts"]
    assert [(alert["type"], alert["current_usage"]) for alert in alerts] == [("agent_capacity", 100.0)]
    assert ELSEWHERE not in str(answers).lower()


def test_a_key_reads_its_own_workspaces_runs_and_never_anothers(floor):
    answers = _answers(floor)
    success = answers["platform_get_success_rate"]
    # Of the finished Missions, three of four completed; the one still running is in the count and not the rate.
    assert (success["value"], success["total_executions"], success["finished_executions"],
            success["successful_executions"]) == (75.0, 5, 4, 3)
    assert answers["platform_get_completion_time"]["value"] == RUN_SECONDS / 60
    assert answers["platform_get_error_rates"]["error_rates"] == {ALL_AGENT_TYPES: {
        "error_rate": 20.0, "total_executions": 5, "failed_executions": 1, "status": "critical"}}
    assert answers["platform_get_queue_depth"]["total_pending"] == 1
    efficiency = answers["platform_get_efficiency_score"]
    # Of the finished runs, three of four completed; the one still waiting lowers no rate.
    assert efficiency["breakdown"] == {"agent_efficiency": 100.0, "workflow_efficiency": 75.0}
    found = answers["platform_get_bottlenecks"]["bottlenecks"]
    assert [(row["type"], row["current_value"]) for row in found] == [("execution_failures", 20.0)]
    sla = answers["platform_get_sla_compliance"]["sla_metrics"]
    assert (sla["task_completion"]["current_rate"], sla["task_completion"]["failed_tasks"]) == (75.0, 1)
    assert sla["response_time"]["current_average"] == float(RUN_SECONDS)
    ranking = answers["platform_get_agent_ranking"]
    assert [row["agent_id"] for row in ranking["agent_rankings"]] == [floor["recruiter"]]
    assert ranking["total_agents"] == 1
    assert ELSEWHERE not in str(answers).lower()


def test_a_key_counts_only_the_documents_it_can_read_and_the_owner_counts_all(floor, new_session):
    stats = _call(floor, "platform_workspace_stats", {"period": "7d"})
    assert stats["resources"] == {"agents": 1, "documents": 1}
    from modules.tools.discovery import handlers_analytics as analytics

    s = new_session()
    try:
        owners = asyncio.run(analytics.workspace_stats(s, UUID(floor["ws"]), {"period": "7d"}))
    finally:
        s.close()
    assert owners["resources"] == {"agents": 1, "documents": 3}


def test_the_ranking_names_an_agent_only_for_a_key_that_reads_agents(floor, new_session):
    unnamed = _call(floor, "platform_get_agent_ranking", {"limit": 10})
    row = unnamed["agent_rankings"][0]
    assert (row["agent_id"], row["success_rate"], row["tasks_completed"], row["rank"]) == (
        floor["recruiter"], 75.0, 3, 1)
    assert "name" not in row and "agent_type" not in row
    assert unnamed["top_performer"] == row and "Recruiter" not in str(unnamed) and OWN_TYPE not in str(unnamed)

    both = mint_server_key(new_session, floor["ws"], ANALYTICS_AND_AGENTS)["key"]
    named = _call(floor, "platform_get_agent_ranking", {"limit": 10}, key=both)["agent_rankings"][0]
    assert (named["agent_id"], named["name"], named["agent_type"]) == (floor["recruiter"], "Recruiter", OWN_TYPE)
    # Asked by name, a key that does not read agents is ranked by the default: the order says nothing of a name.
    by_name = {"limit": 10, "metric": "name"}
    assert _call(floor, "platform_get_agent_ranking", by_name)["ranked_by"] == "performance_score"
    from modules.tools.discovery import handlers_analytics_enhanced as enhanced

    # A key that reads agents is refused a ranking by name, as every other caller is: a name is not a metric.
    refused = call_tool(floor["client"], both, "platform_get_agent_ranking", by_name)
    assert refused["isError"] is True and enhanced.UNKNOWN_RANKING_METRIC in tool_text(refused)

    s = new_session()
    try:
        owners = asyncio.run(enhanced.get_agent_ranking(s, UUID(floor["ws"]), {"limit": 10}))
    finally:
        s.close()
    assert (owners["agent_rankings"][0]["name"], owners["top_performer"]["agent_type"]) == ("Recruiter", OWN_TYPE)


def _a_writer(new_session, ws):
    """A second agent type in the key's own workspace: one writer, five runs, three of them failed."""
    s = new_session()
    writer = _agent(s, ws, "Writer", SECOND_TYPE)
    _runs(s, ws, writer, completed=2, failed=3, pending=0)
    s.commit()
    s.close()


def test_the_error_rates_name_an_agent_type_only_for_a_key_that_reads_agents(floor, new_session):
    _a_writer(new_session, floor["ws"])
    # Ten runs over both types, four failed: 40% is worked out from the sums, not from the two types' rates.
    overall = _call(floor, "platform_get_error_rates", {"days": 30})["error_rates"]
    assert overall == {ALL_AGENT_TYPES: {
        "error_rate": 40.0, "total_executions": 10, "failed_executions": 4, "status": "critical"}}
    assert _run(floor, "platform_get_error_rates", {"days": 30})["error_rates"] == overall
    by_type = {OWN_TYPE: {"error_rate": 20.0, "total_executions": 5, "failed_executions": 1, "status": "critical"},
               SECOND_TYPE: {"error_rate": 60.0, "total_executions": 5, "failed_executions": 3, "status": "critical"}}
    both = mint_server_key(new_session, floor["ws"], ANALYTICS_AND_AGENTS)["key"]
    assert _call(floor, "platform_get_error_rates", {"days": 30}, key=both)["error_rates"] == by_type

    from modules.tools.discovery import handlers_analytics_enhanced as enhanced

    s = new_session()
    try:
        owners = asyncio.run(enhanced.get_error_rates(s, UUID(floor["ws"]), {"days": 30}))
    finally:
        s.close()
    assert owners["error_rates"] == by_type


def test_the_fleet_gives_an_agents_cost_only_to_a_key_that_reads_analytics(floor, new_session):
    with_cost = mint_server_key(new_session, floor["ws"], ANALYTICS_AND_AGENTS)["key"]
    without = mint_server_key(new_session, floor["ws"], AGENTS)["key"]
    costed = _call(floor, "platform_fleet_status", {}, key=with_cost)["lines"]
    plain = _call(floor, "platform_fleet_status", {}, key=without)["lines"]
    assert [line for line in costed if line.startswith("Recruiter — ")][0].endswith("200 tok / $0.50")
    assert [line for line in plain if line.startswith("Recruiter — ")][0].endswith("cost n/a")
    assert ELSEWHERE not in str(costed).lower()


def test_a_key_without_analytics_read_is_listed_none_and_refused_each(floor, new_session):
    key = mint_server_key(new_session, floor["ws"], AGENTS)["key"]
    listed = {tool["name"] for tool in list_tools(floor["client"], key, list_all=True)}
    assert listed and not listed & set(ACTIONS)
    for name, params in ACTIONS.items():
        by_name = call_tool(floor["client"], key, name, params)
        via_run = call_tool(floor["client"], key, "run_action", {"action": name, "params": params})
        for reply in (by_name, via_run):
            assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), name
