"""PRD-299 wave 4 (sites-a): the LLM analytics routes' reads, as actions a server key holding analytics:read calls.

Through POST /api/v1/mcp with real keys, over one workspace's model calls (every kind of work that spends, two
agents, a free and a paid route, a sync copy of OpenRouter's report) beside another workspace's costlier calls:

- platform_get_llm_summary, platform_get_model_comparison, platform_get_cost_projections and
  platform_get_cost_recommendations answer what GET /api/analytics/llm/summary, /comparison, /projections and
  /recommendations answer for the same rows (both call services.llm_usage), never another workspace's and never
  the sync copy; a suggestion names its agent by id, never by name;
- platform_get_llm_usage groups by period and grouping as GET /api/analytics/llm/usage does, reads ``days`` (the
  older look-back) when no period is named, and refuses an unknown period; on a key's turn an agent row has no
  name without agents:read, and a run's id is kept only for a key that reads that run's category (every chat
  and session folded into its kind); off a key's turn it reads every id;
- platform_get_cost_breakdown grouped by day_and_route answers GET /api/analytics/llm/costs/daily-by-model's
  series, reads a look-back past its maximum as the maximum (read_bounds), refuses an unknown grouping; it and
  platform_workspace_stats leave out the sync copy;
- the bounds of a comparison and the period lists are refused in the handlers' own sentences;
- a key without analytics:read is refused each new action.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.handlers_llm_spend import COMPARISON_REFUSAL
from modules.tools.discovery.llm_usage_key_view import (EXECUTION_KINDS, executions_as_a_key_reads_them,
                                                        folded_row, shown_execution_key)
from modules.tools.discovery.read_bounds import LOOK_BACK_DAYS_MAX
from tests.helpers_prd299 import (call_tool, drop_workspace, list_tools, make_workspace, mint_server_key,
                                  route_client, tool_json, tool_text)

ANALYTICS = ("mcp:connect", "analytics:read")
WITH_AGENTS = ANALYTICS + ("agents:read",)
WITH_RUNS = ANALYTICS + ("missions:read", "tasks:read", "playbooks:read")
AGENTS_ONLY = ("mcp:connect", "agents:read")
TABLES = ("tool_execution_logs", "llm_usage", "agents", "sdk_api_keys")
MODEL, SESSION_MODEL = "w4-premium-model", "w4-session-model"
ELSEWHERE = "elsewhere"
SYNC_COST = 99.0
CALLS = 16  # the workspace's per-call rows (the sync copy is not one)
NEW_READS = ("platform_get_llm_summary", "platform_get_model_comparison", "platform_get_cost_projections",
             "platform_get_cost_recommendations")
MISSION, TICKET, RUN, CHAT, SESSION, WEBHOOK = (
    "mission:m-1", "board_task:7", "exec-abc123", "chat:c-1", "session:s-1", "webhook-xyz")


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _now():
    """Naive UTC, as llm_usage.created_at is stored."""
    return datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(minutes=10)


def _agent(s, ws, name):
    return s.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status) VALUES (:n, 'w4', "
                          "CAST(:w AS uuid), 'active') RETURNING id"), {"n": name, "w": ws}).scalar()


def _call(s, ws, **row):
    values = {"w": ws, "m": MODEL, "p": "openrouter", "t": "aggregator", "a": None, "e": None, "rt": "chat",
              "out": 60, "cr": 0, "c": 0.25, "lat": 400, "st": "success", "at": _now(), **row}
    s.execute(text(
        "INSERT INTO llm_usage (workspace_id, model_id, provider, tier, agent_id, execution_id, request_type, "
        "input_tokens, output_tokens, total_tokens, cache_read_tokens, cache_write_tokens, input_cost, output_cost, "
        "total_cost, latency_ms, status, created_at) VALUES (CAST(:w AS uuid), :m, :p, :t, :a, :e, :rt, 40, :out, "
        "40 + :out, :cr, 0, :c * 0.4, :c * 0.6, :c, :lat, :st, :at)"), values)


def _seed_own(new_session, ws):
    """Recruiter: ten Mission calls and a chat on the paid route; Writer: two ticket calls on the free route (one
    failed) and a Playbook run; a session on a plan; a webhook run; and the sync copy."""
    s = new_session()
    recruiter, writer = _agent(s, ws, "Recruiter"), _agent(s, ws, "Writer")
    for _ in range(10):
        _call(s, ws, a=recruiter, e=MISSION, rt="mission")
    _call(s, ws, a=recruiter, e=CHAT, c=0.05, lat=200, cr=30)
    _call(s, ws, a=writer, e=TICKET, p="nvidia", t="hosted_open", c=0.0, lat=800, rt="board_task")
    _call(s, ws, a=writer, e=TICKET, p="nvidia", t="hosted_open", c=0.0, lat=800, rt="board_task", st="error")
    _call(s, ws, a=writer, e=RUN, c=0.1, rt="recipe")
    _call(s, ws, e=SESSION, m=SESSION_MODEL, p="claude_code", t="subscription", c=0.0, rt="session")
    _call(s, ws, e=WEBHOOK, c=0.02, rt="recipe")
    _call(s, ws, e="openrouter_sync_x", c=SYNC_COST, rt="activity_sync")
    s.commit()
    s.close()
    return recruiter, writer


def _seed_elsewhere(new_session, ws):
    s = new_session()
    agent = _agent(s, ws, f"{ELSEWHERE} agent")
    for _ in range(3):
        _call(s, ws, a=agent, m=MODEL, e=f"mission:{ELSEWHERE}", c=7.0, rt="mission")
        _call(s, ws, a=agent, m=f"{ELSEWHERE}-model", e=f"chat:{ELSEWHERE}", c=7.0)
    s.commit()
    s.close()


@pytest.fixture
def usage(new_session, monkeypatch):
    from config import config

    monkeypatch.setattr(config, "PREMIUM_MODELS", MODEL)
    ws, other = make_workspace(new_session, "prd299-w4-llm"), make_workspace(new_session, "prd299-w4-llm-other")
    recruiter, writer = _seed_own(new_session, ws)
    _seed_elsewhere(new_session, other)
    key = mint_server_key(new_session, ws, ANALYTICS)["key"]
    yield NS(ws=ws, recruiter=recruiter, writer=writer, key=key, client=route_client(monkeypatch),
             new_session=new_session)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _reply(usage, name, params, key=None):
    return call_tool(usage.client, key or usage.key, name, params)


def _read(usage, name, params, key=None):
    reply = _reply(usage, name, params, key)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _refused(usage, name, params, key=None):
    reply = _reply(usage, name, params, key)
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


def _route(usage, read, **kwargs):
    """A route function's answer for the workspace, read in a session of the test's own."""
    s = usage.new_session()
    try:
        return read(ctx=NS(workspace_id=UUID(usage.ws)), db=s, **kwargs)
    finally:
        s.close()


def _handler(usage, handler, params):
    """A handler's answer off a key's turn (as Auto's or an agent's call gets it)."""
    s = usage.new_session()
    try:
        return asyncio.run(handler(s, UUID(usage.ws), params))
    finally:
        s.close()


def _without(answer, *fields):
    return {field: value for field, value in answer.items() if field not in fields}


def test_a_key_is_listed_the_new_reads(usage):
    listed = {tool["name"] for tool in list_tools(usage.client, usage.key, list_all=True)}
    assert set(NEW_READS) <= listed


def test_the_summary_is_the_routes_and_counts_no_sync_copy(usage):
    from api import llm_analytics as api

    summary = _read(usage, "platform_get_llm_summary", {"period": "30d"})
    assert summary["period"] == "30d"
    assert _without(summary, "period") == _route(usage, api.get_summary, period="30d").model_dump()
    assert summary["total_requests"] == CALLS and summary["total_cost"] < SYNC_COST
    assert summary["cache_read_tokens"] == 30 and summary["error_rate"] == round(1 / CALLS, 4)
    assert {row["provider"] for row in summary["by_provider"]} == {"openrouter", "nvidia", "claude_code"}
    assert ELSEWHERE not in str(summary)


def test_the_comparison_is_the_routes_for_a_model_and_a_pinned_route(usage):
    from api import llm_analytics as api

    asked = [MODEL, f"{MODEL}@nvidia", "nobody/no-model"]
    compared = _read(usage, "platform_get_model_comparison", {"model_ids": asked, "period": "30d"})
    route = _route(usage, api.get_model_comparison, model_ids=",".join(asked), period="30d")
    assert compared["models"] == [item.model_dump() for item in route]
    paid, free, unknown = compared["models"]
    assert (paid["provider"], paid["total_requests"]) == ("openrouter", 13)
    assert (free["provider"], free["total_requests"], free["error_rate"]) == ("nvidia", 2, 0.5)
    assert (unknown["total_requests"], unknown["total_cost"]) == (0, 0.0)
    assert ELSEWHERE not in str(compared)


def test_the_projections_are_the_routes(usage):
    from api import llm_analytics as api

    projected = _read(usage, "platform_get_cost_projections", {"period": "7d"})
    assert _without(projected, "period") == _route(usage, api.get_cost_projections, period="7d").model_dump()
    assert projected["current_period_cost"] == pytest.approx(10 * 0.25 + 0.05 + 0.1 + 0.02)
    assert ELSEWHERE not in str(projected)


def test_a_suggestion_names_its_agent_by_id_alone(usage):
    from api import llm_analytics as api

    suggested = _read(usage, "platform_get_cost_recommendations", {})
    route = _route(usage, api.get_recommendations)
    assert suggested["recommendations"] == [item.model_dump() for item in route]
    assert [row["affected_agent_ids"] for row in suggested["recommendations"]] == [[usage.recruiter]]
    assert str(usage.recruiter) in suggested["recommendations"][0]["title"]
    assert "Recruiter" not in str(suggested) and ELSEWHERE not in str(suggested)


def test_the_new_reads_refuse_what_is_out_of_bounds(usage):
    assert "period must be one of" in _refused(usage, "platform_get_llm_summary", {"period": "2d"})
    assert "period must be one of" in _refused(usage, "platform_get_cost_projections", {"period": "24h"})
    five = {"model_ids": ["a", "b", "c", "d", "e"]}
    assert COMPARISON_REFUSAL in _refused(usage, "platform_get_model_comparison", five)
    assert COMPARISON_REFUSAL in _refused(usage, "platform_get_model_comparison", {"model_ids": ["a@b@c"]})
    assert COMPARISON_REFUSAL in _refused(usage, "platform_get_model_comparison", {"model_ids": ["x" * 256]})
    assert "does not take" in _refused(usage, "platform_get_cost_recommendations", {"days": 30})


def test_the_usage_groups_as_the_route_does_and_reads_days_when_no_period_is_named(usage):
    from api import llm_analytics as api

    grouped = _read(usage, "platform_get_llm_usage", {"period": "30d", "group_by": "route"})
    route = _route(usage, api.get_usage, period="30d", group_by="route")
    assert grouped["groups"] == [group.model_dump() for group in route]
    assert (grouped["total_requests"], grouped["group_by"]) == (CALLS, "route")
    assert not any(group["total_cost"] >= SYNC_COST for group in grouped["groups"])
    by_days = _read(usage, "platform_get_llm_usage", {"days": 30})
    assert (by_days["period_days"], by_days["group_by"]) == (30, "route") and "period" not in by_days
    assert _read(usage, "platform_get_llm_usage", {"days": 30, "period": "30d"})["period"] == "30d"
    assert "period must be one of" in _refused(usage, "platform_get_llm_usage", {"period": "2d"})
    assert "group_by must be one of" in _refused(usage, "platform_get_llm_usage", {"group_by": "team"})


def test_an_agent_row_has_its_name_only_for_a_key_that_reads_agents(usage):
    unnamed = _read(usage, "platform_get_llm_usage", {"period": "30d", "group_by": "agent"})["groups"]
    assert {row["key"] for row in unnamed} == {str(usage.recruiter), str(usage.writer), "unknown"}
    assert all("label" not in row for row in unnamed) and "Recruiter" not in str(unnamed)
    both = mint_server_key(usage.new_session, usage.ws, WITH_AGENTS)["key"]
    named = _read(usage, "platform_get_llm_usage", {"period": "30d", "group_by": "agent"}, key=both)["groups"]
    assert {row["key"]: row["label"] for row in named}[str(usage.recruiter)] == "Recruiter"


def test_a_runs_id_is_kept_only_for_a_key_that_reads_its_category(usage):
    params = {"period": "30d", "group_by": "execution"}
    folded = _read(usage, "platform_get_llm_usage", params)
    assert {row["key"] for row in folded["groups"]} == set(EXECUTION_KINDS)
    assert sum(row["request_count"] for row in folded["groups"]) == folded["total_requests"] == CALLS
    mission = {row["key"]: row for row in folded["groups"]}["mission"]
    assert (mission["request_count"], mission["total_cost"]) == (10, pytest.approx(2.5))

    reader = mint_server_key(usage.new_session, usage.ws, WITH_RUNS)["key"]
    kept = {row["key"] for row in _read(usage, "platform_get_llm_usage", params, key=reader)["groups"]}
    assert kept == {MISSION, TICKET, RUN, "chat", "session", "other"}


def test_off_a_keys_turn_every_id_and_name_is_read(usage):
    from modules.tools.discovery import handlers_analytics as analytics

    by_run = _handler(usage, analytics.get_llm_usage, {"period": "30d", "group_by": "execution"})
    assert {row["key"] for row in by_run["groups"]} == {MISSION, TICKET, RUN, CHAT, SESSION, WEBHOOK}
    by_agent = _handler(usage, analytics.get_llm_usage, {"period": "30d", "group_by": "agent"})
    assert {row["key"]: row["label"] for row in by_agent["groups"]}[str(usage.recruiter)] == "Recruiter"


def test_the_daily_cost_by_route_is_the_routes(usage):
    from api import llm_analytics as api

    daily = _read(usage, "platform_get_cost_breakdown", {"days": 30, "group_by": "day_and_route"})
    route = _route(usage, api.get_daily_costs_by_model, period="30d")
    assert {field: daily[field] for field in ("models", "routes", "series")} == route
    assert f"{MODEL}@openrouter" in daily["models"] and ELSEWHERE not in str(daily)
    assert _read(usage, "platform_get_cost_breakdown", {"days": 10 ** 12})["period_days"] == LOOK_BACK_DAYS_MAX
    assert "group_by must be one of" in _refused(usage, "platform_get_cost_breakdown", {"group_by": "week"})


def test_the_cost_breakdown_and_the_stats_leave_out_the_sync_copy(usage):
    from modules.tools.discovery import handlers_analytics as analytics

    cost = _handler(usage, analytics.get_cost_breakdown, {"days": 30, "group_by": "model"})
    assert cost["total_cost"] == pytest.approx(10 * 0.25 + 0.05 + 0.1 + 0.02)
    assert sum(row["requests"] for row in cost["breakdown"]) == CALLS
    stats = _handler(usage, analytics.workspace_stats, {"period": "7d"})
    assert stats["usage"]["total_requests"] == CALLS and stats["usage"]["total_cost"] < SYNC_COST


def test_a_key_without_analytics_read_is_refused_each_new_read(usage):
    key = mint_server_key(usage.new_session, usage.ws, AGENTS_ONLY)["key"]
    for name in NEW_READS:
        params = {"model_ids": [MODEL]} if name == "platform_get_model_comparison" else {}
        assert _refused(usage, name, params, key=key) == SERVER_KEY_REFUSAL, name


# ── the fold itself, without a database ──────────────────────────────────────


def _row(key, calls, cost, latency):
    return {"key": key, "request_count": calls, "input_tokens": calls, "output_tokens": calls,
            "total_tokens": 2 * calls, "total_cost": cost, "cache_read_tokens": 0, "cache_write_tokens": 0,
            "error_count": 0, "avg_latency_ms": latency, "model_id": None, "provider": None,
            "provider_label": None, "billing": None, "label": None}


def test_each_id_is_shown_by_its_kind_unless_its_scope_is_read():
    reads_missions = {"missions:read"}.__contains__
    assert shown_execution_key(MISSION, reads_missions) == MISSION
    assert shown_execution_key(TICKET, reads_missions) == "board_task"
    assert shown_execution_key(RUN, reads_missions) == "playbook_run"
    assert shown_execution_key(CHAT, lambda scope: True) == "chat"
    assert shown_execution_key(SESSION, lambda scope: True) == "session"
    assert shown_execution_key("unknown", lambda scope: True) == "other"


def test_a_folded_row_sums_and_weighs_its_latency_by_calls():
    members = [_row("chat:1", 1, 0.1, 100.0), _row("chat:2", 3, 0.3, 200.0), _row("chat:3", 2, 0, None)]
    row = folded_row("chat", members)
    assert (row["key"], row["request_count"], row["total_tokens"]) == ("chat", 6, 12)
    assert row["total_cost"] == pytest.approx(0.4) and row["avg_latency_ms"] == pytest.approx(175.0)


def test_the_folded_rows_are_costliest_first_and_a_lone_kind_named_id_is_folded_too():
    rows = [_row("other", 1, 0.5, 10.0), _row("webhook-1", 1, 0.1, 10.0), _row("chat:1", 1, 0.9, 10.0)]
    shown = executions_as_a_key_reads_them(rows, lambda scope: False)
    assert [(row["key"], row["request_count"]) for row in shown] == [("chat", 1), ("other", 2)]
