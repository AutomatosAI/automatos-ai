"""The analytics routes count the runs and model calls the analytics tools count, so a page and an agent agree.

* The agent ranking, the SLA compliance and the error rates read Playbook runs, tickets and legacy workflow runs
  (``workspace_runs``), as the tools do.
* Where no run has finished, a score, a grade or a rate is null: a workspace that did nothing did not do badly.
* The copies the provider's activity sync adds are in no cost, hour or alert.

Real Postgres through ``db_session`` (rolled back after each test).
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import insert

from api import analytics_real as pages
from core.models.core import Agent, LLMUsage
from modules.tools.discovery import handlers_analytics_enhanced as tools
from tests.test_the_analytics_tools_count_every_run_once import _agent, _call, _playbook_run, _ticket

RANKING_FIELDS = {"agent_rankings", "total_agents", "top_performer", "average_score"}
SLA_FIELDS = {"overall_compliance", "overall_status", "status_color", "sla_metrics", "reporting_period"}
MANY_CALLS = 1001  # one more than an hour may hold before the page warns


@pytest.fixture
def kitchen(db_session, seed_workspace):
    ws = UUID(seed_workspace())
    return NS(db=db_session, ws=ws, other=UUID(seed_workspace()), cook=_agent(db_session, ws, "Cook"))


@pytest.fixture
def busy(kitchen):
    """The Cook's runs: a Playbook run (60 s), a ticket (120 s) and a Mission's step (180 s) completed, a ticket
    failed, and one that waits. Beside them, another workspace's failure."""
    _playbook_run(kitchen, 60)
    _ticket(kitchen, "done", 120)
    _ticket(kitchen, "done", 180, source_type="orchestration_task")
    _ticket(kitchen, "failed")
    _ticket(kitchen, "assigned", started=False)
    _ticket(kitchen, "failed", ws=kitchen.other)
    return kitchen


def _page(route, kitchen):
    return route(ctx=NS(workspace_id=kitchen.ws), db=kitchen.db)


def _tool(handler, kitchen):
    return asyncio.run(handler(kitchen.db, kitchen.ws, {}))


# --------------------------------------------------------------------------- the runs


def test_the_ranking_page_says_what_the_ranking_tool_says(busy):
    page, tool = _page(pages.get_agent_ranking, busy), _tool(tools.get_agent_ranking, busy)

    assert set(page) == RANKING_FIELDS
    assert page == {field: tool[field] for field in RANKING_FIELDS}
    cook = page["top_performer"]
    assert (cook["name"], cook["tasks_completed"], cook["success_rate"], cook["avg_response_time"]) == (
        "Cook", 3, 75.0, 120.0)


def test_the_compliance_page_says_what_the_compliance_tool_says(busy):
    page, tool = _page(pages.get_sla_compliance, busy), _tool(tools.get_sla_compliance, busy)

    assert set(page) == SLA_FIELDS
    assert page == {field: tool[field] for field in SLA_FIELDS}
    completion, response = page["sla_metrics"]["task_completion"], page["sla_metrics"]["response_time"]
    assert (completion["current_rate"], completion["failed_tasks"], response["current_average"]) == (75.0, 1, 120.0)


def test_the_error_rate_page_counts_every_run_that_started_and_rates_no_idle_type(busy):
    busy.db.add(Agent(name="Clerk", agent_type="writer", workspace_id=busy.ws, status="active"))
    busy.db.flush()

    assert _page(pages.get_error_rate_by_agent_type, busy) == {
        "custom": {"error_rate": 25.0, "total_executions": 4, "failed_executions": 1, "status": "critical",
                   "total_agents": 1},
        "writer": {"error_rate": None, "total_executions": 0, "failed_executions": 0, "status": tools.NO_RUNS,
                   "total_agents": 1},
    }


def test_a_workspace_with_no_runs_is_not_graded(kitchen):
    ranking, sla = _page(pages.get_agent_ranking, kitchen), _page(pages.get_sla_compliance, kitchen)

    assert set(ranking) == RANKING_FIELDS and set(sla) == SLA_FIELDS
    assert (ranking["top_performer"], ranking["average_score"], ranking["total_agents"]) == (None, None, 1)
    assert [(row["name"], row["performance_score"]) for row in ranking["agent_rankings"]] == [("Cook", None)]
    assert (sla["overall_compliance"], sla["overall_status"], sla["status_color"]) == (None, tools.NO_RUNS, None)
    assert [metric["compliance_rate"] for metric in sla["sla_metrics"].values()] == [None, None]


# --------------------------------------------------------------------------- the model calls


def test_the_activity_syncs_copies_are_in_no_cost_or_hour(kitchen):
    _call(kitchen, 1.0)
    _call(kitchen, 1.0, request_type="activity_sync")

    per_run = _page(pages.get_cost_per_execution, kitchen)["monthly_data"]
    assert [(day["total_executions"], day["total_cost"]) for day in per_run] == [(1, 1.0)]
    hours = _page(pages.get_peak_usage_hours, kitchen)["hourly_pattern"]
    assert sum(hour["api_calls"] for hour in hours) == 1


@pytest.mark.parametrize("request_type, warned_of", [("chat", [MANY_CALLS]), ("activity_sync", [])])
def test_only_real_calls_warn_of_the_rate_limit(kitchen, request_type, warned_of):
    call = {"workspace_id": kitchen.ws, "model_id": "example-model", "provider": "openrouter", "tier": "direct",
            "request_type": request_type, "input_tokens": 40, "output_tokens": 60, "total_tokens": 100,
            "input_cost": 0, "output_cost": 0, "total_cost": 0,
            "created_at": datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(minutes=5)}
    kitchen.db.execute(insert(LLMUsage), [dict(call) for _ in range(MANY_CALLS)])

    alerts = _page(pages.get_predictive_alerts, kitchen)["predictive_alerts"]

    assert [a["current_usage"] for a in alerts if a["type"] == "api_rate_limit"] == warned_of
