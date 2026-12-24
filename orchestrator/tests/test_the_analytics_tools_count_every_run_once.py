"""The analytics tools count the runs a workspace makes today, grade nothing where none was made, and count each
model call once.

* A run is a Playbook run, a ticket an agent works or a legacy workflow run. The cards that mirror a Playbook run or
  a whole Mission are not runs of their own, nor is a ticket nobody started (``workspace_runs``).
* Completion and success are measured over the finished runs: work running, or waiting for a review, is no failure.
* Where no run has finished, the scores, grades and compliance are None and the answer says why.
* The copies the provider's activity sync adds are in no cost, hour or alert.
* Ranked by response time, the quickest agent comes first and one without a completed run last.

Real Postgres through ``db_session`` (rolled back after each test).
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID, uuid4

import pytest

from core.models.core import Agent, BoardTask, LLMUsage, RecipeExecution, WorkflowTemplate
from modules.tools.discovery import handlers_analytics_enhanced as hae
from modules.tools.discovery.workspace_runs import RunFigures, run_figures


def _ago(**ago) -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0) - timedelta(**ago)


def _naive(moment: datetime) -> datetime:
    return moment.replace(tzinfo=None)


@pytest.fixture
def kitchen(db_session, seed_workspace):
    ws = UUID(seed_workspace())
    cook = _agent(db_session, ws, "Cook")
    return NS(db=db_session, ws=ws, other=UUID(seed_workspace()), cook=cook)


def _agent(db, ws, name) -> int:
    agent = Agent(name=name, agent_type="custom", workspace_id=ws, status="active")
    db.add(agent)
    db.flush()
    return agent.id


def _ticket(kitchen, status, seconds=None, *, agent=None, started=True, ws=None, **fields) -> None:
    start = _ago(hours=2) if started else None
    kitchen.db.add(BoardTask(
        workspace_id=ws or kitchen.ws, title="A ticket", status=status, assigned_agent_id=agent or kitchen.cook,
        started_at=start, completed_at=start + timedelta(seconds=seconds) if seconds is not None else None, **fields))
    kitchen.db.flush()


def _playbook_run(kitchen, seconds) -> None:
    """A completed Playbook run with its card and its step's ticket on the board, both the Cook's."""
    playbook = WorkflowTemplate(template_id=f"runs-{uuid4().hex[:12]}", name="Weekly menu", description="Writes it",
                                workspace_id=kitchen.ws, template_definition={"steps": []}, created_by="runs-test")
    kitchen.db.add(playbook)
    kitchen.db.flush()
    execution_id, start = f"run-{uuid4().hex[:12]}", _naive(_ago(hours=2))
    kitchen.db.add(RecipeExecution(execution_id=execution_id, recipe_id=playbook.id, workspace_id=kitchen.ws,
                                   status="completed", started_at=start,
                                   completed_at=start + timedelta(seconds=seconds)))
    _ticket(kitchen, "done", 5, source_type="recipe", source_id=execution_id)
    _ticket(kitchen, "done", 5, source_type="recipe", source_id=f"recipe:{execution_id}:1")


@pytest.fixture
def busy(kitchen):
    """Five runs of the Cook's: a Playbook run (60 s), a ticket (120 s) and a Mission's step (180 s) completed, a
    ticket failed, and one assigned and waiting. Beside them, what is no run of this workspace: the Mission's own
    card, a ticket in the inbox, one a person closed by hand, and another workspace's failure."""
    _playbook_run(kitchen, 60)
    _ticket(kitchen, "done", 120)
    _ticket(kitchen, "done", 180, source_type="orchestration_task")
    _ticket(kitchen, "failed")
    _ticket(kitchen, "assigned", started=False)
    _ticket(kitchen, "done", 900, source_type="orchestration")
    _ticket(kitchen, "inbox", started=False)
    _ticket(kitchen, "done", started=False)
    _ticket(kitchen, "failed", ws=kitchen.other)
    return kitchen


def _run(handler, kitchen, params=None):
    answer = asyncio.run(handler(kitchen.db, kitchen.ws, params or {}))
    assert answer["success"] is True, answer
    return answer


# --------------------------------------------------------------------------- the runs


def test_playbook_runs_and_tickets_count_as_runs_once_each(busy):
    assert run_figures(busy.db, busy.ws) == RunFigures(total=5, completed=3, failed=1, average_seconds=120.0)
    assert run_figures(busy.db, busy.ws, _naive(_ago(hours=24))).total == 4  # the waiting one has not started


def test_every_tool_reads_those_runs(busy):
    assert _run(hae.get_completion_time, busy)["value"] == 2.0
    assert _run(hae.get_error_rates, busy)["error_rates"] == {"custom": {
        "error_rate": 25.0, "total_executions": 4, "failed_executions": 1, "status": "critical"}}
    assert _run(hae.get_queue_depth, busy)["total_pending"] == 1
    score = _run(hae.get_efficiency_score, busy)
    assert (score["score"], score["grade"], score["breakdown"]["workflow_efficiency"]) == (90, "A", 75.0)
    assert [(b["type"], b["current_value"]) for b in _run(hae.get_bottlenecks, busy)["bottlenecks"]] == [
        ("execution_failures", 25.0)]
    sla = _run(hae.get_sla_compliance, busy)
    assert (sla["sla_metrics"]["task_completion"]["current_rate"],
            sla["sla_metrics"]["response_time"]["current_average"]) == (75.0, 120.0)
    ranking = _run(hae.get_agent_ranking, busy)
    assert (ranking["top_performer"]["name"], ranking["top_performer"]["tasks_completed"],
            ranking["top_performer"]["success_rate"]) == ("Cook", 3, 75.0)
    assert not any("note" in _run(handler, busy) for handler in GRADED)


def test_work_that_waits_for_a_review_or_still_runs_lowers_no_rate(kitchen):
    _ticket(kitchen, "done", 60)
    for _ in range(9):
        _ticket(kitchen, "review", 60)
    _ticket(kitchen, "in_progress")

    score = _run(hae.get_efficiency_score, kitchen)
    assert (score["grade"], score["breakdown"]["workflow_efficiency"]) == ("A", 100.0)
    completion = _run(hae.get_sla_compliance, kitchen)["sla_metrics"]["task_completion"]
    assert (completion["current_rate"], completion["status"]) == (100.0, "excellent")
    (cook,) = _run(hae.get_agent_ranking, kitchen)["agent_rankings"]
    assert (cook["success_rate"], cook["tasks_completed"]) == (100.0, 1)


# --------------------------------------------------------------------------- no finished runs

GRADED = (hae.get_completion_time, hae.get_error_rates, hae.get_efficiency_score, hae.get_agent_ranking,
          hae.get_sla_compliance)


def test_a_workspace_with_no_runs_is_told_so_and_not_graded(kitchen):
    answers = {handler: _run(handler, kitchen) for handler in GRADED}
    assert {answer["note"] for answer in answers.values()} == {hae.NO_RUNS_NOTE}

    score = answers[hae.get_efficiency_score]
    assert (score["score"], score["grade"], score["color"]) == (None, None, None)
    assert score["breakdown"] == {"agent_efficiency": 100.0, "workflow_efficiency": None}
    sla = answers[hae.get_sla_compliance]
    assert (sla["overall_compliance"], sla["overall_status"], sla["status_color"]) == (None, hae.NO_RUNS, None)
    assert [metric["compliance_rate"] for metric in sla["sla_metrics"].values()] == [None, None]
    ranking = answers[hae.get_agent_ranking]
    assert (ranking["top_performer"], ranking["average_score"], ranking["total_agents"]) == (None, None, 1)
    assert [row["performance_score"] for row in ranking["agent_rankings"]] == [None]
    assert answers[hae.get_completion_time]["value"] is None
    assert answers[hae.get_error_rates]["error_rates"] == {}


def test_a_workspace_whose_work_is_all_in_review_is_not_graded(kitchen):
    _ticket(kitchen, "review", 60)

    for handler in (hae.get_completion_time, hae.get_efficiency_score, hae.get_agent_ranking, hae.get_sla_compliance):
        assert _run(handler, kitchen)["note"] == hae.NO_RUNS_NOTE
    assert _run(hae.get_efficiency_score, kitchen)["grade"] is None
    assert _run(hae.get_sla_compliance, kitchen)["overall_status"] == hae.NO_RUNS


def test_an_agent_with_no_finished_run_has_no_success_rate_and_ranks_after_one_that_failed(kitchen):
    reviewed, failed = _agent(kitchen.db, kitchen.ws, "Reviewed"), _agent(kitchen.db, kitchen.ws, "Failed")
    _ticket(kitchen, "done", 60)
    _ticket(kitchen, "review", 60, agent=reviewed)
    _ticket(kitchen, "failed", agent=failed)

    ranking = _run(hae.get_agent_ranking, kitchen, {"metric": "success_rate"})["agent_rankings"]

    assert [(row["name"], row["success_rate"]) for row in ranking] == [
        ("Cook", 100.0), ("Failed", 0.0), ("Reviewed", None)]


# --------------------------------------------------------------------------- the ranking by response time


def test_ranked_by_response_time_the_quickest_agent_is_first(kitchen):
    quick, _idle = _agent(kitchen.db, kitchen.ws, "Quick"), _agent(kitchen.db, kitchen.ws, "Idle")
    _ticket(kitchen, "done", 100)
    _ticket(kitchen, "done", 2, agent=quick)

    ranking = _run(hae.get_agent_ranking, kitchen, {"metric": "avg_response_time"})

    assert [(row["rank"], row["name"]) for row in ranking["agent_rankings"]] == [(1, "Quick"), (2, "Cook"), (3, "Idle")]
    assert ranking["top_performer"]["name"] == "Quick"


# --------------------------------------------------------------------------- the model calls


def _call(kitchen, cost, *, days=0, request_type="chat") -> None:
    kitchen.db.add(LLMUsage(
        workspace_id=kitchen.ws, model_id="example-model", provider="openrouter", tier="direct",
        agent_id=kitchen.cook, execution_id=f"{request_type}-{uuid4().hex[:8]}", request_type=request_type,
        input_tokens=40, output_tokens=60, total_tokens=100, input_cost=0, output_cost=cost, total_cost=cost,
        created_at=_naive(_ago(days=days, minutes=5))))
    kitchen.db.flush()


def test_the_activity_syncs_copies_are_in_no_cost_hour_or_alert(kitchen):
    _call(kitchen, 1.0, days=10)
    _call(kitchen, 1.0)
    _call(kitchen, 1.0, request_type="activity_sync")

    per_run = _run(hae.get_cost_per_execution, kitchen, {"days": 5})["monthly_data"]
    assert [(day["total_executions"], day["total_cost"]) for day in per_run] == [(1, 1.0)]
    hours = _run(hae.get_peak_hours, kitchen, {"days": 5})["hourly_pattern"]
    assert sum(hour["api_calls"] for hour in hours) == 1
    alerts = _run(hae.get_predictive_alerts, kitchen, {"threshold": 0})["predictive_alerts"]
    assert "cost_spike" not in [alert["type"] for alert in alerts]  # the week cost what the one before it did


def test_a_real_rise_in_cost_still_alerts(kitchen):
    _call(kitchen, 1.0, days=10)
    _call(kitchen, 3.0)
    alerts = _run(hae.get_predictive_alerts, kitchen, {"threshold": 0})["predictive_alerts"]
    assert [a["current_usage"] for a in alerts if a["type"] == "cost_spike"] == [3.0]
