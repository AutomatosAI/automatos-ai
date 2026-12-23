"""PRD-307 Wave 3: what the workspace's work cost and what came of it, on the real database.

One workspace holds every kind of work that spends (tickets with every outcome, a Mission with a step's card, a
Playbook with a step's card and a run on a plan, a chat, a check-in, a call tied to nothing), the activity sync's
copy of the same dollars, and a call older than the period. A second workspace holds calls of its own.

- each call lands on its piece of work once, and the outcomes add up to the Costs page's total;
- the cost of one finished piece counts the failed and stopped ones, and leaves out work a plan paid for;
- GET /api/kpi/cost-tracker counts the same rows, so the sync's copy no longer doubles it;
- ``platform_get_cost_breakdown`` grouped by ``work`` gives the route's figures, and a Playbook's name only to a key
  that reads Playbooks;
- a database that fails is answered 500 with a fixed sentence by all four reads, never $0 or an empty list.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from api import kpi_api
from tests.helpers_prd299 import (call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json,
                                  tool_text)
from tests.helpers_prd299_w4_playbooks import playbook, run

TABLES = ("tool_execution_logs", "llm_usage", "board_tasks", "orchestration_runs", "recipe_executions",
          "workflow_recipes", "sdk_api_keys")
WEEKLY = "Weekly menu"
SYNC_COPY_USD, OLD_USD, ELSEWHERE_USD = 99.0, 5.0, 7.0
CALL_TOKENS = 100
TASKS_USD, MISSION_USD, PLAYBOOK_USD, OTHER_USD = 1.10, 1.50, 0.45, 0.11
FAILED_USD = 0.20 + 0.15
TOTAL_USD = TASKS_USD + MISSION_USD + PLAYBOOK_USD + OTHER_USD
ANALYTICS = ("mcp:connect", "analytics:read")
READS = ((kpi_api.get_cost_tracker, kpi_api.COST_TRACKER_NOT_LOADED),
         (kpi_api.get_roi_summary, kpi_api.ROI_SUMMARY_NOT_LOADED),
         (kpi_api.get_agent_performance, kpi_api.AGENT_PERFORMANCE_NOT_LOADED),
         (kpi_api.get_approval_gates, kpi_api.APPROVAL_GATES_NOT_LOADED))


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _call(s, ws, execution_id, usd, *, plan=False, days_ago=0, request_type="work"):
    """One model call of ``CALL_TOKENS`` tokens; on a plan it is a session's, booked at $0."""
    at = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days_ago, minutes=10)
    s.execute(text(
        "INSERT INTO llm_usage (workspace_id, model_id, provider, tier, execution_id, request_type, input_tokens, "
        "output_tokens, total_tokens, input_cost, output_cost, total_cost, status, created_at) VALUES "
        "(CAST(:w AS uuid), 'w3-model', :p, :t, :e, :r, 40, :k - 40, :k, 0, :c, :c, 'success', :at)"),
        {"w": ws, "p": "claude_code" if plan else "openrouter", "t": "subscription" if plan else "aggregator",
         "e": execution_id, "r": request_type, "k": CALL_TOKENS, "c": usd, "at": at})


def _ticket(s, ws, status, *, source="user", source_id=None, step_id=None):
    """A board ticket; the name its calls are booked under."""
    card = s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, status, source_type, source_id, orchestration_task_id) VALUES "
        "(CAST(:w AS uuid), 'Work', :st, :so, :si, CAST(:step AS uuid)) RETURNING id"),
        {"w": ws, "st": status, "so": source, "si": source_id, "step": step_id}).scalar()
    return f"board_task:{card}"


def _seed_tasks(s, ws):
    """Two tickets done for $0.40, one failed ($0.20), one cancelled and one closed ($0.05 each), one waiting for a
    review ($0.40), and one done by a session on a plan."""
    first = _ticket(s, ws, "done")
    _call(s, ws, first, 0.10)
    _call(s, ws, first, 0.20)
    for status, usd in (("done", 0.10), ("failed", 0.20), ("cancelled", 0.05), ("closed", 0.05), ("review", 0.40)):
        _call(s, ws, _ticket(s, ws, status), usd)
    _call(s, ws, _ticket(s, ws, "done"), 0.0, plan=True)
    return first


def _seed_mission(s, ws):
    """A completed Mission: $1.00 of its own, $0.10 of it for planning, and $0.50 on its step's card."""
    from core.models.orchestration import OrchestrationRun, OrchestrationTask

    mission = OrchestrationRun(workspace_id=UUID(ws), goal="Hire a chef", state="completed", created_by="owner")
    s.add(mission)
    s.flush()
    step = OrchestrationTask(run_id=mission.id, sequence_number=1, title="Write the advert", state="verified")
    s.add(step)
    s.flush()
    _call(s, ws, f"mission:{mission.id}", 0.90)
    _call(s, ws, f"mission:{mission.id}", 0.10, request_type="planner")
    _call(s, ws, _ticket(s, ws, "done", source="orchestration_task", step_id=str(step.id)), 0.50)


def _seed_playbook(s, ws):
    """Weekly menu: a completed run ($0.20, and $0.10 on its step's card), a failed one ($0.15) and one completed on
    a plan; the Playbook's id."""
    weekly = playbook(s, ws, WEEKLY, [])
    done = run(s, ws, weekly, "completed")
    _call(s, ws, done, 0.20)
    _call(s, ws, _ticket(s, ws, "done", source="recipe", source_id=f"recipe:{done}:2"), 0.10)
    _call(s, ws, run(s, ws, weekly, "failed"), 0.15)
    _call(s, ws, run(s, ws, weekly, "completed"), 0.0, plan=True)
    return weekly


@pytest.fixture
def work(new_session):
    ws, other = make_workspace(new_session, "prd307-w3"), make_workspace(new_session, "prd307-w3-other")
    s = new_session()
    ours = _seed_tasks(s, ws)
    _seed_mission(s, ws)
    weekly = _seed_playbook(s, ws)
    _call(s, ws, "chat:c-1", 0.07)
    _call(s, ws, _ticket(s, ws, "done", source="heartbeat"), 0.03)
    _call(s, ws, None, 0.01)
    _call(s, ws, "openrouter_sync_x", SYNC_COPY_USD, request_type="activity_sync")
    _call(s, ws, ours, OLD_USD, days_ago=40)
    _call(s, other, ours, ELSEWHERE_USD)  # another workspace's call that names our ticket
    s.commit()
    s.close()
    yield NS(ws=ws, other=other, weekly=weekly, new_session=new_session)
    for made in (ws, other):
        drop_workspace(new_session, made, TABLES)


def _route(work, read, ws=None, **kwargs):
    s = work.new_session()
    try:
        return read(ctx=NS(workspace_id=UUID(ws or work.ws)), db=s, **{"period": "30d", **kwargs})
    finally:
        s.close()


def _by_outcome(summary):
    return {line.outcome: line for line in summary.outcomes}


def test_each_call_lands_on_its_work_once_and_the_outcomes_add_up_to_the_costs_page(work):
    from services.llm_usage.reads import usage_summary

    summary = _route(work, kpi_api.get_roi_summary)
    lines = _by_outcome(summary)

    assert {outcome: line.cost_usd for outcome, line in lines.items()} == pytest.approx({
        "finished": 0.40 + MISSION_USD + 0.30, "failed": FAILED_USD, "stopped": 0.10, "open": 0.40,
        "other": OTHER_USD})
    assert {outcome: line.pieces for outcome, line in lines.items()} == {
        "finished": 6, "failed": 2, "stopped": 2, "open": 1, "other": None}
    assert lines["finished"].plan_tokens == 2 * CALL_TOKENS and lines["failed"].plan_tokens == 0
    assert summary.total_cost_usd == pytest.approx(TOTAL_USD)
    s = work.new_session()
    since = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=30)
    assert usage_summary(s, UUID(work.ws), since).total_cost == pytest.approx(summary.total_cost_usd)
    s.close()


def test_the_cost_of_a_finished_piece_counts_the_failed_ones_and_leaves_out_a_plan(work):
    summary = _route(work, kpi_api.get_roi_summary)

    tasks = summary.tasks
    assert (tasks.finished, tasks.finished_on_plan) == (3, 1)
    assert tasks.ended_cost_usd == pytest.approx(0.70)              # the one waiting for a review is not over
    assert tasks.cost_per_finished_usd == pytest.approx(0.70 / 2)
    assert (summary.missions.finished, summary.missions.cost_per_finished_usd) == (1, pytest.approx(MISSION_USD))
    assert summary.playbook_runs.cost_per_finished_usd == pytest.approx(PLAYBOOK_USD)
    assert summary.failed_cost_usd == pytest.approx(FAILED_USD) and summary.failed_tokens == 2 * CALL_TOKENS
    assert summary.wasted_spend_pct == round(FAILED_USD / TOTAL_USD * 100, 1)


def test_a_playbook_gives_its_runs_what_they_cost_and_what_failed(work):
    summary = _route(work, kpi_api.get_roi_summary)

    assert summary.playbooks_total == 1
    [weekly] = summary.playbooks
    assert (weekly.recipe_id, weekly.name) == (work.weekly, WEEKLY)
    assert (weekly.runs, weekly.success_runs, weekly.failed_runs, weekly.plan_runs) == (3, 2, 1, 1)
    assert weekly.total_cost_usd == pytest.approx(PLAYBOOK_USD)
    assert weekly.cost_per_success_usd == pytest.approx(PLAYBOOK_USD)
    assert (weekly.failed_cost_usd, weekly.failed_plan_runs) == (pytest.approx(0.15), 0)


def test_a_period_and_a_workspace_read_only_their_own_calls(work):
    assert _route(work, kpi_api.get_roi_summary, period="90d").total_cost_usd == pytest.approx(TOTAL_USD + OLD_USD)

    theirs = _route(work, kpi_api.get_roi_summary, ws=work.other)
    assert theirs.total_cost_usd == pytest.approx(ELSEWHERE_USD)
    assert _by_outcome(theirs)["other"].cost_usd == pytest.approx(ELSEWHERE_USD)   # our ticket is not theirs to read
    assert theirs.tasks.finished == 0 and theirs.playbooks == []
    assert _route(work, kpi_api.get_roi_summary, ws=str(uuid4())).total_cost_usd == 0


def test_the_cost_tracker_no_longer_counts_the_syncs_copy(work):
    tracker = _route(work, kpi_api.get_cost_tracker)

    assert tracker["total_cost"] == pytest.approx(TOTAL_USD)                       # before: + 99.0
    assert sum(day["cost"] for day in tracker["daily_trend"]) == pytest.approx(TOTAL_USD)
    assert tracker["change_pct"] == round((TOTAL_USD - OLD_USD) / OLD_USD * 100, 1)


def test_the_cost_breakdown_by_work_is_the_routes_and_names_a_playbook_by_scope(work, monkeypatch):
    client = route_client(monkeypatch)

    def read(*scopes):
        key = mint_server_key(work.new_session, work.ws, scopes)["key"]
        reply = call_tool(client, key, "platform_get_cost_breakdown", {"days": 30, "group_by": "work"})
        assert reply["isError"] is False, tool_text(reply)
        return tool_json(reply)

    route = _route(work, kpi_api.get_roi_summary).model_dump(exclude={"period"})
    named = read(*ANALYTICS, "playbooks:read")
    assert {field: named[field] for field in route} == route
    assert "finished_on_plan" in named["note"] and "Never call it free" in named["note"]
    unnamed = read(*ANALYTICS)
    assert WEEKLY not in str(unnamed) and unnamed["playbooks"][0]["recipe_id"] == work.weekly


@pytest.mark.parametrize("read, sentence", READS, ids=[read.__name__ for read, _ in READS])
def test_a_database_that_fails_is_said_and_never_read_as_nothing(work, read, sentence, caplog):
    s = work.new_session()
    with pytest.raises(DBAPIError):
        s.execute(text("SELECT 1 / 0"))   # the transaction is aborted: every later read on it fails

    with pytest.raises(HTTPException) as failed:
        read(period="30d", ctx=NS(workspace_id=UUID(work.ws)), db=s)

    assert (failed.value.status_code, failed.value.detail) == (500, sentence)
    assert "transaction" not in failed.value.detail
    assert any(record.levelname == "ERROR" and record.exc_info for record in caplog.records)
