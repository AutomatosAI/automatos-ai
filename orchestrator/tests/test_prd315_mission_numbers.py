"""PRD-315 3.2: one Mission count and one success rate, from ``services.mission_stats``.

* A Mission is one ``orchestration_runs`` row. Success is ``completed`` over the finished ones (completed, failed,
  cancelled); one still going, waiting or paused is in the count and not in the rate.
* ``GET /api/missions/stats`` (Analytics), ``GET /api/analytics/dashboard/success-rate`` (the Command Center's
  card), ``platform_get_success_rate`` (an agent asking) and the Missions list's ``total`` (the tab on Assignments) give the same numbers for the same Missions.
* A period counts the Missions made in it.

Real Postgres, inside the suite's rolled-back transaction (``db_session``); not run locally, CI is the first run.
"""
from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest

from core.models.orchestration import OrchestrationRun
from services.mission_stats import mission_counts, mission_stats

# state -> how many of the workspace's Missions, all made today
TODAY = {"completed": 3, "failed": 1, "cancelled": 1, "running": 2, "paused": 1, "awaiting_approval": 1}
OLD_AND_FAILED = 3
OLD_DAYS = 20


def _mission(db, ws, state: str, days_ago: int = 0) -> None:
    db.add(OrchestrationRun(workspace_id=ws, goal=f"Menu: {state}", state=state, created_by="user_owner", config={},
                            plan={"tasks": []}, created_at=datetime.now(timezone.utc) - timedelta(days=days_ago)))


@pytest.fixture
def cafe(db_session, seed_workspace):
    ws, other = uuid.UUID(seed_workspace()), uuid.UUID(seed_workspace())
    for state, how_many in TODAY.items():
        for _ in range(how_many):
            _mission(db_session, ws, state)
    for _ in range(OLD_AND_FAILED):
        _mission(db_session, ws, "failed", OLD_DAYS)
    _mission(db_session, other, "completed")
    db_session.flush()
    return NS(db=db_session, ws=ws, ctx=NS(workspace_id=ws))


def test_the_rate_is_completed_over_finished_and_the_count_is_every_mission(cafe):
    assert mission_counts(cafe.db, cafe.ws, days=7) == {
        "total_missions": 9, "completed_missions": 3, "finished_missions": 5, "success_rate": 0.6}
    assert mission_counts(cafe.db, cafe.ws) == {
        "total_missions": 12, "completed_missions": 3, "finished_missions": 8, "success_rate": 0.375}


def test_nothing_finished_is_a_rate_of_zero_over_none(db_session, seed_workspace):
    ws = uuid.UUID(seed_workspace())
    _mission(db_session, ws, "running")
    db_session.flush()

    assert mission_counts(db_session, ws) == {
        "total_missions": 1, "completed_missions": 0, "finished_missions": 0, "success_rate": 0.0}


@pytest.mark.parametrize("period, days", [("7d", 7), ("30d", 30), ("all", None)])
def test_the_stats_route_says_the_same_counts_for_its_period(cafe, period, days):
    from api.missions import get_mission_stats

    answer = get_mission_stats(period=period, ctx=cafe.ctx, db=cafe.db).model_dump()
    counts = mission_counts(cafe.db, cafe.ws, days)

    assert {key: answer[key] for key in counts} == counts
    assert answer["period"] == period
    assert mission_stats(cafe.db, cafe.ws, period)["finished_missions"] == counts["finished_missions"]


def test_the_command_centers_card_and_the_list_agree_with_it(cafe):
    from api.analytics_real import get_agent_success_rate
    from api.missions import list_missions

    ever = mission_counts(cafe.db, cafe.ws)
    card = get_agent_success_rate(ctx=cafe.ctx, db=cafe.db)
    listed = list_missions(state=None, limit=2, offset=0, ctx=cafe.ctx, db=cafe.db)

    assert card["value"] == pytest.approx(ever["success_rate"] * 100)
    assert (card["total_executions"], card["finished_executions"], card["successful_executions"]) == (12, 8, 3)
    assert card["trend"] == pytest.approx(37.5 - 60.0)
    assert listed["total"] == ever["total_missions"] and len(listed["missions"]) == 2


def test_an_agent_asking_for_the_success_rate_is_given_the_cards_figures(cafe):
    from api.analytics_real import get_agent_success_rate
    from modules.tools.discovery.handlers_analytics_enhanced import get_success_rate

    card = get_agent_success_rate(ctx=cafe.ctx, db=cafe.db)
    told = asyncio.run(get_success_rate(cafe.db, cafe.ws, {}))

    assert told == {"success": True, **{key: value for key, value in card.items() if key != "sources"}}
