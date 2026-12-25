"""PRD-315 3.1: the Errors card counts what Activity lists as failed, over the same window.

``GET /api/analytics/errors/by-subsystem`` carries ``failures`` (``services.activity_failures``) beside the error
log's own count: routines that did not end in success, Playbook runs that failed and tickets that are blocked or
failed, each since
the window began and in the caller's workspace only. A count that cannot be read is an error, never zero.

Real Postgres, inside the suite's rolled-back transaction (``db_session``); not run locally, CI is the first run.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text

from core.models.error_event import ErrorEvent
from services.activity_failures import count_failures
from services.activity_service import ActivityService
from tests.test_prd291_activity_feed_agent_filter import MIGRATION_ONLY, _agent, _playbook_run, _routine, _ticket

WIDE_PAGE = 50
A_DAY, A_WEEK = timedelta(days=1), timedelta(days=7)


@pytest.fixture
def world(db_session, seed_workspace):
    """Workspace W with failures of each kind in the last day and older ones, and the same in workspace V."""
    db = db_session
    for table, ddl in MIGRATION_ONLY.items():
        if not db.execute(text("SELECT to_regclass(:t) IS NOT NULL"), {"t": table}).scalar():
            db.execute(text(ddl))
    # The error log is made by its migration, so a test database built from the models may not have it.
    ErrorEvent.__table__.create(bind=db.connection(), checkfirst=True)
    w, v = uuid.UUID(seed_workspace()), uuid.UUID(seed_workspace())
    agent = _agent(db, w, "Analyst")
    _routine(db, w, "agent", agent.id, 1, "error")
    _routine(db, w, "orchestrator", w, 2, "timeout")
    _routine(db, w, "agent", agent.id, 3)
    _playbook_run(db, w, [agent.id], 4, "failed")
    _playbook_run(db, w, [agent.id], 5)
    _ticket(db, w, agent.id, 6, "blocked")
    _ticket(db, w, agent.id, 7)
    _ticket(db, w, agent.id, 8, "failed")
    _routine(db, w, "agent", agent.id, 50, "error")
    _ticket(db, w, agent.id, 60, "blocked")
    for hours in (1, 2):
        _routine(db, v, "orchestrator", v, hours, "error")
    db.flush()
    return NS(db=db, w=w)


def _listed(world, period: str) -> list:
    feed = ActivityService(world.db, world.w).get_feed(status="failed", period=period, limit=WIDE_PAGE)
    return [item["type"] for item in feed["items"]]


def test_the_count_is_by_kind_and_of_this_workspace_only(world):
    assert count_failures(world.db, world.w, datetime.utcnow() - A_DAY) == {
        "total": 5, "by_type": {"routine": 2, "recipe": 1, "task": 2}}
    assert count_failures(world.db, world.w, datetime.utcnow() - A_WEEK) == {
        "total": 7, "by_type": {"routine": 3, "recipe": 1, "task": 3}}


@pytest.mark.parametrize("period, span", [("1d", A_DAY), ("7d", A_WEEK)])
def test_the_count_is_what_activity_lists_for_the_same_period(world, period, span):
    listed = _listed(world, period)
    counted = count_failures(world.db, world.w, datetime.utcnow() - span)

    assert counted["total"] == len(listed)
    assert counted["by_type"] == {kind: listed.count(kind) for kind in ("routine", "recipe", "task")}


def test_the_completed_count_holds_heartbeats_and_no_health_rows(world):
    since = datetime.utcnow() - A_DAY
    service = ActivityService(world.db, world.w)
    before = service._count_completed(since)

    _routine(world.db, world.w, "primitive", world.w, 1)
    assert service._count_completed(since) == before

    _routine(world.db, world.w, "orchestrator", world.w, 1)
    assert service._count_completed(since) == before + 1


def test_a_failure_older_than_the_newest_page_is_still_listed_and_counted(world):
    """The feed read the newest rows of each kind and then dropped the ones that did not fail."""
    feed = ActivityService(world.db, world.w)
    pages = [feed.get_feed(status="failed", period="7d", limit=1, offset=at) for at in range(8)]

    assert [page["total"] for page in pages] == [7] * 8
    assert len({page["items"][0]["id"] for page in pages[:7]}) == 7 and pages[7]["items"] == []
    assert feed.get_feed(status="failed", period="7d", limit=1, types=["task"])["total"] == 3


@pytest.mark.parametrize("window, total", [("1d", 5), ("24h", 5), ("7d", 7)])
def test_the_errors_route_carries_the_count_with_an_empty_error_log(world, window, total):
    from api.analytics_real import get_errors_by_subsystem

    answer = get_errors_by_subsystem(window=window, ctx=NS(workspace_id=world.w), db=world.db)

    assert answer["total"] == 0 and answer["by_subsystem"] == []
    assert answer["failures"]["total"] == total


def test_a_count_that_cannot_be_read_raises_and_is_never_zero():
    db = MagicMock()
    db.execute.side_effect = RuntimeError("no such table")

    with pytest.raises(RuntimeError):
        count_failures(db, uuid.uuid4(), datetime.utcnow())
