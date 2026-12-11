"""The analytics tools read their numbers within bounds, answer a failure in a fixed sentence, and count
what the calling turn reaches.

* ``days`` (and platform_get_agent_ranking's ``limit``) is read as a whole number from 1 to a named
  maximum (``modules.tools.discovery.read_bounds``); one that is absent or not a number reads as the default.
* platform_get_agent_ranking ranks by one of its four metrics only, and reads every agent's figures in
  one grouped query; its answer is the same as before.
* The enhanced analytics compare times in the clock the columns are stored in: UTC, without a zone.
* A failed enhanced analytics read answers ``ANALYTICS_READ_FAILED``; the detail goes to the log.
* platform_workspace_stats, in a room's turn only, counts no document a team limits or a person keeps;
  every other turn counts every document in the workspace.
* platform_get_activity_feed reads its ``limit`` as a whole number from 1 to its maximum.

Real Postgres through ``db_session`` (rolled back after each test) where rows are read.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from sqlalchemy import event, text

from core.security.room_turn import RoomTurn, room_turn
from modules.tools.discovery import handlers_analytics as ha
from modules.tools.discovery import handlers_analytics_enhanced as hae
from modules.tools.discovery.read_bounds import LOOK_BACK_DAYS_DEFAULT, LOOK_BACK_DAYS_MAX, bounded_whole_number

DETAIL = "duplicate key value violates unique constraint at db-host-example:5432"


def _run(handler, db, ws, params=None):
    return asyncio.run(handler(db, ws, params or {}))


def _utc(**ago) -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(**ago)


# ── the bounds ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("asked, read", [
    (None, 30), ("abc", 30), (True, 30), ([7], 30), (float("inf"), 30), ("7", 7), (7.9, 7), (0, 1), (-5, 1),
    (10 ** 12, 366),
])
def test_a_number_reads_as_a_whole_number_within_its_bounds(asked, read):
    assert bounded_whole_number(asked, LOOK_BACK_DAYS_DEFAULT, LOOK_BACK_DAYS_MAX) == read


def test_a_look_back_that_is_no_number_or_too_long_reads_within_bounds(db_session, seed_workspace):
    ws = UUID(seed_workspace())
    assert _run(ha.get_llm_usage, db_session, ws, {"days": "abc"})["period_days"] == LOOK_BACK_DAYS_DEFAULT
    assert _run(ha.get_cost_breakdown, db_session, ws, {"days": 10 ** 12})["period_days"] == LOOK_BACK_DAYS_MAX
    assert _run(hae.get_error_rates, db_session, ws, {"days": 10 ** 12})["period_days"] == LOOK_BACK_DAYS_MAX


# ── failures ─────────────────────────────────────────────────────────────────

ENHANCED = (
    hae.get_success_rate, hae.get_completion_time, hae.get_error_rates, hae.get_queue_depth,
    hae.get_efficiency_score, hae.get_cost_per_execution, hae.get_peak_hours, hae.get_bottlenecks,
    hae.get_predictive_alerts, hae.get_agent_ranking, hae.get_sla_compliance,
)


@pytest.mark.parametrize("handler", ENHANCED, ids=lambda h: h.__name__)
def test_a_failed_analytics_read_answers_a_fixed_sentence(handler, caplog):
    db = MagicMock()
    db.query.side_effect = RuntimeError(DETAIL)
    with caplog.at_level(logging.ERROR, logger=hae.__name__):
        out = _run(handler, db, UUID(int=1))
    assert out == {"success": False, "error": hae.ANALYTICS_READ_FAILED}
    assert DETAIL in caplog.text


def test_a_ranking_by_an_unknown_metric_is_refused_by_name():
    db = MagicMock()
    out = _run(hae.get_agent_ranking, db, UUID(int=1), {"metric": "name"})
    assert out == {"success": False, "error": hae.UNKNOWN_RANKING_METRIC}
    assert all(metric in out["error"] for metric in hae.RANKING_METRICS)
    db.query.assert_not_called()


# ── the ranking ──────────────────────────────────────────────────────────────

def _agent(db, ws, name, status="active") -> int:
    return db.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status) VALUES (:n, 'custom', CAST(:ws AS uuid), :s) "
        "RETURNING id"), {"n": name, "ws": str(ws), "s": status}).scalar_one()


def _run_of(db, ws, agent_id, status, seconds=None):
    started = _utc(hours=2)
    completed = started + timedelta(seconds=seconds) if seconds is not None else None
    db.execute(text(
        "INSERT INTO workflow_executions (workspace_id, agent_id, status, started_at, completed_at) "
        "VALUES (CAST(:ws AS uuid), :a, :s, :start, :done)"),
        {"ws": str(ws), "a": agent_id, "s": status, "start": started, "done": completed})


@pytest.fixture
def fleet(db_session, seed_workspace):
    """Two agents with runs, one with none, one inactive; a run of the first agent in another workspace."""
    ws, other = UUID(seed_workspace()), UUID(seed_workspace())
    ids = {name: _agent(db_session, ws, name) for name in ("Roaster", "Barista", "Idle")}
    _agent(db_session, ws, "Retired", status="inactive")
    for status, seconds in (("completed", 60), ("completed", 120), ("failed", None)):
        _run_of(db_session, ws, ids["Roaster"], status, seconds)
    _run_of(db_session, ws, ids["Barista"], "completed", 2)
    _run_of(db_session, other, ids["Roaster"], "completed", 1)
    db_session.flush()
    return db_session, ws, ids


def test_the_ranking_reads_every_agents_figures_in_one_query_with_the_same_answer(fleet):
    db, ws, ids = fleet
    selects = []

    def count(conn, cursor, statement, *_rest):
        if statement.lstrip().upper().startswith("SELECT"):
            selects.append(statement)

    connection = db.connection()
    event.listen(connection, "before_cursor_execute", count)
    try:
        out = _run(hae.get_agent_ranking, db, ws)
    finally:
        event.remove(connection, "before_cursor_execute", count)

    assert len(selects) == 1
    assert [(r["name"], r["rank"], r["performance_score"]) for r in out["agent_rankings"]] == [
        ("Barista", 1, 74.0), ("Roaster", 2, 33.5), ("Idle", 3, 30.0)]
    roaster = out["agent_rankings"][1]
    assert roaster == {"agent_id": ids["Roaster"], "name": "Roaster", "agent_type": "custom",
                       "performance_score": 33.5, "success_rate": 66.7, "avg_response_time": 90.0,
                       "tasks_completed": 3, "rank": 2}
    assert (out["total_agents"], out["top_performer"]["name"], out["average_score"], out["ranked_by"]) == (
        3, "Barista", 45.8, "performance_score")


def test_the_ranking_lists_from_one_to_its_maximum_agents(fleet):
    db, ws, _ = fleet
    assert len(_run(hae.get_agent_ranking, db, ws, {"limit": -1})["agent_rankings"]) == 1
    assert len(_run(hae.get_agent_ranking, db, ws, {"limit": "all"})["agent_rankings"]) == 3
    by_runs = _run(hae.get_agent_ranking, db, ws, {"metric": "tasks_completed", "limit": 10 ** 9})
    assert [r["name"] for r in by_runs["agent_rankings"]][:2] == ["Roaster", "Barista"]


# ── the clock ────────────────────────────────────────────────────────────────

@pytest.fixture
def far_east_clock():
    """The process clock fourteen hours ahead of UTC, as on a host set to a far-east zone."""
    before = os.environ.get("TZ")
    os.environ["TZ"] = "XYZ-14"
    time.tzset()
    yield
    if before is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = before
    time.tzset()


def test_the_last_hours_queue_is_read_in_utc_whatever_the_hosts_zone(db_session, seed_workspace, far_east_clock):
    ws = UUID(seed_workspace())
    db_session.execute(text(
        "INSERT INTO workflow_executions (workspace_id, status, started_at) VALUES (CAST(:ws AS uuid), 'pending', :t)"),
        {"ws": str(ws), "t": _utc(minutes=30)})
    db_session.flush()
    out = _run(hae.get_queue_depth, db_session, ws)
    assert (out["total_pending"], out["high_priority"]) == (1, 1)


# ── the documents a turn reaches ─────────────────────────────────────────────

def _document(db, ws, name, team_access, is_shared) -> None:
    db.execute(text(
        "INSERT INTO documents (workspace_id, filename, original_filename, status, team_access, is_shared, upload_date) "
        "VALUES (CAST(:ws AS uuid), :n, :n, 'completed', CAST(:t AS varchar[]), :s, NOW())"),
        {"ws": str(ws), "n": name, "t": team_access, "s": is_shared})


def test_a_rooms_turn_counts_only_the_documents_it_reaches(db_session, seed_workspace):
    ws = UUID(seed_workspace())
    for name, team_access, is_shared in (("pricing.md", [], True), ("faq.md", None, None),
                                         ("margins.md", ["finance"], True), ("notes.md", [], False)):
        _document(db_session, ws, name, team_access, is_shared)
    db_session.flush()

    def documents():
        return _run(ha.workspace_stats, db_session, ws)["resources"]["documents"]

    assert documents() == 4
    with room_turn(RoomTurn(room_id="room-example", workspace_id=str(ws), asker_id=1)):
        assert documents() == 2


# ── the activity feed ────────────────────────────────────────────────────────

@pytest.fixture
def feed_limits(monkeypatch):
    """The limit each activity feed read was given; the feed itself is a stand-in."""
    import services.activity_service as activity_service

    asked: list = []

    class _Feed:
        def __init__(self, db, workspace_id):
            pass

        def get_feed(self, **kwargs):
            asked.append(kwargs["limit"])
            return {"items": [], "total": 0}

    monkeypatch.setattr(activity_service, "ActivityService", _Feed)
    return asked


def test_the_activity_feed_lists_from_one_to_its_maximum_items(feed_limits):
    from modules.tools.discovery.handlers_activity import get_activity_feed

    for limit in ("many", 0, -5, 10 ** 6, 7):
        assert _run(get_activity_feed, None, UUID(int=1), {"limit": limit})["success"] is True
    assert feed_limits == [20, 1, 1, 50, 7]
