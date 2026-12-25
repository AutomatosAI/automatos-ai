"""PRD-315 2.7, 3.5: Heartbeat Activity on Analytics names each run, and a failed read is never zero heartbeats.

``GET /api/heartbeat/analytics`` gives each recent run a ``source_name``: its agent's name, or the workspace's for
the workspace's own run. An agent that is gone, or that belongs to another workspace, reads "Deleted agent".

Real Postgres, inside the suite's rolled-back transaction (``db_session``); not run locally, CI is the first run.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from sqlalchemy import text

from api.heartbeat import get_heartbeat_analytics
from services.mission_owner_names import DELETED_AGENT
from tests.test_prd291_activity_feed_agent_filter import MIGRATION_ONLY, _agent, _routine, _system_agent

NO_SUCH_AGENT = "2000000000"


@pytest.fixture
def world(db_session, seed_workspace):
    """Workspace W with an agent, and workspace V with an agent of its own."""
    db = db_session
    if not db.execute(text("SELECT to_regclass('heartbeat_results') IS NOT NULL")).scalar():
        db.execute(text(MIGRATION_ONLY["heartbeat_results"]))
    w, v = uuid.UUID(seed_workspace()), uuid.UUID(seed_workspace())
    return NS(db=db, w=w, v=v, scout=_agent(db, w, "Scout"), theirs=_agent(db, v, "Elsewhere"))


def _names(world) -> list:
    answer = get_heartbeat_analytics(ctx=NS(workspace_id=world.w), db=world.db)
    return [event["source_name"] for event in answer["recent_events"]]


def test_a_run_reads_by_the_name_of_its_agent(world):
    _routine(world.db, world.w, "agent", world.scout.id, 0.1)

    assert _names(world) == ["Scout"]


def test_a_platform_agent_reads_by_its_name_too(world):
    helper = _system_agent(world.db)
    _routine(world.db, world.w, "agent", helper.id, 0.1)

    assert _names(world) == [helper.name]


def test_the_workspace_s_own_run_reads_by_the_name_of_the_workspace(world):
    _routine(world.db, world.w, "orchestrator", world.w, 0.1)
    name = world.db.execute(text("SELECT name FROM workspaces WHERE id = CAST(:w AS uuid)"), {"w": str(world.w)}).scalar()

    assert _names(world) == [name]


def test_an_agent_that_is_gone_or_another_workspace_s_reads_as_a_deleted_agent(world):
    _routine(world.db, world.w, "agent", NO_SUCH_AGENT, 0.1)
    _routine(world.db, world.w, "agent", world.theirs.id, 0.2)

    assert _names(world) == [DELETED_AGENT, DELETED_AGENT]


def test_another_workspace_s_runs_never_show(world):
    _routine(world.db, world.v, "agent", world.theirs.id, 0.1)

    assert _names(world) == []


def test_a_runs_time_says_it_is_utc(world):
    """Sent without its offset, a browser reads it as local time."""
    _routine(world.db, world.w, "agent", world.scout.id, 0.1)
    answer = get_heartbeat_analytics(ctx=NS(workspace_id=world.w), db=world.db)

    assert [event["created_at"][-6:] for event in answer["recent_events"]] == ["+00:00"]


def test_a_primitives_health_row_is_no_heartbeat(world):
    _routine(world.db, world.w, "primitive", world.w, 0)
    answer = get_heartbeat_analytics(ctx=NS(workspace_id=world.w), db=world.db)

    assert answer["recent_events"] == [] and answer["today"]["total_heartbeats"] == 0


def test_a_read_that_fails_is_an_error_and_never_zero_heartbeats():
    db = MagicMock()
    db.execute.side_effect = RuntimeError("no such table")

    with pytest.raises(HTTPException) as refused:
        get_heartbeat_analytics(ctx=NS(workspace_id=uuid.uuid4()), db=db)

    assert refused.value.status_code == 500
    assert "no such table" not in str(refused.value.detail)
