"""``ActivityService.get_agent_reports``: a failed read of one agent's newest Deliverable costs only that path.

The read ran with no savepoint and its failure was passed over. On Postgres the failed statement left the
transaction refusing every later statement, so every agent read after it answered status "error", and so did
whatever the caller ran next on the session. It now runs in a savepoint (``services.agent_latest_deliverable``)
and is logged: the agent whose read failed keeps its report without a path, the next agent's report reads as
usual, and the session stays usable.
"""
from __future__ import annotations

import json
from uuid import UUID

import pytest
from sqlalchemy import text

from tests.helpers_prd299 import drop_workspace, make_workspace

TABLES = ("heartbeat_results", "agents")


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _agent(s, ws, name):
    return s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status) VALUES (:n, 'custom', CAST(:w AS uuid), "
        "'active') RETURNING id"), {"n": name, "w": ws}).scalar()


def _beat(s, ws, agent):
    s.execute(text(
        "INSERT INTO heartbeat_results (source_type, source_id, workspace_id, status, findings) VALUES "
        "('agent', :sid, CAST(:w AS uuid), 'success', CAST(:f AS jsonb))"),
        {"sid": str(agent), "w": ws, "f": json.dumps([{"check": "llm_analysis", "detail": "Prices are steady"}])})


@pytest.fixture
def two_agents(new_session):
    ws = make_workspace(new_session, "agent-reports-savepoint")
    s = new_session()
    first, second = _agent(s, ws, "Scout"), _agent(s, ws, "Probe")
    _beat(s, ws, first)
    _beat(s, ws, second)
    s.commit()
    s.close()
    yield ws, first, second
    drop_workspace(new_session, ws, TABLES)


def test_a_failed_deliverable_read_leaves_the_other_agents_reports_readable(two_agents, new_session, monkeypatch):
    import services.agent_latest_deliverable as latest
    from services.activity_service import ActivityService

    ws, first, second = two_agents
    # The first agent's read divides by zero in Postgres; the second agent's reads a path.
    failing = text("SELECT CAST(1 / (CAST(:agent_id AS integer) - :failing) AS text) AS file_path "
                   "WHERE CAST(:ws_id AS text) IS NOT NULL").bindparams(failing=first)
    monkeypatch.setattr(latest, "LATEST_FILE_PATH", failing)
    s = new_session()

    reports = ActivityService(s, UUID(ws)).get_agent_reports(agent_ids=[first, second])["reports"]

    by_agent = {report["agent_id"]: report for report in reports}
    assert by_agent[first]["status"] == "completed" and by_agent[first]["latest_file_path"] is None
    assert by_agent[second]["status"] == "completed"                    # before: "error", the transaction aborted
    assert by_agent[second]["latest_file_path"] is not None
    assert s.execute(text("SELECT 1")).scalar() == 1                    # the caller's session is still usable
    s.close()
