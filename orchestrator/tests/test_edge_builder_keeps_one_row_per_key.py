"""The nightly tool-routing build keeps one row for each preference and each edge.

Most keys leave a column empty (a preference has no intent cluster, an edge may have no agent), and
Postgres counts NULLs as distinct, so an insert that relies on the unique key adds one more copy a
night. The router adds up every copy it reads, so a copy is a wrong ranking.

Real Postgres, in a transaction rolled back at the end.
"""
from __future__ import annotations

import uuid
from datetime import datetime

import pytest

from core.models import Agent
from core.models.tool_routing import ToolRoutingAffinity, ToolRoutingEdge
from core.services import edge_builder
from tests import helpers_prd288_w1_modules as h

NOW = datetime(2026, 12, 1, 3, 0, 0)


@pytest.fixture
def db(test_engine):
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


def _agent(db, ws) -> int:
    agent = Agent(name="Scout", agent_type="chatbot", description="", status="active", configuration={},
                  workspace_id=ws, created_by="test", owner_type="workspace", owner_id=str(ws))
    db.add(agent)
    db.flush()
    return agent.id


def _preference(action: str, ws, agent_id: int, weight: float) -> dict:
    return {
        "action_name": action, "affinity_type": "agent_prefers", "workspace_id": str(ws), "agent_id": agent_id,
        "intent_cluster_id": None, "weight": weight, "confidence": 0.5, "sample_count": 4,
    }


def test_a_second_build_replaces_a_preference_and_clears_the_copies(db):
    ws = h.workspace(db)
    agent_id, action = _agent(db, ws), f"test_{uuid.uuid4().hex}"
    for _night in range(2):  # the copies two earlier builds left
        db.add(ToolRoutingAffinity(**{**_preference(action, ws, agent_id, 0.2), "workspace_id": ws, "last_updated": NOW}))
    db.flush()

    assert edge_builder._upsert_affinities(db, [_preference(action, ws, agent_id, 0.7)]) == 1
    assert edge_builder._upsert_affinities(db, [_preference(action, ws, agent_id, 0.9)]) == 1

    rows = db.query(ToolRoutingAffinity).filter(ToolRoutingAffinity.action_name == action).all()
    assert [row.weight for row in rows] == [0.9]


def _write_edge(db, action: str, ws, agent_id, weight: float) -> None:
    edge_builder._upsert_edge_row(db, action, "next", "used_after", ws and str(ws), agent_id, weight, 0.5, 4, NOW)


def test_an_edge_is_replaced_whatever_its_key_leaves_empty(db):
    ws = h.workspace(db)
    agent_id, action = _agent(db, ws), f"test_{uuid.uuid4().hex}"
    scopes = [(ws, agent_id), (ws, None), (None, None)]
    for weight in (1.0, 2.0):
        for scope_ws, scope_agent in scopes:
            _write_edge(db, action, scope_ws, scope_agent, weight)

    rows = db.query(ToolRoutingEdge).filter(ToolRoutingEdge.from_action == action).all()
    assert {(row.workspace_id, row.agent_id) for row in rows} == set(scopes)
    assert [row.weight for row in rows] == [2.0] * 3
