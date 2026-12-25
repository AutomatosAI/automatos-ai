"""The times of a Playbook run and of a heartbeat say that they are UTC.

The columns hold UTC without a zone. Sent as they are stored, a browser reads them as its own local time, so the same
run showed two times on two pages.
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from uuid import UUID, uuid4

from core.models.core import RecipeExecution, WorkflowTemplate

STARTED, ENDED = datetime(2026, 12, 24, 9, 0), datetime(2026, 12, 24, 9, 5)
STARTED_SAID, ENDED_SAID = "2026-12-24T09:00:00+00:00", "2026-12-24T09:05:00+00:00"
CTX = NS(workspace_id=uuid4())


def _heartbeat(**fields) -> NS:
    return NS(**{"id": 1, "source_type": "orchestrator", "source_id": str(CTX.workspace_id), "source_name": "Bakery",
                 "status": "success", "findings": [], "actions_taken": [], "tokens_used": 0, "cost": 0.0,
                 "created_at": STARTED, **fields})


def _heartbeat_db():
    db = MagicMock()
    db.execute.return_value.fetchall.return_value = [_heartbeat()]
    db.execute.return_value.fetchone.return_value = NS(total=1, total_tokens=0, successes=1, errors=0)
    return db


def test_a_listed_playbook_run_carries_it():
    run = RecipeExecution(execution_id="exec-1", status="completed", started_at=STARTED, completed_at=ENDED).to_dict()
    assert (run["started_at"], run["completed_at"]) == (STARTED_SAID, ENDED_SAID)

    waiting = RecipeExecution(execution_id="exec-2", status="running", started_at=STARTED).to_dict()
    assert waiting["completed_at"] is None


def test_one_playbook_run_read_alone_carries_it(db_session, seed_workspace):
    from api.workflow_recipes import get_recipe_execution_detail

    ws = UUID(seed_workspace())
    playbook = WorkflowTemplate(template_id=f"times-{uuid4().hex[:8]}", name="Weekly menu", description="Writes it",
                                workspace_id=ws, template_definition={"steps": []}, steps=[], created_by="times-test")
    db_session.add(playbook)
    db_session.flush()
    run = RecipeExecution(execution_id=f"exec-{uuid4().hex[:12]}", recipe_id=playbook.id, workspace_id=ws,
                          status="completed", started_at=STARTED, completed_at=ENDED,
                          output_data={"total_duration_ms": 300000})
    db_session.add(run)
    db_session.flush()

    read = get_recipe_execution_detail(playbook.template_id, run.execution_id, ctx=NS(workspace_id=ws), db=db_session)

    assert (read["started_at"], read["completed_at"]) == (STARTED_SAID, ENDED_SAID)
    assert read["total_duration_ms"] == 300000


def test_the_workspaces_heartbeats_carry_it():
    from api.heartbeat import get_heartbeat_analytics, get_orchestrator_heartbeat_history

    history = get_orchestrator_heartbeat_history(limit=1, ctx=CTX, db=_heartbeat_db())
    assert [run["created_at"] for run in history["results"]] == [STARTED_SAID]

    analytics = get_heartbeat_analytics(ctx=CTX, db=_heartbeat_db())
    assert [event["created_at"] for event in analytics["recent_events"]] == [STARTED_SAID]


def test_an_agents_heartbeat_carries_it():
    from services.heartbeat_history import run_entry

    run = run_entry(_heartbeat())
    assert (run["created_at"], run["started_at"], run["completed_at"]) == (STARTED_SAID,) * 3
