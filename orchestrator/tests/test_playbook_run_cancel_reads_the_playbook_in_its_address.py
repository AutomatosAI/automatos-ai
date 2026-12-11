"""``POST /api/workflow-recipes/{recipe_id}/executions/{execution_id}/cancel`` cancels a run of the Playbook
the address names.

The route found the run by its execution id and the workspace alone and never read ``recipe_id``: a cancel sent
under one Playbook's address stopped a run of another. It now finds the Playbook and its run as the other run
routes do (``api.playbook_address``): a run that is not the named Playbook's is not found and keeps running.
A run named by its number is answered with its own ``execution_id``, not the number it was sent.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from fastapi import HTTPException


@pytest.fixture
def kitchen(db_session, seed_workspace):
    ws = UUID(seed_workspace())
    ctx = NS(workspace_id=ws, user_id="2", user=NS(id="2", email="owner@harbourline.example"))
    return NS(db=db_session, ws=ws, ctx=ctx)


def _playbook(kitchen, name):
    from core.models.core import WorkflowTemplate

    row = WorkflowTemplate(template_id=f"cancel-{uuid.uuid4().hex[:8]}", name=name, description="cancel",
                           workspace_id=kitchen.ws, template_definition={"steps": []}, steps=[],
                           created_by="test")
    kitchen.db.add(row)
    kitchen.db.flush()
    return row


def _run(kitchen, playbook):
    from core.models.core import RecipeExecution

    run = RecipeExecution(execution_id=f"exec-{uuid.uuid4().hex[:12]}", recipe_id=playbook.id,
                          workspace_id=kitchen.ws, status="running", input_data={}, attempt_count=1,
                          triggered_by="test")
    kitchen.db.add(run)
    kitchen.db.flush()
    return run


def test_a_run_of_another_playbook_is_not_found_and_keeps_running(kitchen):
    from api.workflow_recipes import cancel_execution

    menu, prices = _playbook(kitchen, "Weekly menu"), _playbook(kitchen, "Price list")
    run = _run(kitchen, menu)

    with pytest.raises(HTTPException) as missing:                       # before: the menu's run was cancelled
        cancel_execution(prices.template_id, run.execution_id, ctx=kitchen.ctx, db=kitchen.db)

    assert missing.value.status_code == 404
    kitchen.db.refresh(run)
    assert run.status == "running"


def test_a_run_cancelled_by_its_number_answers_its_own_execution_id(kitchen, monkeypatch):
    import services.run_cancel as run_cancel
    from api.workflow_recipes import cancel_execution

    stopped = []
    monkeypatch.setattr(run_cancel, "cancel_playbook_run",
                        lambda db, execution, *, by, reason: stopped.append(execution.execution_id) or True)
    menu = _playbook(kitchen, "Weekly menu")
    run = _run(kitchen, menu)

    answer = cancel_execution(menu.template_id, str(run.id), ctx=kitchen.ctx, db=kitchen.db)

    assert answer == {"status": "cancelled", "execution_id": run.execution_id}    # before: the number it was sent
    assert stopped == [run.execution_id]
