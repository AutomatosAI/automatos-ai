"""The older template routes (``/api/workflow-templates``) on a Playbook row.

- A template made through ``POST`` belongs to the caller's workspace: the reads, the edit and the delete find it
  there. Before, the row was written with no workspace, so the create answered success and every later call on it
  answered 404.
- A template deleted through ``DELETE`` first has its trigger subscriptions switched off and its cron job taken off
  the scheduler, as the Playbook delete does. Before, the row went and both kept firing for a Playbook that was gone.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS
from uuid import UUID

import pytest


@pytest.fixture
def shop(db_session, seed_workspace):
    ws = UUID(seed_workspace())
    ctx = NS(workspace_id=ws, user_id="2", user=NS(id="2", email="owner@harbourline.example"))
    return NS(db=db_session, ws=ws, ctx=ctx)


def _body(template_id):
    return {"template_id": template_id, "name": "Weekly price list", "description": "Legacy template",
            "template_definition": {"steps": []}}


def test_a_template_made_here_is_found_in_the_callers_workspace(shop):
    from api.workflow_templates import create_workflow_template, get_workflow_template

    template_id = f"legacy-{uuid.uuid4().hex[:8]}"
    created = create_workflow_template(template_data=_body(template_id), ctx=shop.ctx, db=shop.db)

    assert created["template"]["workspace_id"] == str(shop.ws)
    found = get_workflow_template(template_id, ctx=shop.ctx, db=shop.db)          # before: 404
    assert found["template_id"] == template_id


class _Scheduler:
    def __init__(self):
        self.unscheduled = []

    def unschedule_playbook(self, playbook_id):
        self.unscheduled.append(playbook_id)


def test_a_deleted_template_stops_its_triggers_and_its_timer(shop, monkeypatch):
    from config import config
    from core.models.core import WorkflowTemplate
    from api.workflow_templates import delete_workflow_template

    scheduler, cleaned = _Scheduler(), []
    monkeypatch.setattr(config, "RECIPE_SCHEDULER_ENABLED", True)
    monkeypatch.setattr("services.playbook_scheduler.get_playbook_scheduler", lambda: scheduler)
    monkeypatch.setattr("api.workflow_recipes._cleanup_trigger_subscriptions",
                        lambda playbook_id, db: cleaned.append(playbook_id))
    row = WorkflowTemplate(template_id=f"legacy-{uuid.uuid4().hex[:8]}", name="Weekly price list",
                           description="Legacy template", workspace_id=shop.ws, template_definition={"steps": []},
                           steps=[], created_by="test")
    shop.db.add(row)
    shop.db.flush()
    playbook_id, template_id = row.id, row.template_id

    answer = delete_workflow_template(template_id, ctx=shop.ctx, db=shop.db)

    assert answer["template_id"] == template_id
    assert scheduler.unscheduled == [playbook_id] and cleaned == [playbook_id]    # before: [] and []
