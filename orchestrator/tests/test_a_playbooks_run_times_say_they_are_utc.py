"""A Playbook run's times carry their offset, in the list of runs and in the run itself.

They were sent without one, and a browser reads such a time as local: at UTC+1 a run that had
just started read "1h" ago.
"""
from __future__ import annotations

import uuid
from datetime import datetime

from tests import test_f277_a_playbook_is_found_by_the_number_the_list_shows as f277

cafe = f277.cafe  # a workspace with its playbooks


def _run(cafe, playbook, **times):
    from core.models.core import RecipeExecution

    run = RecipeExecution(execution_id=f"exec-{uuid.uuid4().hex[:12]}", recipe_id=playbook.id,
                          workspace_id=cafe.ws, status="running", **times)
    cafe.db.add(run)
    cafe.db.flush()
    return run


def _times(answer):
    return answer["started_at"], answer["completed_at"]


def test_the_list_and_the_run_send_utc_times_with_their_offset(cafe):
    from api.workflow_recipes import get_recipe_execution_detail, list_recipe_executions

    playbook = f277._playbook(cafe)
    ended = _run(cafe, playbook, started_at=datetime(2026, 9, 22, 9, 30), completed_at=datetime(2026, 9, 22, 9, 31))
    going = _run(cafe, playbook, started_at=datetime(2026, 9, 22, 9, 0))

    listed = list_recipe_executions(playbook.template_id, ctx=cafe.ctx, status=None, skip=0, limit=20, db=cafe.db)
    detail = get_recipe_execution_detail(playbook.template_id, ended.execution_id, ctx=cafe.ctx, db=cafe.db)

    ended_times = ("2026-09-22T09:30:00+00:00", "2026-09-22T09:31:00+00:00")
    assert [(run["execution_id"], *_times(run)) for run in listed["items"]] == [
        (ended.execution_id, *ended_times),
        (going.execution_id, "2026-09-22T09:00:00+00:00", None),
    ]
    assert _times(detail) == ended_times
