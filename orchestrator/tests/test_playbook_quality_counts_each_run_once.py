"""A Playbook's stored quality score and its stored analyses count each run once, from the run alone.

- ``POST /api/workflow-recipes/{id}/assess-quality`` passed the caller's ``learnings`` into the reliability score,
  and every call folded into the Playbook's rolling ``quality_score``: the same run assessed ten times walked the
  score the dashboard shows. The route no longer reads ``learnings``, and a run moves the score the first time it
  is assessed only (``QUALITY_ASSESSED_AT`` on the run); a later assessment is answered and moves nothing.
  A run that has not finished (``FINISHED_RUN_STATUSES``) is answered and moves and stamps nothing, so a
  mid-run score is never kept.
- ``POST .../learn`` added an entry to ``learning_data["analyses"]`` on every call. A run analysed again now
  replaces its own entry, and ``learning_data`` is written as a new dict, so the change is saved.
"""
from __future__ import annotations

from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

RUN = "exec-quality-1"


def _run(**extra):
    return NS(execution_id=RUN, recipe_id=1, status="completed", step_results=[], output_data={},
              error_message=None, started_at=None, completed_at=None, execution_metadata={}, **extra)


def _playbook(score):
    return NS(id=1, steps=[], outputs={}, execution_config={}, quality_score=score)


def _service(*rows):
    from core.services.playbook_quality_service import PlaybookQualityService

    db = MagicMock()
    db.query.return_value.filter.return_value.first.side_effect = list(rows)
    return PlaybookQualityService(db=db)


def test_a_run_assessed_twice_moves_the_playbooks_score_once():
    from core.services.playbook_quality_service import QUALITY_ASSESSED_AT

    run, playbook = _run(), _playbook(0.2)
    service = _service(run, playbook, run, playbook)

    first = service.assess_quality(RUN)
    once = playbook.quality_score
    again = service.assess_quality(RUN)

    assert once != 0.2 and run.execution_metadata[QUALITY_ASSESSED_AT] == first["assessed_at"]
    assert playbook.quality_score == once                       # before: it moved again on the second call
    assert again["quality_score"] == first["quality_score"]


def test_a_run_assessed_while_running_moves_the_score_only_once_it_has_finished():
    from core.services.playbook_quality_service import QUALITY_ASSESSED_AT

    run, playbook = _run(), _playbook(0.2)
    run.status = "running"
    service = _service(run, playbook, run, playbook, run, playbook)

    mid_run = service.assess_quality(RUN)
    assert playbook.quality_score == 0.2                        # before: the mid-run score was folded in for good
    assert QUALITY_ASSESSED_AT not in run.execution_metadata

    run.status = "completed"
    finished = service.assess_quality(RUN)
    service.assess_quality(RUN)

    assert finished["quality_score"] != mid_run["quality_score"]
    assert playbook.quality_score == pytest.approx(0.3 * finished["quality_score"] + 0.7 * 0.2, abs=1e-4)
    assert run.execution_metadata[QUALITY_ASSESSED_AT] == finished["assessed_at"]


def test_the_route_does_not_read_the_callers_learnings(monkeypatch):
    from api import workflow_recipes
    from core.services.playbook_quality_service import PlaybookQualityService

    asked = []
    monkeypatch.setattr(workflow_recipes, "playbook_at", lambda db, ws, address: NS(id=1))
    monkeypatch.setattr(workflow_recipes, "run_of", lambda db, playbook, execution_id: NS(execution_id=RUN))
    monkeypatch.setattr(PlaybookQualityService, "assess_quality",
                        lambda self, execution_id, learnings=None, workspace_id=None: asked.append(learnings) or {})
    body = {"execution_id": RUN, "learnings": {"patterns": [{"severity": "high"}] * 3}}

    workflow_recipes.assess_execution_quality("1", ctx=NS(workspace_id=uuid4()), body=body, db=MagicMock())

    assert asked == [None]                                      # before: the caller's three high patterns


def _analysis(execution_id, analyzed_at):
    return {"execution_id": execution_id, "analyzed_at": analyzed_at, "patterns": [], "suggestions": [],
            "performance_metrics": {"total_steps": 0}}


@pytest.mark.parametrize("stored", [None, {"analyses": [{"execution_id": RUN, "analyzed_at": "earlier"}]}])
def test_a_run_analysed_again_replaces_its_own_entry(stored):
    from core.services.playbook_learning_service import PlaybookLearningService

    playbook = NS(id=1, learning_data=stored)
    service = PlaybookLearningService(db=MagicMock())

    service._update_learning_data(playbook, _analysis(RUN, "first"))
    service._update_learning_data(playbook, _analysis("exec-quality-2", "second"))
    service._update_learning_data(playbook, _analysis(RUN, "third"))

    entries = [(entry["execution_id"], entry["analyzed_at"]) for entry in playbook.learning_data["analyses"]]
    assert entries == [("exec-quality-2", "second"), (RUN, "third")]          # before: one entry per call
    assert stored is None or stored["analyses"] == [{"execution_id": RUN, "analyzed_at": "earlier"}]
