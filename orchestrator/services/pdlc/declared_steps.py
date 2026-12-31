"""What the saved version that a run follows says about its steps: a step's name alone proves nothing, anybody can write one."""

from __future__ import annotations

from typing import Any, Dict, Mapping

from core.models.workflow_definitions import WorkflowRun, WorkflowVersion

# The checks that really merge a pull request.
MERGE_CHECKS = frozenset({"pdlc.merge-site-pr", "github.merge"})


def steps_by_id(saved: WorkflowVersion) -> Dict[str, Mapping[str, Any]]:
    """Raises whatever a file that cannot be read raises: the caller decides what that means."""
    from services.workflow_engine import store

    body = store.body_of(saved)
    steps = body.get("steps") if isinstance(body, Mapping) else ()
    return {str(step.get("id")): step for step in (steps or ()) if isinstance(step, Mapping) and step.get("id")}


def merges_for_real(db: Any, run: WorkflowRun, step_id: str = "merge") -> bool:
    """Whether ``step_id`` is, in this run's own version, a check that merges. A version that is gone or cannot be read says no."""
    saved = db.get(WorkflowVersion, (run.definition_id, run.version))
    if saved is None:
        return False
    try:
        return steps_by_id(saved).get(step_id, {}).get("check") in MERGE_CHECKS
    except Exception:  # noqa: BLE001 -- a saved file that cannot be read is no proof of a merge
        return False


__all__ = ["MERGE_CHECKS", "merges_for_real", "steps_by_id"]
