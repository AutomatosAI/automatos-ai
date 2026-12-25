"""``workflow_runs.record``: what each step of a run is doing or did. Written only while the run's row is locked.

    {"steps": {"approve": {"state": "waiting", "began": …, "since": …, "why": "waits for an owner or admin"}}}

A step that is not in it has not begun."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Mapping, Optional

from core.models.workflow_definitions import WorkflowRun

STEPS, PAUSED_BECAUSE = "steps", "paused_because"
WAITING, WORKING = "waiting", "working"
DONE, OFF, FAILED, STOPPED = "done", "off", "failed", "stopped"
OVER = (DONE, OFF, FAILED, STOPPED)

Entry = Dict[str, Any]


def steps(run: WorkflowRun) -> Mapping[str, Entry]:
    return (run.record or {}).get(STEPS, {})


def entry(run: WorkflowRun, step_id: str) -> Entry:
    return dict(steps(run).get(step_id, {}))


def write(run: WorkflowRun, step_id: str, **changes: Any) -> Entry:
    """Change some fields of a step's entry. A None takes the field out."""
    new = {name: value for name, value in {**entry(run, step_id), **changes}.items() if value is not None}
    run.record = {**(run.record or {}), STEPS: {**steps(run), step_id: new}}
    return new


def paused(run: WorkflowRun, why: Optional[str]) -> Dict[str, Any]:
    """The record, saying why the run is paused, or no longer saying it."""
    kept = {name: value for name, value in (run.record or {}).items() if name != PAUSED_BECAUSE}
    return {**kept, PAUSED_BECAUSE: why} if why else kept


def moment(value: Optional[str]) -> Optional[datetime]:
    return datetime.fromisoformat(value) if value else None
