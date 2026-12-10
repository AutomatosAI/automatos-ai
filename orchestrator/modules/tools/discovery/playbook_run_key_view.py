"""PRD-299 US-103: a Playbook run as platform_get_playbook_execution gives it to a server key holding
playbooks:read.

A run's results are the workspace's, and a key reads them as the owner does: its status, its final output,
each step's preview and a step's whole output. A run that stopped to ask the owner (F140, and a review gate
that hands the decision to a person, PRD-298) keeps the question in three places, and a question waiting
for a person is not a key's:

- the run's ``error_message`` ("Needs you: <question>", or "Dismissed by the owner: <question>" once the
  owner dismissed it): the key reads that the run stopped for the owner, never the question;
- the step that asked (the run's ``needs_owner`` marker names it): its preview and its whole output are
  the question, and the key reads neither.

Pure but for one read of the runs' markers, in the caller's workspace. Any other turn's answer is left as
it is.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from sqlalchemy.orm import Session

WAITS_FOR_THE_OWNER = "Needs the owner: this run stopped for a question the owner answers in Questions."
DISMISSED_BY_THE_OWNER = "Dismissed by the owner: the run closed when the owner dismissed its question."
ASKED_THE_OWNER = "This step asked the owner a question; it is theirs, so it is not shown here."


def _error_seen(error: Any) -> Any:
    """A run's error, without a question to the owner."""
    from services.playbook_owner_ask import DISMISSED, NEEDS_YOU

    text = str(error or "")
    if text.startswith(NEEDS_YOU):
        return WAITS_FOR_THE_OWNER
    if text.startswith(DISMISSED):
        return DISMISSED_BY_THE_OWNER
    return error


def _asking_steps(db: Session, workspace_id: Any, execution_ids: List[Any]) -> Dict[str, str]:
    """Each run's step that asked the owner, by execution id (its ``needs_owner`` marker)."""
    from core.models.core import RecipeExecution
    from services.playbook_owner_ask import STOPPED_KEY

    wanted = [str(i) for i in execution_ids if i]
    if not wanted:
        return {}
    rows = (db.query(RecipeExecution.execution_id, RecipeExecution.execution_metadata)
            .filter(RecipeExecution.workspace_id == workspace_id, RecipeExecution.execution_id.in_(wanted)).all())
    asked: Dict[str, str] = {}
    for execution_id, metadata in rows:
        stopped = metadata.get(STOPPED_KEY) if isinstance(metadata, Mapping) else None
        if isinstance(stopped, Mapping) and stopped.get("step") is not None:
            asked[str(execution_id)] = str(stopped["step"])
    return asked


def _step_seen(step: Any, asked: Optional[str]) -> Any:
    if not isinstance(step, Mapping) or asked is None or str(step.get("step")) != asked:
        return step
    kept = {key: value for key, value in step.items() if key not in ("output_preview", "output", "saved", "note")}
    return {**kept, "asked_the_owner": ASKED_THE_OWNER}


def _run_seen(run: Mapping[str, Any], asked: Optional[str]) -> Dict[str, Any]:
    seen = dict(run)
    if "error_message" in seen:
        seen["error_message"] = _error_seen(seen["error_message"])
    if isinstance(seen.get("step_results"), list):
        seen["step_results"] = [_step_seen(step, asked) for step in seen["step_results"]]
    if isinstance(seen.get("step_output"), Mapping):
        seen["step_output"] = _step_seen(seen["step_output"], asked)
    return seen


def seen_as_a_visitor() -> bool:
    """A key's turn reads a Playbook as a visitor, unless its server key holds playbooks:read (PRD-299 US-103)."""
    from core.auth.scopes import PLAYBOOKS_READ
    from core.security.surface import visitor_view

    return visitor_view(PLAYBOOKS_READ)


def run_as_a_key_reads_it(db: Session, workspace_id: Any, result: Any) -> Any:
    """``result`` (platform_get_playbook_execution's answer) as a server key's turn reads it (see the
    module); any other turn's, as it is."""
    from core.security.surface import server_key_turn

    if not server_key_turn() or not (isinstance(result, dict) and result.get("success")):
        return result
    one = result.get("execution") if isinstance(result.get("execution"), Mapping) else None
    listed = [run for run in result.get("executions") or [] if isinstance(run, Mapping)]
    asked = _asking_steps(db, workspace_id, [run.get("execution_id") for run in ([one] if one else []) + listed])
    out = dict(result)
    if one is not None:
        out["execution"] = _run_seen(one, asked.get(str(one.get("execution_id"))))
    if listed:
        out["executions"] = [_run_seen(run, asked.get(str(run.get("execution_id")))) for run in listed]
    return out


__all__ = ["ASKED_THE_OWNER", "DISMISSED_BY_THE_OWNER", "WAITS_FOR_THE_OWNER", "run_as_a_key_reads_it",
           "seen_as_a_visitor"]
