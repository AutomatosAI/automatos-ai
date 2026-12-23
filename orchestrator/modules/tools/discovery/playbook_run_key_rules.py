"""PRD-299 wave 4 (playbooks): how the three run actions find a Playbook and a run, and what a server key's rerun
may change.

platform_analyze_playbook_execution, platform_cancel_playbook_execution and platform_rerun_playbook_execution name a
Playbook by ``playbook_id`` and one of its runs by ``execution_id``. On every turn each is read one way only:

- ``playbook_id``: a whole number from 1 (never a bool) or a string of digits, naming a Playbook of the workspace
  (``owner_type`` workspace: never a Marketplace row or another workspace's); any other answers
  ``PLAYBOOK_NOT_FOUND``;
- ``execution_id``: a run's execution id (``exec-`` or ``rerun-`` and 12 hex digits) or its number, of a run of that
  Playbook in the workspace; any other answers ``RUN_NOT_FOUND``.

An analysis reads only a finished run (``NOT_FINISHED`` otherwise), and never a run a public widget turn started
(``WIDGET_RUN``: such a run teaches the Playbook nothing, as the run's own learning holds, F155).

On a server key's turn a rerun's ``step_overrides`` are bounded (``overrides_problem``): at most ``KEY_MOST_STEPS``
entries, each a step of the Playbook given only a ``prompt_template`` of at most ``KEY_PROMPT_CHARS`` characters,
and never a review step or a step that runs a command or a session on a computer
(``playbook_key_fields.kept_step_problem``). A rerun a key asks for carries the key's mark (``run_mark``).
"""
from __future__ import annotations

import re
from typing import Any, Dict, NamedTuple, Optional

from sqlalchemy.orm import Session

PLAYBOOK_NOT_FOUND = "Playbook not found"
RUN_NOT_FOUND = "Run not found for this Playbook"
NOT_FINISHED = ("This run has not finished yet ({status}), so it was not analysed and nothing was stored. Analyse it "
                "once it has completed, failed or been cancelled.")
WIDGET_RUN = ("This run was started from the public chat widget, so it is not analysed: a visitor's run teaches the "
              "Playbook nothing. Nothing was stored.")
OVERRIDES_NOT_AN_OBJECT = "step_overrides is an object of {step_id: {\"prompt_template\": \"...\"}}. No run was started."
TOO_MANY_OVERRIDES = "A key's rerun changes at most {most} steps' prompts, and this one names {count}. No run was started."
UNKNOWN_STEP = "This Playbook has no step '{step_id}'. No run was started."
ONLY_A_PROMPT = ("step_overrides['{step_id}'] gives only a prompt_template, a text of 1 to {chars:,} characters. "
                 "No run was started.")
REVIEW_STEP = ("Step '{step_id}' is a review: what it checks is the owner's, so a key does not give it another "
               "prompt, even for one run. No run was started.")
HOST_STEP = ("Step '{step_id}' runs a command or a session on a computer, so a key does not give it another prompt. "
             "No run was started.")
FINISHED_STATUSES = ("completed", "failed", "cancelled")
LARGEST_ID = 2_147_483_647
EXECUTION_ID = re.compile(r"(exec|rerun)-[0-9a-f]{12}")
PROMPT = "prompt_template"


class Found(NamedTuple):
    """The Playbook and the run a call names, or the sentence saying neither is there."""

    playbook: Any = None
    run: Any = None
    error: Optional[str] = None


def playbook_number(value: Any) -> Optional[int]:
    """The Playbook id ``value`` names (see the module), or None."""
    from core.security.playbook_key_targets import playbook_number as as_number

    number = as_number(value)
    return number if number is not None and 1 <= number <= LARGEST_ID else None


def run_address(value: Any) -> Optional[str]:
    """The run ``value`` names, as the run lookup reads it: an execution id, or a number as its digits; else None."""
    if isinstance(value, str) and EXECUTION_ID.fullmatch(value):
        return value
    number = playbook_number(value)
    return str(number) if number is not None else None


def the_playbook(db: Session, workspace_id: Any, said: Any) -> Any:
    """The workspace's own Playbook ``said`` names, or None."""
    from core.models.core import WorkflowTemplate

    number = playbook_number(said)
    if number is None:
        return None
    return db.query(WorkflowTemplate).filter(WorkflowTemplate.id == number,
                                             WorkflowTemplate.workspace_id == workspace_id,
                                             WorkflowTemplate.owner_type == "workspace").first()


def the_run(db: Session, playbook: Any, said: Any) -> Any:
    """The run of ``playbook`` ``said`` names (its execution id, else its number), or None."""
    from fastapi import HTTPException

    from api.playbook_address import run_of

    address = run_address(said)
    if address is None:
        return None
    try:
        return run_of(db, playbook, address)
    except HTTPException:
        return None


def found(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Found:
    """The Playbook and the run the call names (see the module)."""
    playbook = the_playbook(db, workspace_id, params.get("playbook_id"))
    if playbook is None:
        return Found(error=PLAYBOOK_NOT_FOUND)
    run = the_run(db, playbook, params.get("execution_id"))
    return Found(playbook, run) if run is not None else Found(error=RUN_NOT_FOUND)


def analysis_refusal(run: Any) -> Optional[str]:
    """Why the run is not analysed: it has not finished, or a widget turn started it. None when it may be."""
    from core.security.surface import widget_born

    if run.status not in FINISHED_STATUSES:
        return NOT_FINISHED.format(status=run.status)
    if widget_born(run.execution_metadata if isinstance(run.execution_metadata, dict) else None):
        return WIDGET_RUN
    return None


def _steps_by_id(playbook: Any) -> Dict[str, Any]:
    steps = playbook.steps if isinstance(playbook.steps, list) else []
    return {str(step.get("step_id")): (index, step) for index, step in enumerate(steps, start=1)
            if isinstance(step, dict) and step.get("step_id")}


def _override_problem(db: Session, steps: Dict[str, Any], step_id: str, override: Any) -> Optional[str]:
    from modules.tools.discovery.playbook_key_fields import KEY_PROMPT_CHARS, REVIEW_GATE, kept_step_problem

    if step_id not in steps:
        return UNKNOWN_STEP.format(step_id=step_id[:80])
    prompt = override.get(PROMPT) if isinstance(override, dict) else None
    if set(override if isinstance(override, dict) else ()) != {PROMPT} or not isinstance(prompt, str) \
            or not 1 <= len(prompt) <= KEY_PROMPT_CHARS:
        return ONLY_A_PROMPT.format(step_id=step_id[:80], chars=KEY_PROMPT_CHARS)
    index, step = steps[step_id]
    if kept_step_problem(db, step, index) is None:
        return None
    return (REVIEW_STEP if step.get(REVIEW_GATE) else HOST_STEP).format(step_id=step_id[:80])


def overrides_problem(db: Session, playbook: Any, overrides: Any) -> Optional[str]:
    """Why a key's ``step_overrides`` are refused (see the module), or None. One refused entry refuses them all."""
    from modules.tools.discovery.playbook_key_fields import KEY_MOST_STEPS

    if overrides in (None, {}):
        return None
    if not isinstance(overrides, dict):
        return OVERRIDES_NOT_AN_OBJECT
    if len(overrides) > KEY_MOST_STEPS:
        return TOO_MANY_OVERRIDES.format(most=KEY_MOST_STEPS, count=len(overrides))
    steps = _steps_by_id(playbook)
    for step_id, override in overrides.items():
        problem = _override_problem(db, steps, str(step_id), override)
        if problem:
            return problem
    return None


def run_mark() -> Optional[Dict[str, Any]]:
    """On a server key's turn, the mark a run it asks for carries (``KEY_RUN_METADATA``: the key's ``sdk:<id>``);
    None on every other turn."""
    from core.auth.server_key_gate import KEY_RUN_METADATA
    from core.security.surface import server_key_principal

    principal = server_key_principal()
    return {KEY_RUN_METADATA: principal} if principal else None


__all__ = ["FINISHED_STATUSES", "Found", "NOT_FINISHED", "PLAYBOOK_NOT_FOUND", "RUN_NOT_FOUND", "WIDGET_RUN",
           "analysis_refusal", "found", "overrides_problem", "playbook_number", "run_address", "run_mark",
           "the_playbook", "the_run"]
