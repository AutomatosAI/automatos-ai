"""What a server key reads on a Mission's card and its step cards: why it stopped, as one fixed sentence.

A Mission's card copies its run's stop detail into ``error_message`` and
``blocked_reason`` (services/orchestration_board_bridge.py), and a step's card copies
its step's failure detail there. That text can name the person who cancelled it,
carry the words a person wrote when they turned its plan down, or quote the budget
the owner set. A person who reads the board keeps it. A server key reading the
ticket list or one ticket gets one sentence per kind of stop instead, chosen from
the Mission's run state and stop reason, never from the text.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set
from uuid import UUID

from sqlalchemy.orm import Session

from core.auth.server_key_gate import is_server_key
from core.models.orchestration import OrchestrationRun, OrchestrationTask
from core.models.orchestration_enums import RunState, StopReason

MISSION_CARD_SOURCE = "orchestration"
STEP_CARD_SOURCE = "orchestration_task"
SENTENCE_CARD_SOURCES = (MISSION_CARD_SOURCE, STEP_CARD_SOURCE)
STOP_TEXT_FIELDS = ("error_message", "blocked_reason")

CANCELLED = "The Mission was cancelled."
PLAN_NOT_APPROVED = "The Mission's plan was not approved, so it did not run."
PAUSED_AT_BUDGET = "The Mission paused at its budget."
PAUSED = "The Mission is paused."
FAILED = "The Mission failed."
STOPPED = "The Mission stopped."


def stop_sentence(run: Optional[OrchestrationRun]) -> str:
    """The fixed sentence for why a Mission's run stopped or waits, from its state alone."""
    state = getattr(run, "state", None)
    if state == RunState.FAILED.value:
        return FAILED
    if state == RunState.CANCELLED.value:
        # A run that never started was turned down, expired or called off before approval.
        return CANCELLED if getattr(run, "started_at", None) else PLAN_NOT_APPROVED
    if state == RunState.PAUSED.value:
        at_budget = getattr(run, "stop_reason", None) == StopReason.BUDGET_EXHAUSTED.value
        return PAUSED_AT_BUDGET if at_budget else PAUSED
    return STOPPED


def as_the_caller_reads(db: Session, ctx: Any, served: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The served tickets as this caller reads them: unchanged for a person; for a server
    key, the non-empty ``error_message`` and ``blocked_reason`` of a Mission's card or of
    one of its step cards read as the fixed sentence for the Mission's run (other cards
    and other fields stay as they are)."""
    if not is_server_key(ctx):
        return served
    cards = [t for t in served if t.get("source_type") in SENTENCE_CARD_SOURCES]
    if not cards:
        return served
    run_of = {**_step_cards_runs(db, cards), **{
        t.get("id"): t.get("orchestration_run_id") for t in cards if t.get("source_type") == MISSION_CARD_SOURCE}}
    runs = _runs_by_id(db, ctx.workspace_id, set(run_of.values()))
    return [_with_stop_sentence(t, runs.get(str(run_of.get(t.get("id")))))
            if t.get("source_type") in SENTENCE_CARD_SOURCES else t for t in served]


def _with_stop_sentence(ticket: Dict[str, Any], run: Optional[OrchestrationRun]) -> Dict[str, Any]:
    """The card with each stored stop text replaced by its run's sentence."""
    sentence = stop_sentence(run)
    return {**ticket, **{f: sentence for f in STOP_TEXT_FIELDS if ticket.get(f)}}


def _step_cards_runs(db: Session, cards: List[Dict[str, Any]]) -> Dict[Any, Optional[str]]:
    """Each step card's Mission run id as text (None when its step is gone), by the card's id."""
    steps = [t for t in cards if t.get("source_type") == STEP_CARD_SOURCE]
    wanted = [UUID(str(t["orchestration_task_id"])) for t in steps if t.get("orchestration_task_id")]
    rows = (db.query(OrchestrationTask.id, OrchestrationTask.run_id)
            .filter(OrchestrationTask.id.in_(wanted)).all()) if wanted else []
    run_by_step = {str(task_id): str(run_id) for task_id, run_id in rows}
    return {t.get("id"): run_by_step.get(str(t.get("orchestration_task_id"))) for t in steps}


def _runs_by_id(db: Session, workspace_id: Any, run_ids: Set[Optional[str]]) -> Dict[str, OrchestrationRun]:
    """The cards' runs in this workspace, by id as text."""
    wanted = [UUID(str(r)) for r in run_ids if r]
    if not wanted:
        return {}
    rows = (db.query(OrchestrationRun)
            .filter(OrchestrationRun.id.in_(wanted), OrchestrationRun.workspace_id == workspace_id)
            .all())
    return {str(r.id): r for r in rows}
