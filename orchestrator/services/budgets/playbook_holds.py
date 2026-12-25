"""A Playbook run a spending limit stopped, and the run that follows it (PRD-307 §10.3, item 8).

A run cannot resume in the middle (F140: it keeps no step's whole answer), so a run the limit stops ends there, with
the reason, and the Playbook runs again from step 1 when the limit allows it, on the same card:

* It changed nothing yet: its card is blocked with the reason, and ``release_playbook_holds`` starts it again by
  itself (``services.budgets.releases``, and the board's dispatch tick).
* It already changed something (a message sent, a record written): running it again would do that twice, so the
  owner is asked, as when a step asks them (``services.playbook_owner_ask``), and their answer runs it.
* A limit stopped the run before it, too: the owner is asked, or it would be started and stopped in every period.
* A website visitor started it: it fails with the reason. Nobody is there to wait for it.

Either way the run counts as waiting: the repeated-failure breaker skips it and its Watch follows the next run.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.services.ticket_reasons import PLAYBOOK_SPEND_HOLD_KEY
from services import playbook_owner_ask as owner_ask
from services.budgets.holds import stop_reason
from services.budgets.stopped_work import RUN_AGAIN, STOPPED_BEFORE, one_more_stop, stopped_too_often, stops_of

logger = logging.getLogger(__name__)

ASK_TO_RUN_AGAIN = "{reason}\n\nShould this Playbook run again when the limit allows it?"
RERUN_NOTE = "The spending limit allows work again: the Playbook runs again from step 1 ({run})."

_HELD = text("SELECT id, workspace_id FROM board_tasks WHERE status = 'blocked' AND source_type = 'recipe' "
             "AND runtime_ref ? :key ORDER BY id")
_TAKE = text("SELECT id FROM board_tasks WHERE id = :id AND status = 'blocked' AND runtime_ref ? :key "
             "FOR UPDATE SKIP LOCKED")


@dataclass(frozen=True)
class HeldRerun:
    """A committed run to launch on the event loop (``services.watch_rerun.launch_execution`` reads these)."""

    execution_id: str
    recipe_id: int
    workspace_id: UUID
    input_data: Dict[str, Any]


async def hold_run(db: Session, *, execution: Any, recipe: Any, step_result: Dict[str, Any], reason: str,
                   step_results: List[dict], step_calls: List[dict], fail: Callable[..., Awaitable[Any]]) -> None:
    """End the run the limit stopped at ``step_result``'s step, held as the module says."""
    from core.security.surface import keyed_turn

    if keyed_turn():
        await fail(db, execution.execution_id, reason, step_results=step_results)
        return
    changes, sessions = owner_ask.changes_so_far(db, step_results, step_result.get("order"), step_calls)
    again = stopped_too_often(stops_of(execution.execution_metadata))
    execution.execution_metadata = one_more_stop(execution.execution_metadata)
    if changes or sessions or again:
        asked = f"{reason} {STOPPED_BEFORE}" if again else reason
        await owner_ask.ask_owner_or_fail(
            db, execution=execution, recipe=recipe, step_result=step_result, step_results=step_results,
            ask={"question": ASK_TO_RUN_AGAIN.format(reason=asked), "options": [RUN_AGAIN]}, step_calls=step_calls,
            fail=fail)
        return
    if not _hold(db, execution, recipe, step_result.get("order"), reason, step_results):
        await fail(db, execution.execution_id, reason, step_results=step_results)


def _hold(db: Session, execution: Any, recipe: Any, step_order: Any, reason: str, step_results: List[dict]) -> bool:
    """End the run and block its card until the limit allows it again. False, with nothing changed, when the run had
    already ended (cancelled, for one), has no card, or could not be saved."""
    from api.recipe_run_state import end_run

    try:
        card = owner_ask._run_card(db, recipe, execution)
        if card is None:
            return False
        execution.execution_metadata = {**(execution.execution_metadata or {}),
                                        owner_ask.STOPPED_KEY: {"step": step_order, "card_id": card.id,
                                                                "spending_limit": True}}
        if not end_run(db, execution, "failed", error_message=reason, step_results=list(step_results)):
            return False
        now = datetime.now(timezone.utc)
        card.status = "blocked"
        card.blocked_at = now
        card.blocked_reason = reason
        card.runtime_ref = {**(card.runtime_ref or {}), PLAYBOOK_SPEND_HOLD_KEY: now.isoformat()}
        db.commit()
    except Exception:  # noqa: BLE001 — logged; the caller fails the run with the reason instead
        logger.exception("[budget] run %s could not be held", execution.execution_id)
        db.rollback()
        return False
    logger.info("[budget] run %s stopped at step %s and is held: its workspace is at its spending limit",
                execution.execution_id, step_order)
    return True


def release_playbook_holds(session_factory: Callable[[], Session]) -> List[HeldRerun]:
    """The held runs whose workspace may spend again, each as a new committed run to launch. Each card is one
    transaction: one that fails is logged and tried on the next tick, and never keeps another waiting."""
    db = session_factory()
    try:
        held = db.execute(_HELD, {"key": PLAYBOOK_SPEND_HOLD_KEY}).fetchall()
        allowed = {ws for ws in {row.workspace_id for row in held} if stop_reason(db, ws) is None}
        reruns = [_run_again_or_later(db, row.id) for row in held if row.workspace_id in allowed]
        return [rerun for rerun in reruns if rerun is not None]
    except Exception:  # noqa: BLE001 — a release that fails must not stop the caller's tick
        logger.exception("[budget] held Playbook runs could not be read")
        return []
    finally:
        db.close()


def _run_again_or_later(db: Session, card_id: int) -> Optional[HeldRerun]:
    try:
        return _run_again(db, card_id)
    except Exception:  # noqa: BLE001 — logged; the card stays held and the next tick tries again
        logger.exception("[budget] held Playbook card %s could not be released", card_id)
        db.rollback()
        return None


def _run_again(db: Session, card_id: int) -> Optional[HeldRerun]:
    from core.models.core import BoardTask, RecipeExecution, WorkflowTemplate
    from services.operator_stop import operator_stop
    from services.watch_rerun import create_rerun_execution

    if db.execute(_TAKE, {"id": card_id, "key": PLAYBOOK_SPEND_HOLD_KEY}).first() is None:
        db.rollback()
        return None
    card = db.query(BoardTask).filter(BoardTask.id == card_id).populate_existing().one()
    if operator_stop(card):  # a person stopped it: theirs to start again
        db.rollback()
        return None
    original = (db.query(RecipeExecution)
                .filter(RecipeExecution.execution_id == card.source_id,
                        RecipeExecution.workspace_id == card.workspace_id).first())
    recipe = original and (db.query(WorkflowTemplate)
                           .filter(WorkflowTemplate.id == original.recipe_id,
                                   WorkflowTemplate.workspace_id == card.workspace_id).first())
    if not recipe:
        _unhold(card, "This Playbook or its run is gone, so it cannot run again.")
        db.commit()
        return None
    metadata = original.execution_metadata or {}
    rerun = create_rerun_execution(db, recipe, original, step_overrides=metadata.get("step_overrides"))
    kept = {key: metadata[key] for key in (owner_ask.ANSWERS_KEY, owner_ask.REDO_KEY) if key in metadata}
    rerun.execution_metadata = {**(rerun.execution_metadata or {}), **kept}
    stopped = metadata.get(owner_ask.STOPPED_KEY) or {}
    original.execution_metadata = {**metadata, owner_ask.STOPPED_KEY: {**stopped, "rerun": rerun.execution_id}}
    _follow(db, card, original, rerun)
    released = HeldRerun(rerun.execution_id, rerun.recipe_id, rerun.workspace_id, dict(rerun.input_data or {}))
    db.commit()
    logger.info("[budget] run %s runs again as %s", original.execution_id, released.execution_id)
    return released


def _unhold(card: Any, reason: Optional[str]) -> None:
    card.runtime_ref = {key: value for key, value in (card.runtime_ref or {}).items()
                        if key != PLAYBOOK_SPEND_HOLD_KEY}
    card.blocked_reason = reason


def _follow(db: Session, card: Any, original: Any, rerun: Any) -> None:
    """The card and the run's Watch follow the new run: one card for the whole job."""
    _unhold(card, None)
    card.source_id = rerun.execution_id
    card.status = "in_progress"
    card.blocked_at = None
    card.completed_at = None
    card.error_message = None
    card.result = RERUN_NOTE.format(run=rerun.execution_id)
    card.planning_data = {**(card.planning_data or {}), "execution_id": rerun.execution_id}
    watch = owner_ask._live_watch(db, original)
    if watch is not None:
        from services.watch_service import WatchService

        WatchService.follow(db, watch, new_target_type="playbook_execution", new_target_id=rerun.execution_id,
                            reason="run again once the spending limit allowed it")
