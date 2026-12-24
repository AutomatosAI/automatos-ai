"""What the Run button's route (``api.workflow_recipes.execute_recipe``) decides before a run starts.

- Which playbook runs: the one at its address, by template id or by number
  (F277), with steps, and none of them without an agent (F270: refused in
  ``services.playbook_run_refusal``'s words, before anything changes).
- Whether this run waits for the owner (F242, night 7b). The Run button had no
  "wait for me": #0185 went straight to Done with review_mode auto, while the
  timer's card on a playbook set to wait stopped in Review (#0195). The body's
  ``wait_for_me`` is this run's own choice, kept on the run where
  ``services.playbook_wait`` reads it when the run makes its card; left out, the
  playbook's own setting decides, as it does for a timer's run and for Auto's.
  A product's server key may ask a run to wait, but not switch off the wait the
  owner set on the playbook: its ``false`` counts as left out.
- What the run is called in the answer (F294, night 8): "Recipe execution started
  (direct mode)" and an exec code, 10 runs of 10, while the owner works by card
  number. The run's card is made as the run is started, as Auto's run tool makes
  it (F241), and the answer names it.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, NamedTuple, Optional
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy.orm import Session

from api.playbook_address import playbook_at, run_of
from core.models.core import RecipeExecution, WorkflowTemplate
from services.playbook_run_refusal import run_refusal
from services.playbook_wait import WAIT_FOR_ME

NO_STEPS = "This playbook has no steps to run. Add a step, then run it again."
WAIT_FOR_ME_IS_TRUE_OR_FALSE = "wait_for_me must be true or false"
RUN_BUTTON_RUN = "recipe_direct"
RUN_CARD = "recipe"

logger = logging.getLogger(__name__)


def runnable_playbook(db: Session, workspace_id: Any, address: str) -> WorkflowTemplate:
    """The workspace's playbook at ``address``, when it can run: a 404 when there
    is none, a 400 when it has no steps or a step has no agent."""
    playbook = playbook_at(db, workspace_id, address)
    if not playbook.steps:
        raise HTTPException(status_code=400, detail=NO_STEPS)
    refuse_if_it_cannot_run(playbook)
    return playbook


def refuse_if_it_cannot_run(playbook: Any) -> None:
    """A 400 in the owner's words when a step of ``playbook`` has no agent (F270)."""
    words = run_refusal(playbook)
    if words:
        raise HTTPException(status_code=400, detail=words)


def wait_request(body: Optional[Dict[str, Any]]) -> Optional[bool]:
    """This run's own "wait for me": True or False when the body says, None when it
    says nothing (the playbook's own setting decides). A 400 for anything else."""
    wants = (body or {}).get(WAIT_FOR_ME)
    if wants is None or isinstance(wants, bool):
        return wants
    raise HTTPException(status_code=400, detail=WAIT_FOR_ME_IS_TRUE_OR_FALSE)


def start_run_row(db: Session, ctx: Any, playbook: Any, input_data: Dict[str, Any],
                  wants: Optional[bool]) -> str:
    """The run's row, pending, carrying the owner's "wait for me" when they gave
    one (a server key's ``false`` is not kept: :func:`_kept_wait`); the playbook's
    use counted. Committed (the run opens a session of its own). Returns the run's
    execution id."""
    wants = _kept_wait(ctx, wants)
    execution_id = f"exec-{uuid4().hex[:12]}"
    metadata = {"execution_type": RUN_BUTTON_RUN, "total_steps": len(playbook.steps)}
    execution = RecipeExecution(
        execution_id=execution_id,
        recipe_id=playbook.id,
        workspace_id=ctx.workspace_id,
        status="pending",
        input_data=input_data,
        current_step=0,
        triggered_by=_starter(ctx),
        execution_metadata={**metadata, **_key_of(ctx), **({} if wants is None else {WAIT_FOR_ME: wants})},
    )
    db.add(execution)
    playbook.use_count = (playbook.use_count or 0) + 1
    playbook.last_used_at = datetime.now()
    db.commit()
    _make_its_card(db, playbook, execution)
    return execution_id


def _kept_wait(ctx: Any, wants: Optional[bool]) -> Optional[bool]:
    """This run's "wait for me" as kept on the run: a server key's ``False`` is None, so the
    playbook's own setting decides; a key's ``True`` and anything a person asks stay as given."""
    from core.auth.server_key_gate import is_server_key

    return None if wants is False and is_server_key(ctx) else wants


def _starter(ctx: Any) -> str:
    """Who started the run: a person's email, or ``api_key`` for a product's server key (PRD-274
    W1), whose input is then never read as the owner's words (``services.playbook_given``)."""
    from core.auth.server_key_gate import API_KEY_FILER, is_server_key

    if is_server_key(ctx):
        return API_KEY_FILER
    return ctx.user.email if ctx.user else "anonymous"


def _key_of(ctx: Any) -> Dict[str, Any]:
    """The run's metadata naming the server key that started it (``sdk:<key id>``); none for a person.
    The key's token limit counts the run's usage by it (``services.key_limits``)."""
    from core.auth.server_key_gate import KEY_RUN_METADATA, is_server_key

    return {KEY_RUN_METADATA: ctx.user.id} if is_server_key(ctx) else {}


def _make_its_card(db: Session, playbook: Any, execution: Any) -> None:
    """The run's card, made now so the answer can name it (F294). The run makes it a
    moment later otherwise, and finds it made. A card that can't be made now is
    the run's to make, as before: the answer then names none."""
    from services.board_task_bridge import create_recipe_board_task

    try:
        create_recipe_board_task(db, playbook, execution)
    except Exception:  # noqa: BLE001 — the run still starts, and makes its card itself
        db.rollback()
        logger.exception("[playbook-run] the card of run %s was not made at its start", execution.execution_id)


class Rerun(NamedTuple):
    """A rerun asked for: the policy's outcome, the run it repeats and the overrides it carries."""

    outcome: Any
    original: Any
    step_overrides: Optional[Dict[str, Any]]


async def _admitted(db: Session, workspace_id: Any) -> None:
    """A 429 carrying the guard's own refusal when the workspace is at its limit of runs, as a fresh run is."""
    from services.concurrency_guard import check_concurrency

    concurrency = await check_concurrency(workspace_id, db)
    if not concurrency.allowed:
        raise HTTPException(status_code=429, detail={"error": "concurrency_limit", "detail": concurrency.refusal,
                                                     "limits": concurrency.limits})


def _kept_on_rerun(original: Any, triggered_by: str, run_mark: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """``run_mark`` plus, on a person's own rerun, the "wait for me" the original run asked for. Only the wait is
    carried: a rerun never switches off a check the playbook asks for now."""
    from services.watch_rerun import TRIGGERED_BY_HUMAN

    asked = (original.execution_metadata or {}).get(WAIT_FOR_ME) is True
    return {**(run_mark or {}), WAIT_FOR_ME: True} if asked and triggered_by == TRIGGERED_BY_HUMAN else run_mark


async def start_rerun(db: Session, workspace_id: Any, recipe_address: str, execution_address: str,
                      raw_overrides: Any, *, triggered_by: str,
                      run_mark: Optional[Dict[str, Any]] = None) -> Rerun:
    """Rerun a prior run through the workspace's approval policy (``services.watch_rerun.request_rerun``): the
    Playbook and the run by id or by number (F277), refused before anything changes when a step has no agent
    (F270), the overrides checked, the workspace's limit of runs kept, a live watch on the original followed.
    Raises the route's HTTPException; commits the ask path's rows."""
    from services.watch_rerun import request_rerun, validate_step_overrides
    from services.watch_service import WatchService

    recipe = playbook_at(db, workspace_id, recipe_address)
    original = run_of(db, recipe, execution_address)
    refuse_if_it_cannot_run(recipe)
    step_overrides, err = validate_step_overrides(recipe, raw_overrides)
    if err:
        raise HTTPException(status_code=422, detail=err)
    await _admitted(db, workspace_id)
    watch = WatchService.find_live_watch(db, workspace_id=workspace_id, target_type="playbook_execution",
                                         target_id=original.execution_id)
    outcome = await request_rerun(db, workspace_id=workspace_id, recipe=recipe, original=original,
                                  step_overrides=step_overrides, triggered_by=triggered_by, watch=watch,
                                  run_mark=_kept_on_rerun(original, triggered_by, run_mark))
    db.commit()  # ask-path rows (grant / watch park) are flush-only
    return Rerun(outcome, original, step_overrides)


def run_started(db: Session, playbook: Any, execution_id: str) -> Dict[str, Any]:
    """The Run button's answer in words, naming the card the run works on by its
    number (F294), with the card's id and number."""
    from core.models.core import BoardTask
    from services.ticket_numbers import ticket_number

    card = db.query(BoardTask).filter(BoardTask.workspace_id == playbook.workspace_id,
                                      BoardTask.source_type == RUN_CARD,
                                      BoardTask.source_id == execution_id).first()
    number = ticket_number(db, card) if card is not None else None
    where = f" on card {number}" if number else ""
    return {"message": f'Playbook {playbook.id} "{playbook.name}" is running{where}.',
            "task_id": card.id if card is not None else None, "number": number}
