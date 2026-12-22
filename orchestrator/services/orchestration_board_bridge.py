"""
Orchestration Board Bridge — Mission ↔ Kanban Board Integration
================================================================

Creates and syncs BoardTask rows for orchestration runs (missions) and
orchestration tasks, so the mission lifecycle is visible on the kanban board.

Design:
- Mission → parent BoardTask (source_type='orchestration')
- Each orchestration task → child BoardTask (source_type='orchestration_task')
- State changes on orchestration tasks sync to board task status via BOARD_STATUS_MAP
- All writes happen in the caller's transaction (no internal commit)
- Non-fatal: log warnings on missing board tasks, never crash the coordinator

Source: PRD-82A Section 4.3, PRD-101 Section 7.2
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from sqlalchemy.orm import Session

from core.models.core import BoardTask
from core.models.orchestration import OrchestrationRun, OrchestrationTask
from core.models.orchestration_enums import (
    BOARD_STATUS_MAP,
    RunState,
    TaskState,
)

# Priority → SLA deadline hours: the shared table (services.board_sla).
from services.board_sla import PRIORITY_SLA_HOURS as _PRIORITY_SLA_HOURS  # noqa: E402
from services.board_cancel import stop_mission_sessions
from services.cli_ticket_lane import is_lane_owned, release_step_card
from services.mission_card_result import carries_the_missions_result

logger = logging.getLogger(__name__)

# One mission step's card (the session lane claims it when a Claude Code agent runs the step).
STEP_CARD_SOURCE_TYPE = "orchestration_task"
# A card closed by a person or a cancel: the mission never moves it again (F245).
CLOSED_CARD_STATUSES = ("cancelled", "closed")
# Every step card's own tag, and how much of the mission's goal its ``mission:<goal>`` tag keeps.
STEP_CARD_TAG = "mission"
MISSION_TAG_GOAL_CHARS = 60


# ---------------------------------------------------------------------------
# BOARD_STATUS_MAP uses PRD terminology; BoardTask.status uses kanban terms.
# This mapping bridges the two vocabularies.
# ---------------------------------------------------------------------------

_ORCHESTRATION_TO_BOARD_STATUS: dict[str, str] = {
    "backlog": "inbox",
    "todo": "inbox",
    "in_progress": "in_progress",
    "in_review": "review",
    "done": "done",
    "blocked": "blocked",
    # F245: a skipped step never ran: it is Cancelled, not Done.
    "cancelled": "cancelled",
}


def _resolve_board_status(task_state: TaskState) -> str:
    """
    Map an orchestration TaskState to a BoardTask status string.

    Uses BOARD_STATUS_MAP (PRD terms) → _ORCHESTRATION_TO_BOARD_STATUS (kanban terms).
    Falls back to 'inbox' for unknown states.
    """
    prd_status = BOARD_STATUS_MAP.get(task_state, "inbox")
    return _ORCHESTRATION_TO_BOARD_STATUS.get(prd_status, "inbox")


# ---------------------------------------------------------------------------
# Mission-level board task
# ---------------------------------------------------------------------------


def create_mission_board_task(
    db: Session,
    run: OrchestrationRun,
) -> Optional[BoardTask]:
    """
    Create a parent BoardTask for a mission (orchestration run).

    The board task uses source_type='orchestration' and links via
    orchestration_run_id FK. Idempotent: returns None if already exists.

    Args:
        db: SQLAlchemy session (caller manages transaction).
        run: The OrchestrationRun to create a board task for.

    Returns:
        The created BoardTask, or None if one already exists.
    """
    # Idempotent check
    existing = db.query(BoardTask.id).filter(
        BoardTask.source_type == "orchestration",
        BoardTask.orchestration_run_id == run.id,
    ).first()
    if existing:
        logger.debug(
            "Board task already exists for mission run %s (board_task_id=%s)",
            run.id,
            existing.id,
        )
        return None

    board_task = BoardTask(
        workspace_id=run.workspace_id,
        title=f"Mission: {run.goal[:200]}" if run.goal else "Mission",
        description=run.goal,
        status="inbox",
        priority="medium",
        review_mode="auto",
        created_by_type="system",
        created_by_id="coordinator",
        source_type="orchestration",
        orchestration_run_id=run.id,
        tags=["mission", "orchestration", *owner_card_tags(run.config)],
        sla_deadline=datetime.now(timezone.utc) + timedelta(hours=_PRIORITY_SLA_HOURS.get("medium", 24)),
    )
    db.add(board_task)
    db.flush()  # Get the ID without committing

    logger.info(
        "Created mission board task %s for run %s",
        board_task.id,
        run.id,
    )
    return board_task


def owner_card_tags(run_config: Any) -> list:
    """The tags the owner asked for on the mission's card (F262, night 7b:
    ``config.card_tags``, from platform_create_mission's tags). Night 8: the Missions
    page's call and some of Auto's put them in ``config.tags`` (#0295, #0333, #0433)."""
    config = run_config if isinstance(run_config, dict) else {}
    tags = config.get("card_tags") or config.get("tags")
    return [str(t) for t in tags if str(t).strip()] if isinstance(tags, list) else []


def step_card_tags(run: OrchestrationRun) -> list:
    """A step card's tags: ``mission``, the mission's own tag, then the owner's tags
    on the mission, each once, in that order. F338 (night 10): missions #0195 and
    #0224 were made with ``card_tags: ['sim-night-2026-10-05']`` and their step cards
    carried ``mission`` only, so the owner's tag found the mission but none of its work."""
    own = [STEP_CARD_TAG, f"{STEP_CARD_TAG}:{(run.goal or 'Mission')[:MISSION_TAG_GOAL_CHARS]}"]
    return list(dict.fromkeys([*own, *owner_card_tags(run.config)]))


# ---------------------------------------------------------------------------
# Task-level board task
# ---------------------------------------------------------------------------


def create_task_board_task(
    db: Session,
    run: OrchestrationRun,
    task: OrchestrationTask,
) -> Optional[BoardTask]:
    """
    Create a child BoardTask for an orchestration task.

    Links to the parent mission board task via parent_task_id, and sets
    source_type='orchestration_task' with orchestration_task_id FK.
    Idempotent: returns None if already exists.

    Args:
        db: SQLAlchemy session (caller manages transaction).
        run: The parent OrchestrationRun (used to find mission board task).
        task: The OrchestrationTask to create a board task for.

    Returns:
        The created BoardTask, or None if one already exists.
    """
    # Idempotent check
    existing = db.query(BoardTask.id).filter(
        BoardTask.source_type == "orchestration_task",
        BoardTask.orchestration_task_id == task.id,
    ).first()
    if existing:
        logger.debug(
            "Board task already exists for orchestration task %s (board_task_id=%s)",
            task.id,
            existing.id,
        )
        return None

    parent_id = _mission_card_id(db, run, task)

    # Resolve initial board status from orchestration task state
    task_state = TaskState(task.state)
    board_status = _resolve_board_status(task_state)

    board_task = BoardTask(
        workspace_id=run.workspace_id,
        title=task.title,
        description=task.description,
        status=board_status,
        priority="medium",
        review_mode="auto",
        assigned_agent_id=task.assigned_agent_id,
        created_by_type="system",
        created_by_id="coordinator",
        parent_task_id=parent_id,
        source_type="orchestration_task",
        orchestration_task_id=task.id,
        tags=step_card_tags(run),
        planning_data={
            "sequence_number": task.sequence_number,
            "agent_role": task.agent_role,
        },
        sla_deadline=datetime.now(timezone.utc) + timedelta(hours=_PRIORITY_SLA_HOURS.get("medium", 24)),
    )
    db.add(board_task)
    db.flush()

    logger.info(
        "Created task board task %s for orchestration task %s (seq=%s)",
        board_task.id,
        task.id,
        task.sequence_number,
    )
    return board_task


def _mission_card_id(db: Session, run: OrchestrationRun, task: OrchestrationTask) -> Optional[int]:
    """The id of the mission's own card, the parent of its step cards (``None``,
    with a warning, when the mission has no card)."""
    parent_board_task = db.query(BoardTask).filter(
        BoardTask.source_type == "orchestration",
        BoardTask.orchestration_run_id == run.id,
    ).first()
    if parent_board_task is None:
        logger.warning(
            "No parent board task found for run %s when creating task board task for %s",
            run.id,
            task.id,
        )
        return None
    return parent_board_task.id


# ---------------------------------------------------------------------------
# Board status sync
# ---------------------------------------------------------------------------


def sync_board_status(
    db: Session,
    task: OrchestrationTask,
) -> None:
    """
    Sync a BoardTask's status to match the orchestration task's current state.

    Reads task.state, maps via BOARD_STATUS_MAP → kanban status, and updates
    the linked BoardTask. Handles missing board task gracefully (log warning).

    Args:
        db: SQLAlchemy session (caller manages transaction).
        task: The OrchestrationTask whose linked board task should be updated.
    """
    board_task = db.query(BoardTask).filter(
        BoardTask.source_type == "orchestration_task",
        BoardTask.orchestration_task_id == task.id,
    ).first()

    if board_task is None:
        logger.warning(
            "No linked board task found for orchestration task %s — skipping sync",
            task.id,
        )
        return

    # F094 (night 5): a card the session lane claimed is the ticket its Claude
    # Code session works, and the lane alone writes its status (#964 said done
    # while that session's ticket sat in review). A step moved to another agent
    # follows the mission again. An unassigned step (a retry, a stall recovery)
    # keeps its card as it is: its session may still be working, and a card
    # moved out of in_progress refuses that session's result.
    if is_lane_owned(board_task):
        if task.assigned_agent_id is None or task.assigned_agent_id == board_task.assigned_agent_id:
            logger.debug("Board task %s is run by the session lane — its status is the lane's", board_task.id)
            return
        release_step_card(board_task)

    task_state = TaskState(task.state)
    new_status = _resolve_board_status(task_state)

    if board_task.status == new_status:
        return  # No change needed
    if board_task.status in CLOSED_CARD_STATUSES:
        return  # F245: a cancelled card stays cancelled; a late step result never reopens it

    old_status = board_task.status
    board_task.status = new_status
    _copy_step_onto_card(board_task, task, task_state, old_status)
    db.flush()

    logger.info(
        "Synced board task %s status: %s → %s (orchestration task %s state=%s)",
        board_task.id,
        old_status,
        new_status,
        task.id,
        task_state.value,
    )


def _copy_step_onto_card(board_task: BoardTask, task: OrchestrationTask, task_state: TaskState,
                         old_status: str) -> None:
    """The step's agent, times, output and failure onto its card, after its
    status moved from ``old_status`` to ``board_task.status``."""
    new_status = board_task.status

    # Sync agent assignment if it changed
    if task.assigned_agent_id and board_task.assigned_agent_id != task.assigned_agent_id:
        board_task.assigned_agent_id = task.assigned_agent_id

    # Sync started_at when moving to in_progress
    if new_status == "in_progress" and board_task.started_at is None:
        board_task.started_at = task.started_at

    # Sync completed_at when moving to done
    if new_status == "done" and board_task.completed_at is None:
        board_task.completed_at = task.completed_at

    # Store task output as result when task completes or is verified
    if task_state in (TaskState.COMPLETED, TaskState.VERIFIED) and task.output:
        board_task.result = task.output

    # Store failure info and blocked metadata
    if task_state in (TaskState.FAILED, TaskState.STALLED):
        board_task.error_message = task.failure_detail or task.failure_reason_code
        if new_status == "blocked" and board_task.blocked_at is None:
            board_task.blocked_at = datetime.now(timezone.utc)
            board_task.blocked_reason = task.failure_detail or task.failure_reason_code

    # Clear blocked fields when unblocked
    if new_status != "blocked" and old_status == "blocked":
        board_task.blocked_at = None
        board_task.blocked_reason = None


# ---------------------------------------------------------------------------
# Mission-level board status sync
# ---------------------------------------------------------------------------

_RUN_STATE_TO_BOARD_STATUS: dict[str, str] = {
    RunState.PENDING.value: "inbox",
    RunState.PLANNING.value: "inbox",
    RunState.AWAITING_APPROVAL.value: "review",
    RunState.RUNNING.value: "in_progress",
    RunState.PAUSED.value: "blocked",
    RunState.REPLANNING.value: "in_progress",
    RunState.VERIFYING.value: "in_progress",
    RunState.AWAITING_HUMAN.value: "review",
    RunState.COMPLETED.value: "done",
    # PRD-204 S4 (OS-review F023): a failed mission's card used to render
    # "done" -- the board was lying. "failed" is a valid board status
    # (api/board_tasks.VALID_STATUSES). F245: a cancelled mission's card is
    # Cancelled (the board has had that stage since PRD-252 R7); "done" read
    # as finished work (#0098, #0119).
    RunState.FAILED.value: "failed",
    RunState.CANCELLED.value: "cancelled",
}


@carries_the_missions_result  # F268 (7b): a completed mission's card shows its result
def sync_mission_board_status(
    db: Session,
    run: OrchestrationRun,
) -> None:
    """
    Sync the mission-level BoardTask status to match the run's current state.

    Should be called whenever the run transitions state — especially to
    terminal states (completed, failed, cancelled) so the mission card
    moves out of inbox/in_progress on the board. ``transition_run`` calls it
    for every transition.

    F224: a mission that ended without finishing (cancelled or failed) also
    stops every Claude Code session still working one of its steps, and the
    step cards still queued for one.

    Args:
        db: SQLAlchemy session (caller manages transaction).
        run: The OrchestrationRun whose board card should be updated.
    """
    stop_mission_sessions(db, run)
    board_task = db.query(BoardTask).filter(
        BoardTask.source_type == "orchestration",
        BoardTask.orchestration_run_id == run.id,
    ).first()

    if board_task is None:
        logger.debug(
            "No mission board task found for run %s — skipping sync",
            run.id,
        )
        return

    run_state = RunState(run.state)
    new_status = _RUN_STATE_TO_BOARD_STATUS.get(run_state.value, "inbox")

    if board_task.status == new_status:
        if run_state == RunState.PAUSED and new_status == "blocked" and run.stop_detail:
            board_task.blocked_reason = run.stop_detail  # PRD-307: a paused Mission's reason can change
            db.flush()
        return
    if board_task.status in CLOSED_CARD_STATUSES:
        return  # F245: a card the owner cancelled stays cancelled (#0098 went Cancelled → Done)

    old_status = board_task.status
    board_task.status = new_status

    # Sync timestamps
    if new_status == "in_progress" and board_task.started_at is None:
        board_task.started_at = run.started_at or datetime.now(timezone.utc)

    # "failed" and "cancelled" are terminal for the card too (PRD-204 S4) -- stamp completion.
    if new_status in ("done", "failed", "cancelled") and board_task.completed_at is None:
        board_task.completed_at = run.completed_at or datetime.now(timezone.utc)

    # Store failure info when mission fails. F143: a cancelled mission's card
    # keeps why on its error_message, e.g. "Plan rejected: <the owner's reason>"
    # (JEV keys watch verdicts on it).
    if run_state == RunState.FAILED:
        board_task.error_message = run.stop_detail or run.stop_reason or "Mission failed"
    elif run_state == RunState.CANCELLED:
        board_task.error_message = run.stop_detail or run.stop_reason or "Mission cancelled"

    # Blocked metadata for paused runs
    if new_status == "blocked" and old_status != "blocked":
        board_task.blocked_at = datetime.now(timezone.utc)
        # F153: the card says why (a budget pause names the numbers).
        board_task.blocked_reason = run.stop_detail or "Mission paused"
    elif new_status != "blocked" and old_status == "blocked":
        board_task.blocked_at = None
        board_task.blocked_reason = None

    db.flush()

    logger.info(
        "Synced mission board task %s status: %s → %s (run %s state=%s)",
        board_task.id,
        old_status,
        new_status,
        run.id,
        run_state.value,
    )
