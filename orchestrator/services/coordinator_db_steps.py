"""Synchronous SQLAlchemy step helpers for CoordinatorService.

Each helper executes a discrete, synchronous database operation so
``CoordinatorService`` can offload it to a worker thread via
``asyncio.to_thread`` without blocking the shared uvicorn asyncio event loop
or sharing a ``Session`` across concurrent threads.
"""

from __future__ import annotations

from typing import Any, List, Optional, Set, Tuple
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from config import Config
from core.models.core import Agent
from core.models.orchestration import OrchestrationRun, OrchestrationTask
from core.models.orchestration_enums import RunState, TERMINAL_RUN_STATES


def load_dispatched_tasks(
    db: Session,
    dispatched: List[Any],
) -> List[Tuple[OrchestrationTask, Any]]:
    """Resolve dispatched task ids to (OrchestrationTask, agent_id) pairs."""
    tasks_to_execute: List[Tuple[OrchestrationTask, Any]] = []
    for result in dispatched:
        task = (
            db.query(OrchestrationTask)
            .filter(OrchestrationTask.id == result.task_id)
            .first()
        )
        if task:
            tasks_to_execute.append((task, result.agent_id))
    return tasks_to_execute


def load_agent_by_id(db: Session, agent_id: int) -> Optional[Agent]:
    """Return the Agent row matching ``agent_id``, or None."""
    return db.query(Agent).filter(Agent.id == agent_id).first()


def load_run_tasks(db: Session, run_id: Any) -> List[OrchestrationTask]:
    """Return all OrchestrationTask rows belonging to ``run_id``."""
    return (
        db.query(OrchestrationTask)
        .filter(OrchestrationTask.run_id == run_id)
        .all()
    )


def load_planning_runs(db: Session) -> List[OrchestrationRun]:
    """Return all runs currently parked in PLANNING state."""
    return (
        db.query(OrchestrationRun)
        .filter(OrchestrationRun.state == RunState.PLANNING.value)
        .all()
    )


def load_awaiting_approval_runs(
    db: Session,
    workspace_id: Optional[UUID] = None,
) -> List[OrchestrationRun]:
    """Return runs parked in AWAITING_APPROVAL, optionally filtered by workspace."""
    query = db.query(OrchestrationRun).filter(
        OrchestrationRun.state == RunState.AWAITING_APPROVAL.value,
    )
    if workspace_id is not None:
        query = query.filter(OrchestrationRun.workspace_id == workspace_id)
    return query.all()


def load_terminal_runs_with_fields(db: Session) -> List[OrchestrationRun]:
    """Return up to 50 terminal runs whose mission field has not been archived yet."""
    return (
        db.query(OrchestrationRun)
        .filter(
            OrchestrationRun.state.in_([s.value for s in TERMINAL_RUN_STATES]),
            OrchestrationRun.config["field_id"].astext.isnot(None),
            OrchestrationRun.config["field_archived"].astext.is_(None),
        )
        .limit(50)
        .all()
    )


def load_referenced_field_ids(db: Session) -> Set[str]:
    """Every field_id a Mission names, archived ones included. One statement, so a run
    that is being archived is seen on one side or the other."""
    rows = db.execute(
        text(
            "SELECT config->>'field_id' FROM orchestration_runs "
            "WHERE config->>'field_id' IS NOT NULL "
            "UNION SELECT archive_data->'run'->'config'->>'field_id' FROM orchestration_archive "
            "WHERE archive_data->'run'->'config'->>'field_id' IS NOT NULL"
        )
    ).fetchall()
    return {row[0] for row in rows if row[0]}


def load_pending_output_runs(db: Session) -> List[OrchestrationRun]:
    """Return completed runs that have not yet been ingested as output documents."""
    return (
        db.query(OrchestrationRun)
        .filter(
            OrchestrationRun.state == RunState.COMPLETED.value,
            OrchestrationRun.config["output_document_id"].astext.is_(None),
            OrchestrationRun.config["output_ingest"].astext.is_(None),
            OrchestrationRun.config["output_ingest_failed"].astext.is_(None),
        )
        .order_by(OrchestrationRun.created_at.desc())
        .limit(Config.FLYWHEEL_INGEST_BATCH)
        .all()
    )


def load_field_workspace_ids(db: Session) -> List[str]:
    """Return distinct workspace_ids that have accumulated mission field data, from
    their runs and their archived runs (an archived run's field is kept)."""
    rows = db.execute(
        text(
            "SELECT workspace_id FROM orchestration_runs "
            "WHERE config->>'field_id' IS NOT NULL "
            "UNION SELECT workspace_id FROM orchestration_archive "
            "WHERE archive_data->'run'->'config'->>'field_id' IS NOT NULL"
        )
    ).fetchall()
    return [str(row[0]) for row in rows if row[0] is not None]


def save_compaction_cursor_and_commit(
    db: Session,
    workspace_id: str,
    next_offset: Any,
) -> None:
    """Persist the field compaction scroll cursor and commit the session."""
    from modules.context.compaction_cursor import save_compaction_cursor

    save_compaction_cursor(db, workspace_id, next_offset)
    db.commit()
