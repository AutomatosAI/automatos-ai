"""The run an event sent to a Playbook's webhook address starts (``api.workflow_recipes.recipe_webhook``).

An event is marked as seen (``services.webhook_dedup``) before anything else is decided about it,
and the mark is taken back when no run comes of it. Left in place, an event refused because the
workspace was at its limit of runs was answered "duplicate" when the sender sent it again, as the
429 asks: the sender stopped, and the run never happened.

The limit is read after the mark, and nothing is waited for between that read and the commit of
the run's row. Marking waits for Redis, and an API worker serves its other requests meanwhile: read
before the mark, the limit let through every event of a burst, each one counting the same runs.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy.orm import Session

from core.models.core import RecipeExecution
from services import webhook_dedup

logger = logging.getLogger(__name__)


async def event_run(db: Session, playbook: Any, webhook_id: str, event_id: Any,
                    body: Any) -> Optional[str]:
    """The id of the run this event starts, its row committed; None for a repeat of an event already
    accepted. A 400 when the Playbook has no steps and a 429 when the workspace is at its limit of
    runs: after either, or when the row could not be saved, the sender's retry is judged afresh."""
    if not playbook.steps:
        raise HTTPException(status_code=400, detail="Recipe has no steps")
    lane = f"recipe:{webhook_id}"
    if await webhook_dedup.seen_before(lane, event_id):
        return None
    try:
        await _refuse_at_the_limit(db, playbook)
        return _record_run(db, playbook, webhook_id, body)
    except Exception:
        await webhook_dedup.forget(lane, event_id)
        raise


async def _refuse_at_the_limit(db: Session, playbook: Any) -> None:
    """A 429 when the workspace is at its limit of runs. Only counts rows: it never lets another request in."""
    from services.concurrency_guard import check_concurrency

    concurrency = await check_concurrency(playbook.workspace_id, db)
    if concurrency.allowed:
        return
    logger.warning("[webhook] Concurrency limit reached for workspace %s: %s",
                   playbook.workspace_id, concurrency.reason)
    raise HTTPException(
        status_code=429,
        detail={
            "error": "concurrency_limit",
            "detail": concurrency.refusal,
            "limits": concurrency.limits,
        },
    )


def _record_run(db: Session, playbook: Any, webhook_id: str, body: Any) -> str:
    """Save the pending run and count the Playbook's use; returns the run's id."""
    execution_id = f"webhook-{uuid4().hex[:12]}"
    db.add(RecipeExecution(
        execution_id=execution_id,
        recipe_id=playbook.id,
        workspace_id=playbook.workspace_id,
        status="pending",
        input_data=body,
        triggered_by="webhook",
        execution_metadata={
            "execution_type": "webhook",
            "webhook_id": webhook_id,
            "total_steps": len(playbook.steps),
        },
    ))
    playbook.use_count += 1
    playbook.last_used_at = datetime.now()
    db.commit()
    return execution_id


__all__ = ["event_run"]
