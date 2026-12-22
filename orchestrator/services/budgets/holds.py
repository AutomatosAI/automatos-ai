"""Work a spending limit holds, and when it may run again (PRD-307 §10.3, item 8).

``stop_reason`` asks the question the gate asks, with the same answer: a hold is lifted exactly when the gate would
let the next call through, so held work never bounces. ``why_not_start`` is for work about to start.

* A board ticket: ``api.board_tasks`` parks it with the daily spend guard's own hold, and that guard's release
  asks ``stop_reason`` too (``services.daily_spend_guard``).
* A Mission: ``modules.coordination.limit_pause``. A Playbook run: ``services.budgets.playbook_holds``.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from sqlalchemy.orm import Session

from services.budgets import known, store, words
from services.budgets.gate import as_uuid

logger = logging.getLogger(__name__)


def stop_reason(db: Session, workspace_id: Any) -> Optional[str]:
    """Why the workspace's next model call would be refused, or None. A failed read is raised."""
    workspace = as_uuid(workspace_id)
    held = known.fresh(workspace) if workspace is not None else known.NO_LIMIT
    if workspace is None or (held is not None and not held.stops):
        return None
    began = known.reading()
    budget = store.read_budget(db, workspace)
    known.keep(workspace, store.known_from(budget), began)
    if budget is None:
        return None
    now = store.standing(db, workspace, budget)
    return words.stop_sentence(now) if now.stopped_by is not None else None


def why_not_start(workspace_id: Any, what: str) -> Optional[str]:
    """``stop_reason`` for ``what``, read on a session of its own. When it cannot be read the work starts, and the
    gate answers for its first model call."""
    from core.database.database import SessionLocal

    try:
        db = SessionLocal()
        try:
            reason = stop_reason(db, workspace_id)
        finally:
            db.close()
    except Exception:  # noqa: BLE001 — logged; the gate still stands in front of every model call
        logger.warning("[budget] workspace %s: its limit could not be read before %s starts", workspace_id, what,
                       exc_info=True)
        return None
    if reason is not None:
        logger.info("[budget] %s waits: workspace %s is at its spending limit", what, workspace_id)
    return reason
