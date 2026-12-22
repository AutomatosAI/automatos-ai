"""Work a spending limit holds, and when it may run again (PRD-307 §10.3, item 8).

``stop_reason`` asks the question the gate asks, with the same answer: a hold is lifted exactly when the gate would
let the next call through, so held work never bounces. ``limit_reached`` and ``why_not_start`` are for work about to
start: they leave out what calls under way may cost, as the gate waits for those and a hold would outlast them.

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
    now = _standing(db, workspace_id)
    return words.stop_sentence(now) if now is not None and now.stopped_by is not None else None


def limit_reached(db: Session, workspace_id: Any) -> Optional[str]:
    """Why no work may start: the spend itself has reached a limit. None otherwise. A failed read is raised."""
    now = _standing(db, workspace_id)
    return words.stop_sentence(now) if now is not None and now.reached_by is not None else None


def _standing(db: Session, workspace_id: Any) -> Optional[store.Standing]:
    """Where the workspace stands, or None with no limit that stops work."""
    workspace = as_uuid(workspace_id)
    held = known.fresh(workspace) if workspace is not None else known.NO_LIMIT
    if workspace is None or (held is not None and not held.stops):
        return None
    began = known.reading()
    budget = store.read_budget(db, workspace)
    known.keep(workspace, store.known_from(budget), began)
    if budget is None:
        return None
    return store.standing(db, workspace, budget)


def why_not_start(workspace_id: Any, what: str) -> Optional[str]:
    """``limit_reached`` for ``what``, read on a session of its own. When it cannot be read the work starts, and the
    gate answers for its first model call."""
    from core.database.database import SessionLocal

    try:
        db = SessionLocal()
        try:
            reason = limit_reached(db, workspace_id)
        finally:
            db.close()
    except Exception:  # noqa: BLE001 — logged; the gate still stands in front of every model call
        logger.warning("[budget] workspace %s: its limit could not be read before %s starts", workspace_id, what,
                       exc_info=True)
        return None
    if reason is not None:
        logger.info("[budget] %s waits: workspace %s is at its spending limit", what, workspace_id)
    return reason
