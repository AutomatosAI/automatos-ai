"""A call's cost goes from its reservation to the period's spend (PRD-307 §10.3, item 2).

``UsageTracker.track`` calls ``settle`` in the transaction that writes the call's ``llm_usage`` row, before its
commit. Holding the workspace's budget row, it adds the cost to the day and the month and deletes the reservation.
The three writes are seen together or not at all, so at no moment is the cost in neither place. When that
transaction never commits, the reservation stays until its time is over.

A workspace with no limit costs nothing here (``services.budgets.known``). A failure here is undone to the savepoint
and logged: the usage row is still written, and a later call adds the spend up again from the ledger.
"""
from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from services.budgets import known, store

logger = logging.getLogger(__name__)


def settle(db: Session, workspace_id: UUID, cost_usd: float, *, unpriced: bool) -> Optional[store.Standing]:
    """Book the call on ``db``, uncommitted. Where the workspace now stands, or None when it has no limit."""
    from core.llm.usage_context import current_usage_scope

    held = known.fresh(workspace_id)
    if held is not None and not held.limited:
        return None
    reservation_id = current_usage_scope().get("budget_reservation")
    began = known.reading()
    try:
        with db.begin_nested():
            budget = store.read_budget(db, workspace_id, lock=True)
            known.keep(workspace_id, store.known_from(budget), began)
            return _book(db, workspace_id, budget, Decimal(str(cost_usd)), unpriced, reservation_id)
    except Exception:  # noqa: BLE001 — the usage row must still be written; the spend is added up again
        logger.warning("[budget] workspace %s: a call's cost was not added to its spend", workspace_id, exc_info=True)
        _add_up_again(workspace_id)
        return None


def _book(db: Session, workspace_id: UUID, budget: Optional[store.Budget], cost: Decimal, unpriced: bool,
          reservation_id: Any) -> Optional[store.Standing]:
    if reservation_id:
        store.release(db, workspace_id, reservation_id)
    if budget is None:
        return None
    store.add_spend(db, workspace_id, budget.at, cost, int(unpriced))
    if budget.recount_due:  # the usage row is flushed, so the ledger's sum holds this call too
        store.recount(db, workspace_id, budget.at)
        store.recounted(db, workspace_id)
    return store.standing(db, workspace_id, budget)


def _add_up_again(workspace_id: UUID) -> None:
    last = known.last(workspace_id)
    if last is None or not last.limited:
        return
    from core.best_effort import off_loop
    from core.database.database import SessionLocal

    @off_loop
    def mark() -> None:
        db = SessionLocal()
        try:
            store.recount_later(db, workspace_id)
            db.commit()
        except Exception:  # noqa: BLE001 — logged; a save of the limit adds the spend up again too
            logger.exception("[budget] workspace %s: its spend could not be marked to be added up again", workspace_id)
        finally:
            db.close()
    mark()
