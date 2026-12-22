"""The gate in front of every model call of a workspace with a spending limit (PRD-307 §10.3).

``LLMManager._credit_gate`` calls ``before_budgeted_call`` beside the credits' gate. It applies to a call on any key
and in any edition; ``services.credits.gate`` exempts own keys and editions that do not bill, so neither covers the
other. What it does:

1. No limit, or one that only warns: the call goes ahead with no query (``services.budgets.known``).
2. Else, holding the workspace's budget row: at the limit, counting what other calls under way may cost, the call is
   refused with ``BudgetExceededError``; under it, what this call may cost is reserved. When only those other calls
   stand in the way, the call waits for them first (``services.budgets.waiting``).
3. The limit cannot be read: refused with ``BudgetCheckUnavailableError`` when the workspace is known to have a limit
   that stops work and chose to stop then, or, when this process never read one, when the install did
   (``BUDGET_GATE_FAIL_CLOSED_ON_COLD_ERROR``). Else it goes ahead, and the log says so.

A call goes ahead while the spend is under the limit, whatever its own cost, so a limit is passed by at most one
call. ``within_spending_limit`` wraps the manager's two call methods and gives the reservation back however the call
ends (``services.budgets.reservation``). ``allows_the_call`` is the same gate for a paid call made without the
manager, which its caller can do without (``core.llm.decisions.typesafe_client``).
"""
from __future__ import annotations

import asyncio
import functools
import logging
from typing import Any, Awaitable, Callable, Optional
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from config import config
from services.budgets import estimate, known, store, words
from services.budgets.errors import BudgetCheckUnavailableError, BudgetExceededError, SpendingStop
from services.budgets.notices import tell
from services.budgets.reservation import RESERVATION_TTL_SECONDS, current_hold, holding
from services.budgets.waiting import CallsUnderWay

logger = logging.getLogger(__name__)

# How long a call waits for the workspace's budget row; past it, the limit counts as unreadable.
_LOCK_WAIT = text("SET LOCAL lock_timeout = '5s'")


def within_spending_limit(call: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """Wrap ``LLMManager.generate_response``: one hold for each call, closed on success, failure and cancellation."""
    @functools.wraps(call)
    async def wrapped(self: Any, messages: Any, tools: Any = None, *args: Any, **kwargs: Any) -> Any:
        with holding(messages, tools):
            return await call(self, messages, tools, *args, **kwargs)
    return wrapped


def within_spending_limit_sync(call: Callable[..., Any]) -> Callable[..., Any]:
    """The same for ``LLMManager.generate_response_sync``."""
    @functools.wraps(call)
    def wrapped(self: Any, messages: Any, *args: Any, **kwargs: Any) -> Any:
        with holding(messages, None):
            return call(self, messages, *args, **kwargs)
    return wrapped


def as_uuid(value: Any) -> Optional[UUID]:
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except ValueError:
        return None


def before_budgeted_call(manager: Any, workspace_id: Any) -> None:
    """Let the call through, with what it may cost reserved, or raise a ``SpendingStop``."""
    workspace = as_uuid(workspace_id)
    if workspace is None:
        return
    held = known.fresh(workspace)
    if held is not None and not held.stops:
        return
    try:
        refused = _admit(manager, workspace)
    except Exception as exc:  # noqa: BLE001 — a failed read stops the call or not as the owner chose, and is logged
        _on_failed_read(workspace, exc)
        return
    if refused is None:
        return
    if refused.reached_by is None:
        logger.info("[budget] workspace %s: its calls under way may use the rest of its limit", workspace)
        raise CallsUnderWay(words.stop_sentence(refused),
                            functools.partial(before_budgeted_call, manager, workspace_id))
    logger.info("[budget] workspace %s is at its limit: a model call was refused", workspace)
    tell(refused)
    raise BudgetExceededError(words.stop_sentence(refused))


async def allows_the_call(workspace_id: Any) -> bool:
    """The gate for a call whose caller carries on without it, inside ``holding(..., usd)``: False, logged, where a
    model call would be refused. It never waits for the calls under way."""
    try:
        await asyncio.to_thread(before_budgeted_call, None, workspace_id)
    except SpendingStop as stop:
        logger.info("[budget] workspace %s: a call its caller can do without was not made: %s", workspace_id, stop)
        return False
    return True


def _admit(manager: Any, workspace: UUID) -> Optional[store.Standing]:
    """Where the workspace stands when its limit refuses the call; None when the call goes ahead."""
    from core.database.database import SessionLocal

    began = known.reading()
    db = SessionLocal()
    try:
        budget = store.read_budget(db, workspace)
        known.keep(workspace, store.known_from(budget), began)
        if budget is None or not budget.hard_stop:
            return None
        return _reserve(db, manager, workspace)
    finally:
        db.close()


def _reserve(db: Session, manager: Any, workspace: UUID) -> Optional[store.Standing]:
    hold = current_hold()
    usd = store.ZERO
    if hold is not None:
        usd = hold.usd if hold.usd is not None else estimate.call_cost_usd(
            db, workspace, manager, hold.messages, hold.tools)
    db.execute(_LOCK_WAIT)
    budget = store.read_budget(db, workspace, lock=True)
    if budget is None:
        return None
    if budget.recount_due:
        store.recount(db, workspace, budget.at)
        store.recounted(db, workspace)
    store.drop_expired(db, workspace)
    now = store.standing(db, workspace, budget)
    if now.stopped_by is not None:
        db.commit()
        return now
    reservation_id = store.reserve(db, workspace, usd, RESERVATION_TTL_SECONDS) if usd > 0 else None
    db.commit()
    if reservation_id is not None and hold is not None:
        hold.hold(workspace, reservation_id)
    return None


def _on_failed_read(workspace: UUID, exc: Exception) -> None:
    last = known.last(workspace)
    if last is None:
        stops = config.BUDGET_GATE_FAIL_CLOSED_ON_COLD_ERROR
    else:
        stops = last.stops and last.fail_closed
    logger.error("[budget] workspace %s: its spending limit could not be checked (%s); the call %s", workspace,
                 type(exc).__name__, "was refused" if stops else "goes ahead", exc_info=exc)
    if stops:
        raise BudgetCheckUnavailableError() from exc
