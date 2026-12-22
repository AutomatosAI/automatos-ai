"""A workspace's owners and admins are told as its spend nears a limit, and when it reaches it (PRD-307 §10.3, item 10).

At each share of a limit in ``alert_thresholds`` (50, 80 and 95 percent), and at the limit itself, they get one
notification for each period: a row of ``budget_alert_events`` is claimed and committed first, so of two calls that
cross a share at the same moment one sends it. A call that crosses several shares at once sends the highest. A saved
change to the limits gives back the shares the spend is below again (``settings.save``), so they are told afresh.

It runs after the write that moved the spend is committed, never on an event loop, and never raises.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any, Iterable, Optional, Set, Tuple
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.best_effort import off_loop
from services.budgets import words
from services.budgets.store import PeriodSpend, Standing

logger = logging.getLogger(__name__)

EVENT_TYPE = "spending_limit"
LINK_TYPE = "spending_limit"
STATUS_NEAR = "warning"
STATUS_REACHED = "action_required"
MAX_REMEMBERED = 10_000

_CLAIM = text(
    "INSERT INTO budget_alert_events (workspace_id, period_key, threshold_pct, period_kind, limit_usd, spent_usd) "
    "VALUES (CAST(:ws AS uuid), :key, :percent, :kind, :limit, :spent) "
    "ON CONFLICT (workspace_id, period_key, threshold_pct) DO NOTHING RETURNING threshold_pct")

_lock = threading.Lock()
_claimed: Set[Tuple[Any, ...]] = set()  # shares this process knows are told, so a call past one asks no more


def crossed(spend: PeriodSpend, thresholds: Iterable[int]) -> Tuple[int, ...]:
    """The shares of its limit a period's spend has reached, lowest first; 100 is the limit."""
    percent = spend.percent
    if percent is None:
        return ()
    return tuple(share for share in sorted({*thresholds, words.REACHED}) if percent >= share)


def _untold(standing: Standing) -> Tuple[Tuple[PeriodSpend, Tuple[int, ...]], ...]:
    found = []
    for spend in (standing.day, standing.month):
        shares = crossed(spend, standing.budget.alert_thresholds)
        if shares and _mark(standing.workspace_id, spend, shares[-1]) not in _claimed:
            found.append((spend, shares))
    return tuple(found)


def _mark(workspace_id: UUID, spend: PeriodSpend, share: int) -> Tuple[Any, ...]:
    return str(workspace_id), spend.period.key, spend.limit_usd, share


def tell(standing: Optional[Standing]) -> None:
    """Send what this standing is the first to reach. Nothing to send costs no query."""
    if standing is None:
        return
    untold = _untold(standing)
    if untold:
        _tell(standing, untold)


@off_loop
def _tell(standing: Standing, untold: Tuple[Tuple[PeriodSpend, Tuple[int, ...]], ...]) -> None:
    from core.database.database import SessionLocal

    try:
        db = SessionLocal()
        try:
            for spend, shares in untold:
                _tell_period(db, standing, spend, shares)
        finally:
            db.close()
    except Exception:  # noqa: BLE001 — logged; the limit itself does not depend on the notice
        logger.exception("[budget] workspace %s: its owners were not told about its spending limit",
                         standing.workspace_id)


def _tell_period(db: Session, standing: Standing, spend: PeriodSpend, shares: Tuple[int, ...]) -> None:
    highest = shares[-1]
    first = [share for share in shares if _claim(db, standing.workspace_id, spend, share)]
    db.commit()
    with _lock:
        if len(_claimed) >= MAX_REMEMBERED:
            _claimed.clear()
        _claimed.add(_mark(standing.workspace_id, spend, highest))
    if highest in first:
        asyncio.run(_send(db, standing, spend, highest))
        db.commit()


def _claim(db: Session, workspace_id: UUID, spend: PeriodSpend, share: int) -> bool:
    row = db.execute(_CLAIM, {"ws": str(workspace_id), "key": spend.period.key, "percent": share,
                              "kind": spend.period.kind, "limit": spend.limit_usd, "spent": spend.spent_usd}).first()
    return row is not None


async def _send(db: Session, standing: Standing, spend: PeriodSpend, share: int) -> None:
    from core.services.notification_dispatcher import NotificationDispatcher
    from services.push.recipients import workspace_admins

    title, message = words.notice(spend, share, stops=standing.budget.hard_stop)
    dispatcher = NotificationDispatcher(db, str(standing.workspace_id))
    for person in workspace_admins(db, standing.workspace_id):
        await dispatcher.dispatch(event_type=EVENT_TYPE, title=title, message=message, link_type=LINK_TYPE,
                                  link_id=spend.period.kind, user_id=person,
                                  status=STATUS_REACHED if share == words.REACHED else STATUS_NEAR)


def forget_all() -> None:
    """Start again, as a new process does (tests)."""
    with _lock:
        _claimed.clear()
