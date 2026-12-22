"""What ``/api/workspaces/current/budget`` reads and saves (PRD-307 §4.1, §10.3, items 3 and 9)."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.models.budgets import DEFAULT_ALERT_THRESHOLDS
from core.workspaces.audit import AuditService
from services.budgets import known, store
from services.budgets.notices import crossed, forget_all, tell
from services.budgets.periods import periods_at

logger = logging.getLogger(__name__)

AUDIT_ACTION = "workspace.spending_limit.changed"
AUDIT_RESOURCE = "workspace_budget"
RECENT_ALERTS = 10

_SAVE = text(
    "INSERT INTO workspace_budgets (workspace_id, daily_limit_usd, monthly_limit_usd, hard_stop, "
    "fail_closed_on_error, alert_thresholds, recount_after, updated_by, updated_at) "
    "VALUES (CAST(:ws AS uuid), :daily, :monthly, :hard_stop, COALESCE(:fail_closed, true), "
    "COALESCE(CAST(:thresholds AS jsonb), CAST(:usual AS jsonb)), now() + make_interval(secs => :delay), :by, now()) "
    "ON CONFLICT (workspace_id) DO UPDATE SET daily_limit_usd = EXCLUDED.daily_limit_usd, "
    "monthly_limit_usd = EXCLUDED.monthly_limit_usd, hard_stop = EXCLUDED.hard_stop, "
    "fail_closed_on_error = COALESCE(:fail_closed, workspace_budgets.fail_closed_on_error), "
    "alert_thresholds = COALESCE(CAST(:thresholds AS jsonb), workspace_budgets.alert_thresholds), "
    "updated_by = EXCLUDED.updated_by, updated_at = now()")
_REMOVE = text("DELETE FROM workspace_budgets WHERE workspace_id = CAST(:ws AS uuid)")
_TELL_AGAIN = text("DELETE FROM budget_alert_events WHERE workspace_id = CAST(:ws AS uuid) "
                   "AND period_key = :key AND threshold_pct <> ALL(:reached)")
_ALERTS = text("SELECT period_kind, period_key, threshold_pct, limit_usd, spent_usd, created_at "
               "FROM budget_alert_events WHERE workspace_id = CAST(:ws AS uuid) "
               "ORDER BY created_at DESC, threshold_pct DESC LIMIT :count")


@dataclass(frozen=True)
class LimitChange:
    """What a person saves. Both limits None: no limit. The last two None: as they are."""

    daily_limit_usd: Optional[Decimal]
    monthly_limit_usd: Optional[Decimal]
    hard_stop: bool
    fail_closed_on_error: Optional[bool] = None
    alert_thresholds: Optional[Tuple[int, ...]] = None

    @property
    def is_no_limit(self) -> bool:
        return self.daily_limit_usd is None and self.monthly_limit_usd is None


def view(db: Session, workspace_id: UUID) -> Dict[str, Any]:
    """The limits and the spend of this UTC day and month. With no limit the spend comes from the ledger."""
    budget = store.read_budget(db, workspace_id)
    if budget is None:
        day, month = (store.PeriodSpend(period, store.ledger_spend(db, workspace_id, period), 0, None)
                      for period in periods_at(store.database_now(db)))
    else:
        now = store.standing(db, workspace_id, budget)
        day, month = now.day, now.month
    return {**_limits(budget), "day": _period(day), "month": _period(month),
            "recent_alerts": _alerts(db, workspace_id), "applies_within_seconds": known.FRESH_SECONDS}


def _limits(budget: Optional[store.Budget]) -> Dict[str, Any]:
    return {
        "daily_limit_usd": _number(budget.daily_limit_usd) if budget else None,
        "monthly_limit_usd": _number(budget.monthly_limit_usd) if budget else None,
        "hard_stop": budget.hard_stop if budget else True,
        "fail_closed_on_error": budget.fail_closed_on_error if budget else True,
        "alert_thresholds": list(budget.alert_thresholds if budget else DEFAULT_ALERT_THRESHOLDS),
        "updated_at": budget.updated_at.isoformat() if budget else None,
    }


def _number(amount: Optional[Decimal]) -> Optional[float]:
    return None if amount is None else float(amount)


def _period(spend: store.PeriodSpend) -> Dict[str, Any]:
    percent = spend.percent
    return {"key": spend.period.key, "starts_at": spend.period.start.isoformat(),
            "resets_at": spend.period.end.isoformat(), "spent_usd": _number(spend.spent_usd),
            "utilization_pct": None if percent is None else round(percent, 1),
            "unpriced_calls_count": spend.unpriced_calls}


def _alerts(db: Session, workspace_id: UUID) -> List[Dict[str, Any]]:
    rows = db.execute(_ALERTS, {"ws": str(workspace_id), "count": RECENT_ALERTS}).fetchall()
    return [{"period": row.period_kind, "period_key": row.period_key, "threshold_pct": row.threshold_pct,
             "limit_usd": _number(row.limit_usd), "spent_usd": _number(row.spent_usd),
             "at": row.created_at.isoformat()} for row in rows]


def save(db: Session, workspace_id: UUID, change: LimitChange, user_id: Optional[int]) -> Dict[str, Any]:
    """Save the limits with their audit record, count what is spent already, and answer the new view.

    A first limit counts what the workspace spent before it: the day and the month are added up from the ledger,
    here and once more when every process has seen the limit (``recount_after``).
    """
    before = store.read_budget(db, workspace_id, lock=True)
    after = None if change.is_no_limit else _write(db, workspace_id, change, user_id)
    if change.is_no_limit:
        db.execute(_REMOVE, {"ws": str(workspace_id)})
    now = store.standing(db, workspace_id, after) if after is not None else None
    if now is not None:
        _tell_again(db, now)
    AuditService(db).add(str(workspace_id), user_id, AUDIT_ACTION, resource_type=AUDIT_RESOURCE,
                         resource_id=str(workspace_id), details={"before": _audited(before), "after": _audited(after)})
    db.commit()
    known.forget(workspace_id)
    logger.info("[budget] workspace %s: user %s changed its spending limit", workspace_id, user_id)
    forget_all()
    tell(now)
    return view(db, workspace_id)


def _write(db: Session, workspace_id: UUID, change: LimitChange, user_id: Optional[int]) -> store.Budget:
    db.execute(_SAVE, {
        "ws": str(workspace_id), "daily": change.daily_limit_usd, "monthly": change.monthly_limit_usd,
        "hard_stop": change.hard_stop, "fail_closed": change.fail_closed_on_error, "by": user_id,
        "thresholds": _json(change.alert_thresholds), "usual": _json(DEFAULT_ALERT_THRESHOLDS),
        "delay": store.RECOUNT_DELAY_SECONDS})
    budget = store.read_budget(db, workspace_id, lock=True)
    if budget is None:
        raise LookupError(f"workspace {workspace_id}: the saved limit is not there")
    store.recount(db, workspace_id, budget.at)
    return budget


def _json(thresholds: Optional[Tuple[int, ...]]) -> Optional[str]:
    return None if thresholds is None else f"[{', '.join(str(int(share)) for share in thresholds)}]"


def _tell_again(db: Session, now: store.Standing) -> None:
    """Forget the shares this period's spend is below with the new limit, so reaching them is told again."""
    for spend in (now.day, now.month):
        db.execute(_TELL_AGAIN, {"ws": str(now.workspace_id), "key": spend.period.key,
                                 "reached": list(crossed(spend, now.budget.alert_thresholds))})


def _audited(budget: Optional[store.Budget]) -> Optional[Dict[str, Any]]:
    if budget is None:
        return None
    return {key: value for key, value in _limits(budget).items() if key != "updated_at"}
