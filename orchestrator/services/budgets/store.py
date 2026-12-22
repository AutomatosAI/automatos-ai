"""The SQL of a workspace's spending limits (PRD-307 §4.1, §10.3). Every statement names its workspace.

``read_budget(..., lock=True)`` locks the workspace's budget row for the rest of the transaction. The gate, the
ledger's write and a save all take it before they read or change the spend, so for one workspace they run one after
another. The period is the one of the transaction's ``now()``, which is also what dates its ``llm_usage`` row.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Optional, Tuple
from uuid import UUID, uuid4

from sqlalchemy import text
from sqlalchemy.orm import Session

from services.budgets.known import FRESH_SECONDS, NO_LIMIT, Known
from services.budgets.periods import DAY, Period, periods_at

ZERO = Decimal("0")
PERCENT = 100
# By then every process has seen a new limit (known.FRESH_SECONDS), and a usage row being written is committed.
RECOUNT_DELAY_SECONDS = 2 * FRESH_SECONDS

_BUDGET = ("SELECT daily_limit_usd, monthly_limit_usd, hard_stop, fail_closed_on_error, alert_thresholds, "
           "COALESCE(recount_after <= now(), false) AS recount_due, updated_at, now() AS at "
           "FROM workspace_budgets WHERE workspace_id = CAST(:ws AS uuid)")
_READ = text(_BUDGET)
_LOCK = text(_BUDGET + " FOR UPDATE")
_NOW = text("SELECT now()")
_SPENT = text("SELECT accrued_usd, unpriced_calls_count FROM workspace_budget_spend "
              "WHERE workspace_id = CAST(:ws AS uuid) AND period_kind = :kind AND period_key = :key")
_LEDGER = text("SELECT COALESCE(SUM(total_cost), 0) FROM llm_usage "
               "WHERE workspace_id = CAST(:ws AS uuid) AND created_at >= :start AND created_at < :end")
_RESERVED = text("SELECT COALESCE(SUM(estimated_usd), 0) FROM budget_reservations "
                 "WHERE workspace_id = CAST(:ws AS uuid) AND expires_at > clock_timestamp()")
_ADD = text(
    "INSERT INTO workspace_budget_spend (workspace_id, period_kind, period_key, accrued_usd, unpriced_calls_count) "
    "VALUES (CAST(:ws AS uuid), :kind, :key, :cost, :unpriced) "
    "ON CONFLICT (workspace_id, period_kind, period_key) DO UPDATE SET "
    "accrued_usd = workspace_budget_spend.accrued_usd + EXCLUDED.accrued_usd, "
    "unpriced_calls_count = workspace_budget_spend.unpriced_calls_count + EXCLUDED.unpriced_calls_count, "
    "updated_at = now()")
# Never down: a reset of the workspace deletes its usage rows, and the money is spent all the same.
_COUNT = text(
    "INSERT INTO workspace_budget_spend (workspace_id, period_kind, period_key, accrued_usd) "
    "VALUES (CAST(:ws AS uuid), :kind, :key, :spent) "
    "ON CONFLICT (workspace_id, period_kind, period_key) DO UPDATE SET "
    "accrued_usd = GREATEST(workspace_budget_spend.accrued_usd, EXCLUDED.accrued_usd), updated_at = now()")
_RECOUNTED = text("UPDATE workspace_budgets SET recount_after = NULL WHERE workspace_id = CAST(:ws AS uuid)")
_RECOUNT_LATER = text("UPDATE workspace_budgets SET recount_after = now() + make_interval(secs => :delay) "
                      "WHERE workspace_id = CAST(:ws AS uuid)")
_RESERVE = text("INSERT INTO budget_reservations (id, workspace_id, estimated_usd, expires_at) VALUES "
                "(CAST(:id AS uuid), CAST(:ws AS uuid), :usd, clock_timestamp() + make_interval(secs => :ttl))")
_RENEW = text("UPDATE budget_reservations SET expires_at = clock_timestamp() + make_interval(secs => :ttl) "
              "WHERE id = CAST(:id AS uuid) AND workspace_id = CAST(:ws AS uuid)")
_RELEASE = text("DELETE FROM budget_reservations WHERE id = CAST(:id AS uuid) AND workspace_id = CAST(:ws AS uuid)")
_EXPIRED = text("DELETE FROM budget_reservations "
                "WHERE workspace_id = CAST(:ws AS uuid) AND expires_at <= clock_timestamp()")


@dataclass(frozen=True)
class Budget:
    """A workspace's saved limits, and the database's time when they were read."""

    daily_limit_usd: Optional[Decimal]
    monthly_limit_usd: Optional[Decimal]
    hard_stop: bool
    fail_closed_on_error: bool
    alert_thresholds: Tuple[int, ...]
    recount_due: bool
    updated_at: datetime
    at: datetime

    @property
    def known(self) -> Known:
        return Known(limited=True, stops=self.hard_stop, fail_closed=self.fail_closed_on_error)


@dataclass(frozen=True)
class PeriodSpend:
    """What one period has cost, against its limit (None: this period has none)."""

    period: Period
    spent_usd: Decimal
    unpriced_calls: int
    limit_usd: Optional[Decimal]

    @property
    def percent(self) -> Optional[float]:
        """The share of the limit spent, or None with no limit."""
        return float(self.spent_usd / self.limit_usd * PERCENT) if self.limit_usd else None

    def reached(self, reserved: Decimal = ZERO) -> bool:
        return self.limit_usd is not None and self.spent_usd + reserved >= self.limit_usd


@dataclass(frozen=True)
class Standing:
    """Where a workspace stands against its limits now."""

    workspace_id: UUID
    budget: Budget
    day: PeriodSpend
    month: PeriodSpend
    reserved_usd: Decimal

    @property
    def reached_by(self) -> Optional[PeriodSpend]:
        """The period whose limit the spend alone has reached: the month's first, as it takes longer to reset."""
        return self._stopping(ZERO)

    @property
    def stopped_by(self) -> Optional[PeriodSpend]:
        """The period whose limit stops the next call, counting what the calls under way may cost."""
        return self.reached_by or self._stopping(self.reserved_usd)

    def _stopping(self, reserved: Decimal) -> Optional[PeriodSpend]:
        if not self.budget.hard_stop:
            return None
        return next((spend for spend in (self.month, self.day) if spend.reached(reserved)), None)


def read_budget(db: Session, workspace_id: UUID, *, lock: bool = False) -> Optional[Budget]:
    """The workspace's limits, or None when it has none."""
    row = db.execute(_LOCK if lock else _READ, {"ws": str(workspace_id)}).first()
    if row is None:
        return None
    return Budget(row.daily_limit_usd, row.monthly_limit_usd, row.hard_stop, row.fail_closed_on_error,
                  tuple(int(percent) for percent in row.alert_thresholds), row.recount_due, row.updated_at, row.at)


def known_from(budget: Optional[Budget]) -> Known:
    return NO_LIMIT if budget is None else budget.known


def database_now(db: Session) -> datetime:
    return db.execute(_NOW).scalar()


def standing(db: Session, workspace_id: UUID, budget: Budget) -> Standing:
    """The spend of the budget's day and month, and what is reserved."""
    spends = [_period_spend(db, workspace_id, period, budget) for period in periods_at(budget.at)]
    reserved = Decimal(db.execute(_RESERVED, {"ws": str(workspace_id)}).scalar())
    return Standing(workspace_id, budget, spends[0], spends[1], reserved)


def _period_spend(db: Session, workspace_id: UUID, period: Period, budget: Budget) -> PeriodSpend:
    row = db.execute(_SPENT, {"ws": str(workspace_id), "kind": period.kind, "key": period.key}).first()
    limit = budget.daily_limit_usd if period.kind == DAY else budget.monthly_limit_usd
    return PeriodSpend(period, row.accrued_usd if row else ZERO, row.unpriced_calls_count if row else 0, limit)


def ledger_spend(db: Session, workspace_id: UUID, period: Period) -> Decimal:
    """The period's spend, added up from ``llm_usage``."""
    total = db.execute(_LEDGER, {"ws": str(workspace_id), "start": period.start, "end": period.end}).scalar()
    return Decimal(str(total or 0))


def recount(db: Session, workspace_id: UUID, budget_at: datetime) -> None:
    """Raise the day's and the month's spend to what ``llm_usage`` adds up to. The budget row must be locked."""
    for period in periods_at(budget_at):
        db.execute(_COUNT, {"ws": str(workspace_id), "kind": period.kind, "key": period.key,
                          "spent": ledger_spend(db, workspace_id, period)})


def recounted(db: Session, workspace_id: UUID) -> None:
    db.execute(_RECOUNTED, {"ws": str(workspace_id)})


def recount_later(db: Session, workspace_id: UUID) -> None:
    """A cost may be missed: the first call after ``RECOUNT_DELAY_SECONDS`` adds the spend up again."""
    db.execute(_RECOUNT_LATER, {"ws": str(workspace_id), "delay": RECOUNT_DELAY_SECONDS})


def add_spend(db: Session, workspace_id: UUID, at: datetime, cost: Decimal, unpriced: int) -> None:
    """Add a call's cost to its day and its month."""
    for period in periods_at(at):
        db.execute(_ADD, {"ws": str(workspace_id), "kind": period.kind, "key": period.key, "cost": cost,
                          "unpriced": unpriced})


def reserve(db: Session, workspace_id: UUID, usd: Decimal, ttl_seconds: int) -> str:
    """Hold ``usd`` for a call that is about to start; the reservation's id."""
    reservation_id = str(uuid4())
    db.execute(_RESERVE, {"id": reservation_id, "ws": str(workspace_id), "usd": usd, "ttl": ttl_seconds})
    return reservation_id


def renew(db: Session, workspace_id: UUID, reservation_id: str, ttl_seconds: int) -> None:
    db.execute(_RENEW, {"id": reservation_id, "ws": str(workspace_id), "ttl": ttl_seconds})


def release(db: Session, workspace_id: UUID, reservation_id: str) -> None:
    db.execute(_RELEASE, {"id": reservation_id, "ws": str(workspace_id)})


def drop_expired(db: Session, workspace_id: UUID) -> None:
    db.execute(_EXPIRED, {"ws": str(workspace_id)})
