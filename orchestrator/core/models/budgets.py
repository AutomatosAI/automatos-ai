"""A workspace's spending limits, and what its model calls have cost against them (PRD-307 Wave 1).

* ``WorkspaceBudget``: the limits of a workspace that set one: in USD for a UTC day, for a UTC month, or both.
  No row is no limit, and nothing creates a row but a person saving one. ``recount_after`` is set when the first
  limit is saved: other processes may take up to the cache's life to see it, so the first call after that time
  adds the spend up again from ``llm_usage``, once.
* ``WorkspaceBudgetSpend``: what a period has cost so far. The usage ledger adds to it in the same transaction as
  its ``llm_usage`` row (``services.budgets.settle``). ``unpriced_calls_count``: calls of a model with no known
  price, which the ledger books at $0.
* ``BudgetReservation``: what a model call under way may cost, held against the limit until its cost is booked.
* ``BudgetAlertEvent``: one row for each share of a limit the owners were told about, once a period.

All four go with the workspace (ON DELETE CASCADE). ``alembic/versions/prd307_w1_workspace_budgets_20261222.py``
makes them.
"""
from __future__ import annotations

import uuid

from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Index, Integer, Numeric, String, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.sql import func

from core.database.base import Base

PERIOD_KIND_MAX = 8
PERIOD_KEY_MAX = 16
DEFAULT_ALERT_THRESHOLDS = (50, 80, 95)


def _workspace_key(**kwargs: object) -> Column:
    return Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False, **kwargs)


class WorkspaceBudget(Base):
    """The spending limits of one workspace. No row: no limit."""

    __tablename__ = "workspace_budgets"

    workspace_id = _workspace_key(primary_key=True)
    daily_limit_usd = Column(Numeric(12, 4), nullable=True)
    monthly_limit_usd = Column(Numeric(12, 4), nullable=True)
    hard_stop = Column(Boolean, nullable=False, default=True, server_default=text("true"))
    fail_closed_on_error = Column(Boolean, nullable=False, default=True, server_default=text("true"))
    alert_thresholds = Column(JSONB, nullable=False, default=lambda: list(DEFAULT_ALERT_THRESHOLDS),
                              server_default=text("'[50, 80, 95]'::jsonb"))
    recount_after = Column(DateTime(timezone=True), nullable=True)
    updated_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


class WorkspaceBudgetSpend(Base):
    """What one workspace's calls cost in one UTC day or month."""

    __tablename__ = "workspace_budget_spend"

    workspace_id = _workspace_key(primary_key=True)
    period_kind = Column(String(PERIOD_KIND_MAX), primary_key=True)  # day | month
    period_key = Column(String(PERIOD_KEY_MAX), primary_key=True)  # 2026-12-22 | 2026-12
    accrued_usd = Column(Numeric(18, 8), nullable=False, default=0, server_default=text("0"))
    unpriced_calls_count = Column(Integer, nullable=False, default=0, server_default=text("0"))
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


class BudgetReservation(Base):
    """What one model call under way may cost, until ``expires_at``."""

    __tablename__ = "budget_reservations"
    __table_args__ = (Index("ix_budget_reservations_workspace_expires", "workspace_id", "expires_at"),)

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    workspace_id = _workspace_key()
    estimated_usd = Column(Numeric(18, 8), nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)


class BudgetAlertEvent(Base):
    """The owners were told that a period's spend reached ``threshold_pct`` of its limit."""

    __tablename__ = "budget_alert_events"

    workspace_id = _workspace_key(primary_key=True)
    period_key = Column(String(PERIOD_KEY_MAX), primary_key=True)
    threshold_pct = Column(Integer, primary_key=True, autoincrement=False)
    period_kind = Column(String(PERIOD_KIND_MAX), nullable=False)
    limit_usd = Column(Numeric(12, 4), nullable=False)
    spent_usd = Column(Numeric(18, 8), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


__all__ = ["DEFAULT_ALERT_THRESHOLDS", "BudgetAlertEvent", "BudgetReservation", "WorkspaceBudget",
           "WorkspaceBudgetSpend"]
