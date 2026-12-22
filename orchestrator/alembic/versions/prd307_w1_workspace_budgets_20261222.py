"""PRD-307 Wave 1: a workspace's spending limits, its spend by period, its calls under way and its alerts.

Expand-only. Four new tables and no rows: a workspace has no limit until a person saves one. A database the
models built already (``create_all``) keeps its tables and gets the index if it is missing.

Revision ID: prd307_w1_workspace_budgets_20261222
Revises: prd311_w1_allow_agent_read_20261216
"""
from __future__ import annotations

from alembic import op

revision = "prd307_w1_workspace_budgets_20261222"
down_revision = "prd311_w1_allow_agent_read_20261216"
branch_labels = None
depends_on = None

_TABLES = (
    """
    CREATE TABLE IF NOT EXISTS workspace_budgets (
        workspace_id UUID PRIMARY KEY REFERENCES workspaces(id) ON DELETE CASCADE,
        daily_limit_usd NUMERIC(12, 4),
        monthly_limit_usd NUMERIC(12, 4),
        hard_stop BOOLEAN NOT NULL DEFAULT true,
        fail_closed_on_error BOOLEAN NOT NULL DEFAULT true,
        alert_thresholds JSONB NOT NULL DEFAULT '[50, 80, 95]'::jsonb,
        recount_after TIMESTAMPTZ,
        updated_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workspace_budget_spend (
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        period_kind VARCHAR(8) NOT NULL,
        period_key VARCHAR(16) NOT NULL,
        accrued_usd NUMERIC(18, 8) NOT NULL DEFAULT 0,
        unpriced_calls_count INTEGER NOT NULL DEFAULT 0,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (workspace_id, period_kind, period_key)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS budget_reservations (
        id UUID PRIMARY KEY,
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        estimated_usd NUMERIC(18, 8) NOT NULL,
        expires_at TIMESTAMPTZ NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_budget_reservations_workspace_expires
        ON budget_reservations (workspace_id, expires_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS budget_alert_events (
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        period_key VARCHAR(16) NOT NULL,
        threshold_pct INTEGER NOT NULL,
        period_kind VARCHAR(8) NOT NULL,
        limit_usd NUMERIC(12, 4) NOT NULL,
        spent_usd NUMERIC(18, 8) NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (workspace_id, period_key, threshold_pct)
    )
    """,
)


def upgrade() -> None:
    for statement in _TABLES:
        op.execute(statement)


def downgrade() -> None:
    for table in ("budget_alert_events", "budget_reservations", "workspace_budget_spend", "workspace_budgets"):
        op.execute(f"DROP TABLE IF EXISTS {table}")
