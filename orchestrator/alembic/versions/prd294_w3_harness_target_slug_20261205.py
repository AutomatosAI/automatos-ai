"""PRD-294 Wave 3 (US-303): a HARNESS change can target a stored prompt.

``harness_task_ledger`` gains ``target_slug`` (VARCHAR(120), as long as ``system_prompts.slug``,
nullable): a ``prompt_change`` row names the stored prompt it changes here, install-wide, and leaves
``target_agent_id`` NULL; every other row leaves it NULL. ``ADD COLUMN IF NOT EXISTS``, so the upgrade
is safe on a database ``create_all`` built from the model (which declares the column) and when run
twice. Adding a nullable column rewrites no row. The ledger is written only by HARNESS runs and its
approvals; the lock wait is bounded by ``LOCK_TIMEOUT`` (``SET LOCAL``, its transaction only; set back
to the default as its last statement), as ``prd294_w1_prompt_changes_20261205`` does.

The downgrade drops the column, ``IF EXISTS``: a prompt change's row keeps its kind and values, and
loses the slug it named.

Revision ID: prd294_w3_harness_target_slug_20261205
Revises: prd294_w2_test_cases_20261205
Create Date: 2026-12-05
"""
from __future__ import annotations

from alembic import op

revision = "prd294_w3_harness_target_slug_20261205"
down_revision = "prd294_w2_test_cases_20261205"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"
SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'"
DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT"
ADD_TARGET_SLUG = "ALTER TABLE IF EXISTS harness_task_ledger ADD COLUMN IF NOT EXISTS target_slug VARCHAR(120)"
DROP_TARGET_SLUG = "ALTER TABLE IF EXISTS harness_task_ledger DROP COLUMN IF EXISTS target_slug"


def upgrade() -> None:
    for statement in (SET_LOCK_TIMEOUT, ADD_TARGET_SLUG, DEFAULT_LOCK_TIMEOUT):
        op.execute(statement)


def downgrade() -> None:
    for statement in (SET_LOCK_TIMEOUT, DROP_TARGET_SLUG, DEFAULT_LOCK_TIMEOUT):
        op.execute(statement)
