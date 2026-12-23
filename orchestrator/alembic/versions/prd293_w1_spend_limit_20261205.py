"""PRD-293 Wave 1 (US-110): ``llm_cost_audit.daily_budget_alert_usd`` leaves system_settings.

The daily spend limit is ``llm_cost_audit.spend_ceiling_usd`` (``services/daily_spend_guard.py``), and
the seed no longer defines ``daily_budget_alert_usd``. This revision retires that row, keeping a limit
somebody chose (PRD-293 D27):

1. When ``daily_budget_alert_usd`` holds a number other than the seeded 20 (compared as a number, so
   ``20``, ``20.0`` and ``20.00`` are all the seeded value; ``nan`` and ``inf`` are not numbers here, as
   the guard does not read them as a limit), somebody chose it. It is copied to
   ``spend_ceiling_usd`` when that row holds no limit of its own: the row is absent (a new row is
   added, copied from the old one but for its key and its default, which is empty), or its value is
   empty or not a number (the value is replaced). Who set it and when (``set_at``, ``set_by``, which
   ``prd293_w1_setting_set_by_20261205`` adds and back-fills) go with the value, so the limit reads as
   set by a person. A ``spend_ceiling_usd`` that holds a number, 0 included, is kept as it is.
2. Every ``daily_budget_alert_usd`` row is deleted.

Of several rows with one key, the first by id is the one read. Every statement uses bound parameters.
On a database without the table, or without the old row (one ``create_all`` built, or a second run),
nothing changes. The new row's description and validation rules are left empty: the seed writes them
at the next start.

The downgrade does nothing, as for the other revisions that delete rows nothing reads
(``prd293_w1_dead_settings_20261205``): the seed no longer defines the old row and nothing reads it.

Revision ID: prd293_w1_spend_limit_20261205
Revises: prd293_w1_setting_set_by_20261205
Create Date: 2026-12-05
"""
from __future__ import annotations

import logging
import math
from typing import Any, Optional

import sqlalchemy as sa
from alembic import op

revision = "prd293_w1_spend_limit_20261205"
down_revision = "prd293_w1_setting_set_by_20261205"
branch_labels = None
depends_on = None

logger = logging.getLogger("alembic.runtime.migration")

TABLE = "system_settings"
CATEGORY = "llm_cost_audit"
OLD_KEY = "daily_budget_alert_usd"
LIMIT_KEY = "spend_ceiling_usd"
SEEDED_OLD_USD = 20.0
LIMIT_DEFAULT = ""

SELECT_ROWS = "SELECT id, value FROM system_settings WHERE category = :category AND key = :key ORDER BY id"
INSERT_LIMIT = (
    "INSERT INTO system_settings "
    "(category, key, value, value_type, is_sensitive, is_required, default_value, created_by, set_at, set_by) "
    "SELECT category, :key, value, value_type, is_sensitive, is_required, :default_value, created_by, "
    "set_at, set_by FROM system_settings WHERE id = :source_id"
)
UPDATE_VALUE = (
    "UPDATE system_settings SET (value, set_at, set_by) = "
    "(SELECT value, set_at, set_by FROM system_settings WHERE id = :source_id) WHERE id = :id"
)
DELETE_ROWS = "DELETE FROM system_settings WHERE category = :category AND key = :key"


def _number(value: Any) -> Optional[float]:
    """The value as a finite number, or None when it is missing, empty or not one (``nan``, ``inf``)."""
    if value is None:
        return None
    try:
        number = float(str(value).strip())
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _chosen(value: Any) -> bool:
    """A number other than the seeded 20: somebody set it."""
    number = _number(value)
    return number is not None and number != SEEDED_OLD_USD


def _rows(bind, key: str) -> list:
    return list(bind.execute(sa.text(SELECT_ROWS), {"category": CATEGORY, "key": key}).fetchall())


def _carry_a_chosen_limit(bind) -> int:
    """Copy a chosen old value to ``spend_ceiling_usd`` when that row holds no limit; 1 if copied."""
    old_rows = _rows(bind, OLD_KEY)
    if not old_rows:
        return 0
    old_id, old_value = old_rows[0]
    if not _chosen(old_value):
        return 0
    limit_rows = _rows(bind, LIMIT_KEY)
    if not limit_rows:
        bind.execute(sa.text(INSERT_LIMIT), {"key": LIMIT_KEY, "default_value": LIMIT_DEFAULT, "source_id": old_id})
        return 1
    limit_id, limit_value = limit_rows[0]
    if _number(limit_value) is not None:
        return 0
    bind.execute(sa.text(UPDATE_VALUE), {"source_id": old_id, "id": limit_id})
    return 1


def upgrade() -> None:
    bind = op.get_bind()
    if not sa.inspect(bind).has_table(TABLE):
        logger.info("[prd293_w1_spend_limit] no %s table: nothing to retire", TABLE)
        return
    carried = _carry_a_chosen_limit(bind)
    deleted = bind.execute(sa.text(DELETE_ROWS), {"category": CATEGORY, "key": OLD_KEY}).rowcount or 0
    logger.info(
        "[prd293_w1_spend_limit] %d chosen limit(s) carried over, %d old row(s) deleted", carried, deleted,
    )


def downgrade() -> None:
    """No-op: the old row is not put back (see the module docstring)."""
