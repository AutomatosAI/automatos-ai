"""PRD-293 Wave 2 (US-202): the request limits take the names of what they limit, and start unset.

The Limits screen owns two request limits, read on every request through the settings resolver
(``core/auth/app_rate_limit.py``): ``api_rate_limiting.requests_per_minute`` and
``api_rate_limiting.server_key_requests_per_minute``. The seed writes them at their defaults. A
value on the screen applies only once somebody sets it there (``set_at`` is not null), and nothing
may start limiting on the day this merges (PRD-293 D25), so:

1. The old rows, ``requests_per_window`` and ``window_seconds``, are deleted. Nothing ever read
   them, so a value stored on them never applied, and it is not carried to the new names.
2. A row under a new name that already exists (a seed wrote it before this revision ran) is put
   back to its default and marked as set by nobody: its value becomes its ``default_value``, and
   ``set_at`` and ``set_by`` are cleared. The settings resolver reads a row that nobody set as the
   default, so a value left on it would still apply while the policy plane is on.
3. The daily spend limit, ``llm_cost_audit.spend_ceiling_usd``, is now read only when it was set
   here. The seed writes it empty and later boots never rewrite a value, so a number on it was put
   there by a person: a row that holds a number and no ``set_at`` takes its ``updated_at`` (or now),
   so a limit somebody chose is kept (PRD-293 D27). An empty row, or one that is not a number, is
   left as it is.
4. The log level, ``system_logging.log_level``, is read through the settings resolver too, and a level
   set here applies over ``LOG_LEVEL`` (PRD-293 US-203). A level stored before this release never
   applied, so the row is put back to its default and marked as set by nobody, as in step 2: every
   process keeps the level ``LOG_LEVEL`` (or the default) gives it on the day this merges. Before it is
   put back, a stored level that differs from its default is named in one info line (a log level is
   not a secret), so an operator who stored one learns it was reset.

Every statement uses bound parameters. On a database without the table, or without the rows (one
``create_all`` built, or a second run), nothing changes.

The downgrade does nothing, as for the other revisions that delete rows nothing reads
(``prd293_w1_dead_settings_20261205``): the seed no longer defines the old rows.

Revision ID: prd293_w2_limit_keys_20261205
Revises: prd293_w2_sampling_rows_20261205
Create Date: 2026-12-05
"""
from __future__ import annotations

import logging
import math
from typing import Any

import sqlalchemy as sa
from alembic import op

revision = "prd293_w2_limit_keys_20261205"
down_revision = "prd293_w2_sampling_rows_20261205"
branch_labels = None
depends_on = None

logger = logging.getLogger("alembic.runtime.migration")

TABLE = "system_settings"
LIMIT_CATEGORY = "api_rate_limiting"
OLD_KEYS = ("requests_per_window", "window_seconds")
NEW_KEYS = ("requests_per_minute", "server_key_requests_per_minute")
SPEND_CATEGORY = "llm_cost_audit"
SPEND_KEY = "spend_ceiling_usd"
LOG_CATEGORY = "system_logging"
LOG_KEYS = ("log_level",)

DELETE_ROWS = "DELETE FROM system_settings WHERE category = :category AND key = :key"
CLEAR_SET = (
    "UPDATE system_settings SET value = default_value, set_at = NULL, set_by = NULL "
    "WHERE category = :category AND key = :key "
    "AND (set_at IS NOT NULL OR set_by IS NOT NULL OR value IS DISTINCT FROM default_value)"
)
UNMARKED_ROWS = (
    "SELECT id, value FROM system_settings "
    "WHERE category = :category AND key = :key AND set_at IS NULL ORDER BY id"
)
MARK_SET = "UPDATE system_settings SET set_at = COALESCE(updated_at, NOW()) WHERE id = :id AND set_at IS NULL"
STORED_LEVELS = (
    "SELECT value, default_value FROM system_settings "
    "WHERE category = :category AND key = :key ORDER BY id"
)


def _is_number(value: Any) -> bool:
    """True when ``value`` is a finite number, as the spend guard reads one."""
    try:
        return math.isfinite(float(str(value).strip()))
    except (TypeError, ValueError):
        return False


def _run(bind, statement: str, keys: tuple, category: str) -> int:
    """``statement`` once for each key; the rows it touched."""
    query = sa.text(statement)
    return sum(bind.execute(query, {"category": category, "key": key}).rowcount or 0 for key in keys)


def _keep_a_chosen_spend_limit(bind) -> int:
    """Mark a spend limit that holds a number as set here; the rows marked."""
    rows = bind.execute(sa.text(UNMARKED_ROWS), {"category": SPEND_CATEGORY, "key": SPEND_KEY}).fetchall()
    marked = 0
    for row_id, value in rows:
        if _is_number(value):
            marked += bind.execute(sa.text(MARK_SET), {"id": row_id}).rowcount or 0
    return marked


def _name_stored_levels(bind) -> None:
    """One info line for each stored log level that differs from its default, naming it and the default it
    is reset to: it never applied, and the operator who stored it learns it is gone."""
    for key in LOG_KEYS:
        rows = bind.execute(sa.text(STORED_LEVELS), {"category": LOG_CATEGORY, "key": key}).fetchall()
        for value, default in rows:
            if (value or "").strip() and value != default:
                logger.info("[prd293_w2_limit_keys] %s.%s held the log level %r, which never applied; "
                            "it is reset to its default %r", LOG_CATEGORY, key, value, default)


def upgrade() -> None:
    bind = op.get_bind()
    if not sa.inspect(bind).has_table(TABLE):
        logger.info("[prd293_w2_limit_keys] no %s table: nothing to change", TABLE)
        return
    deleted = _run(bind, DELETE_ROWS, OLD_KEYS, LIMIT_CATEGORY)
    cleared = _run(bind, CLEAR_SET, NEW_KEYS, LIMIT_CATEGORY)
    marked = _keep_a_chosen_spend_limit(bind)
    _name_stored_levels(bind)
    levels = _run(bind, CLEAR_SET, LOG_KEYS, LOG_CATEGORY)
    logger.info(
        "[prd293_w2_limit_keys] %d old limit row(s) deleted, %d limit row(s) put back, %d spend limit(s) kept, "
        "%d log level(s) put back",
        deleted, cleared, marked, levels,
    )


def downgrade() -> None:
    """No-op: the old rows are not put back (see the module docstring)."""
