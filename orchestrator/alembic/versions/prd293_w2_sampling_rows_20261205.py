"""PRD-293 US-117 (D18): the six top P and penalty rows of the two model tiers leave system_settings.

``orchestrator_llm`` and ``system_llm`` each held ``top_p``, ``frequency_penalty`` and ``presence_penalty``.
No request read them: a tier's config is built from its provider, model, temperature and output budget
(``core/llm/manager.py`` ``_load_config_from_settings``, ``AgentFactory._tier_llm_config``), so every
call already went out with the provider's own defaults for the three. The seed
(``core/seeds/llm_tier_settings.py``) no longer defines them and the Models screen no longer draws them.

Each row goes with ``DELETE FROM system_settings WHERE category = :category AND key = :key``, bound
parameters, one pair at a time. A row that is already absent (a database ``create_all`` built and never
seeded, a second run) matches nothing, so the upgrade is safe to run again. No other row, column or table
is touched: an agent's own values, kept in its ``model_config``, stay as they are.

The downgrade does nothing, as for the thinking revision beside it and the US-101 revision before it: the
seed no longer defines the rows and nothing reads them, so putting them back would bring back fields that
change nothing.

Revision ID: prd293_w2_sampling_rows_20261205
Revises: prd293_w2_thinking_off_20261205
Create Date: 2026-12-05
"""
from __future__ import annotations

import logging

import sqlalchemy as sa
from alembic import op

revision = "prd293_w2_sampling_rows_20261205"
down_revision = "prd293_w2_thinking_off_20261205"
branch_labels = None
depends_on = None

logger = logging.getLogger("alembic.runtime.migration")

TAG = "[prd293_w2_sampling_rows]"
TABLE = "system_settings"
DELETE_ONE = "DELETE FROM system_settings WHERE category = :category AND key = :key"

REMOVED_SETTINGS = (
    ("orchestrator_llm", "top_p"),
    ("orchestrator_llm", "frequency_penalty"),
    ("orchestrator_llm", "presence_penalty"),
    ("system_llm", "top_p"),
    ("system_llm", "frequency_penalty"),
    ("system_llm", "presence_penalty"),
)


def upgrade() -> None:
    bind = op.get_bind()
    if not sa.inspect(bind).has_table(TABLE):
        logger.info("%s no %s table: nothing to delete", TAG, TABLE)
        return
    statement = sa.text(DELETE_ONE)
    deleted = 0
    for category, key in REMOVED_SETTINGS:
        deleted += bind.execute(statement, {"category": category, "key": key}).rowcount or 0
    logger.info("%s %d top P and penalty row(s) deleted", TAG, deleted)


def downgrade() -> None:
    """No-op: the rows are not put back (see the module docstring)."""
