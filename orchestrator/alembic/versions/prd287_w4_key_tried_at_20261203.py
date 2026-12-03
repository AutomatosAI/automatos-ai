"""When a key was last tried by a check (3 Dec 2026).

PRD-287, models in one place, Wave 4, US-410 (D30). The daily check of workspaces' keys takes the keys
checked longest ago first, but a check that concludes nothing (the provider unreachable, or past its
deadline) wrote nothing, so the same keys came first again every day and the keys behind them were never
reached. So:

* ``user_api_keys`` gains ``check_tried_at`` (``TIMESTAMP WITHOUT TIME ZONE``, naive UTC as ``checked_at``,
  nullable): when a check last tried the key, whatever it concluded. The daily run orders by it, the
  longest untried first. ``checked_at`` keeps its meaning: when a check last concluded something.

No row is written: every key starts never tried, so the first run after this one takes the keys in the
order it took them before.

Locks: adding a nullable column with no default is a catalogue change, but its ``ACCESS EXCLUSIVE`` lock
on ``user_api_keys`` is held until the migration's transaction ends. The upgrade first sets
``lock_timeout`` (``LOCK_TIMEOUT``, for this transaction only) and, as its last statement, sets it back to
the default, so a later revision in the same start-up is not bound by it.

A database ``create_all`` built already holds the column: ``ADD COLUMN IF NOT EXISTS`` keeps it, and a
second run changes nothing. The downgrade drops only the column this revision added, with ``IF EXISTS``.

Revision ID: prd287_w4_key_tried_at_20261203
Revises: messages_chat_created_index_20261203
Create Date: 2026-12-03
"""
from alembic import op

revision = "prd287_w4_key_tried_at_20261203"
down_revision = "messages_chat_created_index_20261203"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"

_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"

_ADD_COLUMN = "ALTER TABLE user_api_keys ADD COLUMN IF NOT EXISTS check_tried_at TIMESTAMP WITHOUT TIME ZONE;"
_DROP_COLUMN = "ALTER TABLE user_api_keys DROP COLUMN IF EXISTS check_tried_at;"

_UPGRADE = (_SET_LOCK_TIMEOUT, _ADD_COLUMN, _DEFAULT_LOCK_TIMEOUT)
_DOWNGRADE = (_DROP_COLUMN,)


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWNGRADE:
        op.execute(statement)
