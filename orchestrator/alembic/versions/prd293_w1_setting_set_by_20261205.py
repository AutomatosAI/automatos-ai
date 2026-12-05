"""PRD-293 Wave 1 (US-109): an install-wide setting records when a person last set it, and who.

A seeded row is written with its default as its value, so a row's value cannot say whether anybody set
it (PRD-293 §2.3, D10). So ``system_settings`` gains two nullable columns, as the model declares them:

* ``set_at`` (``TIMESTAMP WITH TIME ZONE``): when a person last saved the row, from a screen or through
  Auto's settings tool. A row is "set here" when it is not null.
* ``set_by`` (``INTEGER``): that person's ``users.id``. No foreign key: a caller with no person (the
  install's API key) saves with ``set_by`` empty.

Back-fill: a row whose ``value`` differs from its ``default_value`` was set by somebody, so its
``set_at`` takes its ``updated_at``; ``set_by`` stays empty (nobody recorded who). A row at its default,
a row with no default and a row with no value are left empty (``<>`` is not true when either side is
null). Only a row whose ``set_at`` is still empty is back-filled, so a second run changes nothing.

Locks: adding a nullable column with no default is a catalogue change, but its ``ACCESS EXCLUSIVE`` lock
on ``system_settings`` is held until the migration's transaction ends. The upgrade first sets
``lock_timeout`` (``LOCK_TIMEOUT``, for this transaction only) and, as its last statement, sets it back to
the default, so a later revision in the same start-up is not bound by it.

A database ``create_all`` built already holds both columns: ``ADD COLUMN IF NOT EXISTS`` keeps them. The
downgrade drops only the two columns this revision added, with ``IF EXISTS``.

Revision ID: prd293_w1_setting_set_by_20261205
Revises: prd293_w1_dead_settings_20261205
Create Date: 2026-12-05
"""
from alembic import op

revision = "prd293_w1_setting_set_by_20261205"
down_revision = "prd293_w1_dead_settings_20261205"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"

_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"

_ADD_SET_AT = "ALTER TABLE system_settings ADD COLUMN IF NOT EXISTS set_at TIMESTAMP WITH TIME ZONE;"
_ADD_SET_BY = "ALTER TABLE system_settings ADD COLUMN IF NOT EXISTS set_by INTEGER;"
_BACK_FILL = (
    "UPDATE system_settings SET set_at = updated_at "
    "WHERE set_at IS NULL AND value <> default_value;"
)
_DROP_SET_AT = "ALTER TABLE system_settings DROP COLUMN IF EXISTS set_at;"
_DROP_SET_BY = "ALTER TABLE system_settings DROP COLUMN IF EXISTS set_by;"

_UPGRADE = (_SET_LOCK_TIMEOUT, _ADD_SET_AT, _ADD_SET_BY, _BACK_FILL, _DEFAULT_LOCK_TIMEOUT)
_DOWNGRADE = (_DROP_SET_AT, _DROP_SET_BY)


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWNGRADE:
        op.execute(statement)
