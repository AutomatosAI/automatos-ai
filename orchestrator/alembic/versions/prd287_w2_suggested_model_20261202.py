"""One suggested model for each provider (2 Dec 2026).

PRD-287, models in one place, Wave 2, US-205 (R12). The wave's suggested-model migration:

* ``llm_models`` gains ``is_suggested`` (``BOOLEAN``, not null, false by default): the row is its serving
  provider's suggested model, the one Automatos names in each release and a system admin can change.
* ``uq_llm_models_one_suggested_per_provider``, a partial unique index on ``serving_provider`` over the rows
  with ``is_suggested``: at most one suggested model for each serving provider, whatever writes the row.

A new column, not ``is_default`` renamed (the PRD's first plan): the entrypoint migrates a new release's
database while the release before it still serves, and that release's model reads select ``is_default``;
and the new-workspace seeding still reads ``is_default`` until Wave 3 deletes it. ``is_default`` is left as
it is.

No row is written: every row starts not suggested, and the release's seed (``core/seeds/
seed_suggested_models.py``) and an install lock's catalogue sync mark one for each provider they name.

Locks: adding a column with a constant default is a catalogue change on Postgres 11 and later, but its
``ACCESS EXCLUSIVE`` lock on ``llm_models`` is held until the migration's transaction ends, so reads and
writes of the table both wait through the index build that follows. That build reads a table of a few
thousand rows at most, and with every row false at that point the index starts empty. The upgrade first sets ``lock_timeout`` (``LOCK_TIMEOUT``, for this transaction
only) and, as its last statement, sets it back to the default, so a later revision in the same start-up is
not bound by it.

A database ``create_all`` built already holds both: ``ADD COLUMN IF NOT EXISTS`` and ``CREATE UNIQUE INDEX
IF NOT EXISTS`` keep them, and a second run changes nothing. The downgrade drops only the index and the
column this revision added, with ``IF EXISTS``.

Revision ID: prd287_w2_suggested_model_20261202
Revises: prd288_w1_module_host_20261202
Create Date: 2026-12-02
"""
from alembic import op

revision = "prd287_w2_suggested_model_20261202"
down_revision = "prd288_w1_module_host_20261202"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"
INDEX = "uq_llm_models_one_suggested_per_provider"

_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"

_ADD_COLUMN = "ALTER TABLE llm_models ADD COLUMN IF NOT EXISTS is_suggested BOOLEAN NOT NULL DEFAULT false;"
_ADD_INDEX = f"CREATE UNIQUE INDEX IF NOT EXISTS {INDEX} ON llm_models (serving_provider) WHERE is_suggested;"
_DROP_INDEX = f"DROP INDEX IF EXISTS {INDEX};"
_DROP_COLUMN = "ALTER TABLE llm_models DROP COLUMN IF EXISTS is_suggested;"

_UPGRADE = (_SET_LOCK_TIMEOUT, _ADD_COLUMN, _ADD_INDEX, _DEFAULT_LOCK_TIMEOUT)
_DOWNGRADE = (_DROP_INDEX, _DROP_COLUMN)


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWNGRADE:
        op.execute(statement)
