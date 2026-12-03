"""PRD-291 Wave 3 (US-304, D23): the three agent columns nothing maps leave the agents table.

``agents.priority_level``, ``agents.max_concurrent_tasks`` and ``agents.auto_start`` were made by the
first PostgreSQL revision (``208275450a15``), all nullable. The ``Agent`` model never mapped them, so no
code ever read or wrote a value in them, and a database ``create_all`` built never had them. The agents
API no longer answers them (D22), so the upgrade removes them.

Safe on both kinds of database: each column goes with ``DROP COLUMN IF EXISTS``, so a database that never
had them, or a second run, changes nothing. No row is read or written. Each ``ALTER TABLE`` takes an
ACCESS EXCLUSIVE lock on ``agents`` until the transaction commits, so the upgrade first sets
``lock_timeout`` (``LOCK_TIMEOUT``, for its transaction only) and sets it back to the default as its last
statement, as ``prd289_w4_room_mute_20261203`` does: a start-up that cannot take the lock in time fails,
changing nothing, and the deploy's retry runs it again. Dropping a column rewrites no row.

The downgrade adds the three back, nullable and with no default, as ``208275450a15`` made them. They held
no value any code read, so leaving them empty is the honest inverse.

(No statement is quoted in this text on purpose: ``scripts/generate_schema_baseline.py`` reads this whole
file for the tables a revision makes, and everything above the downgrade's definition as the upgrade, so
the downgrade's statements sit below it.)

Revision ID: prd291_w3_agents_unmapped_columns_20261203
Revises: prd290_w1_module_owner_20261203
Create Date: 2026-12-03
"""
from alembic import op

revision = "prd291_w3_agents_unmapped_columns_20261203"
down_revision = "prd290_w1_module_owner_20261203"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"

_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"

UNMAPPED_COLUMNS = ("priority_level", "max_concurrent_tasks", "auto_start")

_UPGRADE = (
    _SET_LOCK_TIMEOUT,
    *(f"ALTER TABLE agents DROP COLUMN IF EXISTS {column};" for column in UNMAPPED_COLUMNS),
    _DEFAULT_LOCK_TIMEOUT,
)


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWNGRADE:
        op.execute(statement)


# Kept BELOW ``downgrade`` on purpose (see the module docstring). The types are the first revision's.
_COLUMN_TYPES = (("priority_level", "VARCHAR(50)"), ("max_concurrent_tasks", "INTEGER"), ("auto_start", "BOOLEAN"))
_DOWNGRADE = (
    _SET_LOCK_TIMEOUT,
    *(f"ALTER TABLE agents ADD COLUMN IF NOT EXISTS {column} {kind};" for column, kind in _COLUMN_TYPES),
    _DEFAULT_LOCK_TIMEOUT,
)
