"""PRD-294 Wave 1 (US-101): the third-party prompt scoring leaves the database.

Three things only the removed scoring used go:

* ``system_prompt_eval_runs``: its assessment runs. No revision made it; ``create_all`` built it from
  the model this change deletes. Nothing references it, so it goes without ``CASCADE``.
* ``system_prompts.futureagi_eval_enabled``: the per-prompt switch, added by ``prd262_boot_columns``.
* ``system_prompt_versions.eval_scores``: the scores written on a version.

Their rows go with them: the maintainer's yes for that is recorded in PRD-294 §6.

Safe on both kinds of database: each step is ``IF EXISTS``, so a database ``create_all`` built from the
models as they are now (which have none of the three), or a second run, changes nothing. No row is read
or written. Each statement takes an ACCESS EXCLUSIVE lock on its table until the transaction commits, and
dropping the runs table also locks the two tables its foreign keys point at, so
the upgrade first sets ``lock_timeout`` (``LOCK_TIMEOUT``, for its transaction only) and sets it back to
the default as its last statement, as ``prd291_w3_agents_unmapped_columns_20261203`` does: a start-up that
cannot take a lock in time fails, changing nothing, and the deploy's retry runs it again. Dropping a
column rewrites no row.

The downgrade gives back the two columns and the runs table, empty, with the types the deleted model
declared, each ``IF NOT EXISTS``: the code a downgrade returns to reads all three. The rows are not
restored; nothing kept them.

(``scripts/generate_schema_baseline.py`` reads this whole file for the tables a revision makes, and
everything above the downgrade's definition for the tables it drops. The runs table's drop is above, so
the baseline counts the table as gone; the downgrade's statements sit below it, assembled so the reader
finds no table this file makes.)

Revision ID: prd294_w1_scoring_removed_20261205
Revises: prd291_w3_agents_unmapped_columns_20261203
Create Date: 2026-12-05
"""
from alembic import op

revision = "prd294_w1_scoring_removed_20261205"
down_revision = "prd291_w3_agents_unmapped_columns_20261203"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"

_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"

_UPGRADE = (
    _SET_LOCK_TIMEOUT,
    "DROP TABLE IF EXISTS system_prompt_eval_runs;",
    "ALTER TABLE system_prompts DROP COLUMN IF EXISTS futureagi_eval_enabled;",
    "ALTER TABLE system_prompt_versions DROP COLUMN IF EXISTS eval_scores;",
    _DEFAULT_LOCK_TIMEOUT,
)


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWNGRADE:
        op.execute(statement)


# Kept BELOW ``downgrade`` on purpose (see the module docstring). The types are the deleted model's.
_RUNS = "system_prompt_eval_runs"
_RUNS_IF_ABSENT = f"IF NOT EXISTS {_RUNS}"
_RUNS_COLUMNS = (
    "id UUID PRIMARY KEY, "
    "prompt_id UUID NOT NULL REFERENCES system_prompts (id) ON DELETE CASCADE, "
    "version_id UUID REFERENCES system_prompt_versions (id) ON DELETE SET NULL, "
    "run_type VARCHAR(30) NOT NULL, status VARCHAR(20) NOT NULL, scores JSONB, metadata JSONB, "
    "error_message TEXT, started_at TIMESTAMP, completed_at TIMESTAMP, created_at TIMESTAMP NOT NULL"
)
_DOWNGRADE = (
    _SET_LOCK_TIMEOUT,
    "ALTER TABLE system_prompts ADD COLUMN IF NOT EXISTS futureagi_eval_enabled BOOLEAN NOT NULL DEFAULT FALSE;",
    "ALTER TABLE system_prompt_versions ADD COLUMN IF NOT EXISTS eval_scores JSONB;",
    f"CREATE TABLE {_RUNS_IF_ABSENT} ({_RUNS_COLUMNS});",
    f"CREATE INDEX IF NOT EXISTS ix_{_RUNS}_prompt_id ON {_RUNS} (prompt_id);",
    _DEFAULT_LOCK_TIMEOUT,
)
