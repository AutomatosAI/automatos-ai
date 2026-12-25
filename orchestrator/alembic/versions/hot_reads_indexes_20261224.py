"""Indexes for frequent reads that had none (24 Dec 2026).

Each of these reads went through its whole table, and so got slower with every row kept:

* ``ix_board_tasks_live``: the board's dispatch tick, in every API process, looks for tickets that are assigned,
  in progress or blocked, in every workspace at once. The indexes on ``status`` begin with the workspace or the
  agent. Finished tickets are most of the table and are left out.
* ``ix_board_tasks_sla_due``: the same tick looks for unfinished tickets past their deadline that nobody was told
  about yet.
* ``ix_orchestration_runs_state``: the Mission coordinator's tick looks for runs by state, and reads the newest
  completed ones first.
* ``ix_llm_usage_execution``: what one ticket, Mission or test run cost is summed by ``execution_id`` alone.
* ``ix_heartbeat_results_primitive``: the health tile reads the latest check of each part of the product.

The planner uses a partial index only when the query's own words prove the index's condition, so each condition
below is written as the queries write it (``services/board_dispatcher.py``, ``api/analytics_real.py``).

The models declare the same indexes, so a database ``create_all`` built has them already and ``IF NOT EXISTS`` makes
this a no-op there. ``heartbeat_results`` has no model: this revision is the only place its index comes from. That is
why the statements go to the connection and not through ``op.execute``: the fresh-install build
(``scripts/generate_schema_baseline.py``) wraps ``op.execute`` in a savepoint, which Postgres refuses outside a
transaction, and would pass over the index.

Nothing runs in the upgrade's transaction. The indexes are built ``CONCURRENTLY``, so reads and writes go on
meanwhile. A build that failed part-way leaves an INVALID index of its name, which ``IF NOT EXISTS`` would keep, so
it is dropped first. Every container runs the upgrade when it starts, so the work is done under an advisory lock: a
second runner would otherwise take an index still being built for a failed one. It polls for the lock instead of
blocking on it, because a session blocked inside a ``SELECT`` holds a snapshot the concurrent build waits for.

No column, constraint or row changes. The downgrade drops the indexes.

Revision ID: hot_reads_indexes_20261224
Revises: prd317_prompt_version_aim_20261223
Create Date: 2026-12-24
"""
import time
from contextlib import contextmanager

import sqlalchemy as sa
from alembic import op

revision = "hot_reads_indexes_20261224"
down_revision = "prd317_prompt_version_aim_20261223"
branch_labels = None
depends_on = None

INDEXES = (
    ("ix_board_tasks_live",
     "ON board_tasks (status, lease_until) WHERE status IN ('assigned', 'in_progress', 'blocked')"),
    ("ix_board_tasks_sla_due",
     "ON board_tasks (sla_deadline) "
     "WHERE sla_deadline IS NOT NULL AND sla_breach_notified = false AND status NOT IN ('done', 'failed')"),
    ("ix_orchestration_runs_state", "ON orchestration_runs (state, created_at DESC)"),
    ("ix_llm_usage_execution", "ON llm_usage (execution_id) WHERE execution_id IS NOT NULL"),
    ("ix_heartbeat_results_primitive",
     "ON heartbeat_results (workspace_id, (findings->0->>'primitive'), created_at DESC) "
     "WHERE findings->0->>'finding_type' = 'primitive_check'"),
)
INDEX_BUILD_LOCK_KEY = 2_026_122_401  # one fixed advisory-lock key: this revision's index builds
LOCK_POLL_SECONDS = 1.0

_TRY_LOCK = f"SELECT pg_try_advisory_lock({INDEX_BUILD_LOCK_KEY});"
_UNLOCK = f"SELECT pg_advisory_unlock({INDEX_BUILD_LOCK_KEY});"
_INVALID = ("SELECT 1 FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE c.relname = :name AND NOT i.indisvalid")


def _send(statement: str) -> None:
    op.get_bind().execute(sa.text(statement))


@contextmanager
def _one_runner_at_a_time():
    """Hold the advisory lock on the building connection; wait for it by polling, release it always."""
    bind = op.get_bind()
    while not bind.execute(sa.text(_TRY_LOCK)).scalar():
        time.sleep(LOCK_POLL_SECONDS)
    try:
        yield
    finally:
        bind.execute(sa.text(_UNLOCK))


def _build(name: str, definition: str) -> None:
    """Build ``name`` without blocking writes, after dropping what a failed build of it left behind."""
    if op.get_bind().execute(sa.text(_INVALID), {"name": name}).first():
        _send(f"DROP INDEX CONCURRENTLY IF EXISTS {name};")
    _send(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {name} {definition};")


def upgrade() -> None:
    with op.get_context().autocommit_block(), _one_runner_at_a_time():
        for name, definition in INDEXES:
            _build(name, definition)


def downgrade() -> None:
    with op.get_context().autocommit_block(), _one_runner_at_a_time():
        for name, _definition in reversed(INDEXES):
            _send(f"DROP INDEX CONCURRENTLY IF EXISTS {name};")
