"""PRD-324 Wave 3 Stage 2: drop legacy ``UNIQUE(fingerprint, starts_at)`` on ``infrastructure_alerts``.

Post-rollout contract migration following Stage 1 (``prd324_w3_event_bridge_20261229``).
Once no legacy writers remain live, ``infrastructure_alerts`` relies exclusively on the two
partial unique indexes introduced in Stage 1:

* ``uq_infra_alerts_workspace_fp_starts`` on ``(workspace_id, fingerprint, starts_at) WHERE workspace_id IS NOT NULL``
* ``uq_infra_alerts_global_fp_starts`` on ``(fingerprint, starts_at) WHERE workspace_id IS NULL``

Upgrade bounds its lock wait (``SET LOCAL lock_timeout = '10s'``), ensures both partial unique
indexes exist and are valid (rebuilding any missing or invalid index via ``CONCURRENTLY``),
verifies them inside the transaction before dropping ``infrastructure_alerts_fingerprint_starts_at_key``
(both constraint and any standalone index of the same name), and restores ``lock_timeout`` to default.

Downgrade puts ``UNIQUE (fingerprint, starts_at)`` back only when no duplicate
``(fingerprint, starts_at)`` pairs exist (with ``starts_at IS NOT NULL``, matching PostgreSQL
``UNIQUE`` semantics). It never deletes or modifies rows.

Revision ID: prd324_w3_stage2_drop_legacy_alerts_unique_20261229
Revises: prd324_w3_event_bridge_20261229
Create Date: 2026-12-29
"""
from __future__ import annotations

from alembic import op
from sqlalchemy import text

revision = "prd324_w3_stage2_drop_legacy_alerts_unique_20261229"
down_revision = "prd324_w3_event_bridge_20261229"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"
_TABLE = "infrastructure_alerts"
_LEGACY_NAME = "infrastructure_alerts_fingerprint_starts_at_key"

_PARTIAL_INDEXES = (
    (
        "uq_infra_alerts_workspace_fp_starts",
        "CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS uq_infra_alerts_workspace_fp_starts "
        "ON infrastructure_alerts (workspace_id, fingerprint, starts_at) WHERE workspace_id IS NOT NULL",
    ),
    (
        "uq_infra_alerts_global_fp_starts",
        "CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS uq_infra_alerts_global_fp_starts "
        "ON infrastructure_alerts (fingerprint, starts_at) WHERE workspace_id IS NULL",
    ),
)

_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"
_LOCK = f"LOCK TABLE {_TABLE} IN ACCESS EXCLUSIVE MODE;"

# Server-side guards: no format placeholders, no percent signs, no colon-word sequences.
_VERIFY_PARTIAL_INDEXES = (
    "DO $$ DECLARE valid_count integer; BEGIN "
    "SELECT count(*) INTO valid_count FROM pg_index i "
    "JOIN pg_class c ON c.oid = i.indexrelid "
    f"WHERE i.indrelid = to_regclass('{_TABLE}') "
    "AND c.relname IN ('uq_infra_alerts_workspace_fp_starts', 'uq_infra_alerts_global_fp_starts') "
    "AND i.indisvalid AND i.indisunique; "
    "IF valid_count < 2 THEN RAISE EXCEPTION USING MESSAGE = "
    f"'Cannot upgrade to {revision}: expected 2 valid partial unique indexes on {_TABLE} "
    "(uq_infra_alerts_workspace_fp_starts and uq_infra_alerts_global_fp_starts), found ' "
    "|| valid_count || '. Nothing was changed.'; "
    "END IF; END $$;"
)

_DOWNGRADE_RESTORE_CONSTRAINT = (
    "DO $$ DECLARE dup_pairs bigint; dup_rows bigint; has_constraint boolean; BEGIN "
    "SELECT EXISTS (SELECT 1 FROM pg_constraint "
    f"WHERE conrelid = to_regclass('{_TABLE}') AND conname = '{_LEGACY_NAME}') "
    "INTO has_constraint; "
    "IF has_constraint THEN RETURN; END IF; "
    "SELECT count(*), coalesce(sum(held), 0) INTO dup_pairs, dup_rows FROM "
    f"(SELECT count(*) AS held FROM {_TABLE} "
    "WHERE starts_at IS NOT NULL GROUP BY fingerprint, starts_at HAVING count(*) > 1) AS shared; "
    "IF dup_pairs > 0 THEN RAISE EXCEPTION USING MESSAGE = "
    f"'Cannot downgrade {revision}: ' || dup_pairs || ' (fingerprint, starts_at) pair(s) are held by "
    f"more than one {_TABLE} row (' || dup_rows || ' rows in all), and the legacy "
    "UNIQUE(fingerprint, starts_at) constraint allows only one row per pair. Nothing was changed. "
    "Remove or reconcile the cross-workspace duplicate rows first, then run the downgrade again.'; "
    "END IF; "
    f"DROP INDEX IF EXISTS {_LEGACY_NAME}; "
    f"ALTER TABLE {_TABLE} ADD CONSTRAINT {_LEGACY_NAME} UNIQUE (fingerprint, starts_at); "
    "END $$;"
)


def _table_exists(conn) -> bool:
    return bool(conn.execute(text("SELECT to_regclass(:name) IS NOT NULL"), {"name": _TABLE}).scalar())


def _index_state(conn, index_name: str) -> str:
    """Return 'valid', 'invalid', or 'missing' for an index attached to ``infrastructure_alerts``."""
    row = conn.execute(
        text(
            "SELECT i.indisvalid, i.indisunique FROM pg_index i "
            "JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE i.indrelid = to_regclass(:tbl) AND c.relname = :idx"
        ),
        {"tbl": _TABLE, "idx": index_name},
    ).fetchone()
    if row is None:
        return "missing"
    return "valid" if (row[0] and row[1]) else "invalid"


def _ensure_partial_indexes(conn) -> None:
    """Build any missing or invalid partial unique index concurrently outside a transaction."""
    needed = [(name, ddl, state) for name, ddl in _PARTIAL_INDEXES if (state := _index_state(conn, name)) != "valid"]
    if not needed:
        return
    with op.get_context().autocommit_block():
        ac_conn = op.get_bind()
        for name, ddl, state in needed:
            if state == "invalid":
                ac_conn.execute(text(f"DROP INDEX CONCURRENTLY IF EXISTS {name}"))
            ac_conn.execute(text(ddl))


def upgrade() -> None:
    conn = op.get_bind()
    if not _table_exists(conn):
        return
    _ensure_partial_indexes(conn)
    op.execute(_SET_LOCK_TIMEOUT)
    op.execute(_LOCK)
    op.execute(_VERIFY_PARTIAL_INDEXES)
    op.execute(f"ALTER TABLE {_TABLE} DROP CONSTRAINT IF EXISTS {_LEGACY_NAME};")
    op.execute(f"DROP INDEX IF EXISTS {_LEGACY_NAME};")
    op.execute(_DEFAULT_LOCK_TIMEOUT)


def downgrade() -> None:
    conn = op.get_bind()
    if not _table_exists(conn):
        return
    op.execute(_SET_LOCK_TIMEOUT)
    op.execute(_LOCK)
    op.execute(_DOWNGRADE_RESTORE_CONSTRAINT)
    op.execute(_DEFAULT_LOCK_TIMEOUT)
