"""Make ``audit_logs.workspace_id`` nullable with governance CHECK for post-erasure receipts.

Post-erasure governance records (``gdpr:erasure``) and NULL-workspace retention
sweep summaries (``audit:retention_sweep``) outlive hard-deleted workspaces.
Previously ``audit_logs.workspace_id`` was ``NOT NULL``, causing post-erasure
audit INSERTs to fail with a foreign-key violation and be silently dropped.

Zero-downtime rollout:
- Inside the transaction (bounded by ``SET LOCAL lock_timeout = '10s'``): drop
  ``NOT NULL`` and add ``ck_audit_logs_workspace_or_governance`` ``NOT VALID``
  (metadata-only lock, immediately enforced on all new writes).
- Outside the transaction (``autocommit_block``): ``VALIDATE CONSTRAINT`` runs
  under ``SHARE UPDATE EXCLUSIVE`` so concurrent reads/writes proceed unblocked.

The FK stays ``ON DELETE CASCADE`` so direct ``DELETE FROM workspaces`` cleanly
cascades workspace-scoped rows without firing ``SET NULL`` into the ``CHECK``
constraint, while ``NULL``-workspace governance rows are untouched by CASCADE.

Downgrade note: ``downgrade()`` drops the ``CHECK`` constraint and leaves
``workspace_id`` nullable so a rollback does not fail if post-erasure
``NULL``-workspace rows already exist.

Idempotent across replays.
"""

from alembic import op


revision = "gdpr_audit_logs_ws_nullable_20261213"
down_revision = "prd301_studio_look_20261212"
branch_labels = None
depends_on = None

_CK_NAME = "ck_audit_logs_workspace_or_governance"
_SET_LOCK_TIMEOUT = "SET LOCAL lock_timeout = '10s';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"
_RULE_EXISTS = (
    "SELECT 1 FROM pg_constraint "
    f"WHERE conrelid = to_regclass('audit_logs') AND conname = '{_CK_NAME}'"
)


def upgrade() -> None:
    op.execute(_SET_LOCK_TIMEOUT)
    op.execute("ALTER TABLE audit_logs ALTER COLUMN workspace_id DROP NOT NULL;")
    op.execute(
        "DO $$ BEGIN "
        f"IF NOT EXISTS ({_RULE_EXISTS}) THEN "
        f"ALTER TABLE audit_logs ADD CONSTRAINT {_CK_NAME} "
        "CHECK (workspace_id IS NOT NULL OR action IN ('gdpr:erasure', 'audit:retention_sweep')) "
        "NOT VALID; "
        "END IF; END $$;"
    )
    op.execute(_DEFAULT_LOCK_TIMEOUT)
    with op.get_context().autocommit_block():
        op.execute(
            "DO $$ BEGIN "
            f"IF EXISTS ({_RULE_EXISTS} AND NOT convalidated) THEN "
            f"ALTER TABLE audit_logs VALIDATE CONSTRAINT {_CK_NAME}; "
            "END IF; END $$;"
        )


def downgrade() -> None:
    op.execute(_SET_LOCK_TIMEOUT)
    op.execute(f"ALTER TABLE audit_logs DROP CONSTRAINT IF EXISTS {_CK_NAME};")
    op.execute(_DEFAULT_LOCK_TIMEOUT)
