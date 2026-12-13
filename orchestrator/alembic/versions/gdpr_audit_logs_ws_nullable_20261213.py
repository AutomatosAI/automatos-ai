"""Make ``audit_logs.workspace_id`` nullable with governance CHECK for post-erasure receipts.

Post-erasure governance records (``gdpr:erasure``) and NULL-workspace retention
sweep summaries (``audit:retention_sweep``) outlive hard-deleted workspaces.
Previously ``audit_logs.workspace_id`` was ``NOT NULL``, causing post-erasure
audit INSERTs to fail with a foreign-key violation and be silently dropped.

The FK stays ``ON DELETE CASCADE`` so direct ``DELETE FROM workspaces`` cleanly
cascades workspace-scoped rows without firing ``SET NULL`` into the ``CHECK``
constraint, while ``NULL``-workspace governance rows are untouched by CASCADE.
A ``CHECK`` constraint keeps every other audit writer fail-closed so unattributed
non-governance rows can never be inserted silently.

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


def upgrade() -> None:
    op.execute("ALTER TABLE audit_logs ALTER COLUMN workspace_id DROP NOT NULL;")
    op.execute(f"ALTER TABLE audit_logs DROP CONSTRAINT IF EXISTS {_CK_NAME};")
    op.execute(
        f"ALTER TABLE audit_logs ADD CONSTRAINT {_CK_NAME} "
        "CHECK (workspace_id IS NOT NULL OR action IN ('gdpr:erasure', 'audit:retention_sweep'));"
    )


def downgrade() -> None:
    op.execute(f"ALTER TABLE audit_logs DROP CONSTRAINT IF EXISTS {_CK_NAME};")
