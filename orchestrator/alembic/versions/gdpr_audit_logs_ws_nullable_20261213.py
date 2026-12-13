"""Make ``audit_logs.workspace_id`` nullable with ``ON DELETE SET NULL`` for governance receipts.

Post-erasure governance records (``gdpr:erasure``) and NULL-workspace retention
sweep summaries (``audit:retention_sweep``) outlive hard-deleted workspaces.
Previously ``audit_logs.workspace_id`` was ``NOT NULL`` with ``ON DELETE CASCADE``,
causing the post-erasure audit INSERT to fail with a foreign-key violation and
be silently dropped.

A ``CHECK`` constraint keeps every other audit writer fail-closed so unattributed
non-governance rows can never be inserted silently.

Downgrade note: ``downgrade()`` restores ``ON DELETE CASCADE`` and drops the
``CHECK`` constraint, leaving ``workspace_id`` nullable so a rollback does not
fail if post-erasure ``NULL``-workspace rows already exist.

Idempotent across replays.
"""

from alembic import op


revision = "gdpr_audit_logs_ws_nullable_20261213"
down_revision = "prd301_studio_look_20261212"
branch_labels = None
depends_on = None

_FK_NAME = "audit_logs_workspace_id_fkey"
_CK_NAME = "ck_audit_logs_workspace_or_governance"


def upgrade() -> None:
    op.execute("ALTER TABLE audit_logs ALTER COLUMN workspace_id DROP NOT NULL;")
    op.execute(f"ALTER TABLE audit_logs DROP CONSTRAINT IF EXISTS {_FK_NAME};")
    op.execute(
        f"ALTER TABLE audit_logs ADD CONSTRAINT {_FK_NAME} "
        "FOREIGN KEY (workspace_id) REFERENCES workspaces (id) ON DELETE SET NULL;"
    )
    op.execute(f"ALTER TABLE audit_logs DROP CONSTRAINT IF EXISTS {_CK_NAME};")
    op.execute(
        f"ALTER TABLE audit_logs ADD CONSTRAINT {_CK_NAME} "
        "CHECK (workspace_id IS NOT NULL OR action IN ('gdpr:erasure', 'audit:retention_sweep'));"
    )


def downgrade() -> None:
    op.execute(f"ALTER TABLE audit_logs DROP CONSTRAINT IF EXISTS {_CK_NAME};")
    op.execute(f"ALTER TABLE audit_logs DROP CONSTRAINT IF EXISTS {_FK_NAME};")
    op.execute(
        f"ALTER TABLE audit_logs ADD CONSTRAINT {_FK_NAME} "
        "FOREIGN KEY (workspace_id) REFERENCES workspaces (id) ON DELETE CASCADE;"
    )
