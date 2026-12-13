"""Make ``audit_logs.workspace_id`` nullable with ``ON DELETE SET NULL``.

Post-erasure governance records (such as ``gdpr:erasure``) are written after
``workspaces`` has been hard-deleted. Previously ``audit_logs.workspace_id``
was ``NOT NULL`` with ``ON DELETE CASCADE``, causing the post-erasure audit
INSERT to fail with a foreign-key violation and be silently dropped.

Making ``workspace_id`` nullable and changing the FK action to ``SET NULL``
allows post-erasure governance receipts to persist with ``workspace_id=NULL``
while ``resource_id`` and ``details`` retain the erased workspace UUID.
Normal workspace audit rows continue to be deleted by ``workspace_purge``
before the workspace row is removed.

Idempotent across replays.
"""

from alembic import op


revision = "gdpr_audit_logs_ws_nullable_20261213"
down_revision = "prd301_studio_look_20261212"
branch_labels = None
depends_on = None

_FK_NAME = "audit_logs_workspace_id_fkey"


def upgrade() -> None:
    op.execute("ALTER TABLE audit_logs ALTER COLUMN workspace_id DROP NOT NULL;")
    op.execute(f"ALTER TABLE audit_logs DROP CONSTRAINT IF EXISTS {_FK_NAME};")
    op.execute(
        f"ALTER TABLE audit_logs ADD CONSTRAINT {_FK_NAME} "
        "FOREIGN KEY (workspace_id) REFERENCES workspaces (id) ON DELETE SET NULL NOT VALID;"
    )
    op.execute(f"ALTER TABLE audit_logs VALIDATE CONSTRAINT {_FK_NAME};")


def downgrade() -> None:
    op.execute(f"ALTER TABLE audit_logs DROP CONSTRAINT IF EXISTS {_FK_NAME};")
    op.execute(
        f"ALTER TABLE audit_logs ADD CONSTRAINT {_FK_NAME} "
        "FOREIGN KEY (workspace_id) REFERENCES workspaces (id) ON DELETE CASCADE NOT VALID;"
    )
    op.execute(f"ALTER TABLE audit_logs VALIDATE CONSTRAINT {_FK_NAME};")
