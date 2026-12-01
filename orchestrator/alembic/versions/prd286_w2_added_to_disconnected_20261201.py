"""A workspace app that is not connected is ``disconnected``; ``added`` is retired (1 Dec 2026).

PRD-286, connected means connected, Wave 2 (R2, R5). The ONE migration of the wave:

* ``composio_connections.status = 'added'`` ("in the workspace, not connected", written before this
  wave by the Marketplace's add-to-workspace, an install's cascade, a sign-in that ended and a
  Disconnect) becomes ``disconnected``. Nothing writes ``added`` any more: whether an app needs
  connecting is worked out from the agents that use it (``core/composio/workspace_apps.py``), never
  stored. Before this wave only a cloud documents disconnect (``api/cloud_documents.py``) wrote
  ``disconnected``; now an ended sign-in and a Disconnect write it too, and every reader treats it
  as "not connected".

No row is deleted and no column, constraint or index changes. ``status`` is a plain ``VARCHAR(50)``
with no check, so a database ``create_all`` built needs nothing else. Running it twice changes
nothing: the second run finds no ``added`` row.

Locks: one ``UPDATE`` of the rows it changes (row locks only), in the upgrade's one transaction.

The downgrade turns ``disconnected`` back into ``added``. The two cannot be told apart after the
upgrade, so a row that was ``disconnected`` before it (a cloud documents disconnect) comes back
``added`` too; the code of the revision before reads both as "not connected", so no app reads as
connected that was not.

Revision ID: prd286_w2_added_to_disconnected_20261201
Revises: prd277_w6b_phone_sign_in_20261121
Create Date: 2026-12-01
"""
from alembic import op

revision = "prd286_w2_added_to_disconnected_20261201"
down_revision = "prd277_w6b_phone_sign_in_20261121"
branch_labels = None
depends_on = None

_UPGRADE = (
    "UPDATE composio_connections SET status = 'disconnected' WHERE status = 'added';",
)
_DOWNGRADE = (
    "UPDATE composio_connections SET status = 'added' WHERE status = 'disconnected';",
)


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWNGRADE:
        op.execute(statement)
