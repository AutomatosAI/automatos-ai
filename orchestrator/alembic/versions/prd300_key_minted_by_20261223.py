"""Who made each server key (23 Dec 2026).

PRD-300 §5.4: a dashboard version a server key saves waits, where changes need approval, for a manager other than
the person answerable for it, the person who made the key. One new nullable column on ``sdk_api_keys``:

* ``minted_by_user_id`` (INTEGER, REFERENCES users ON DELETE SET NULL): the ``users.id`` of the person who made the
  key (``POST /api/api-keys``). A key made before this revision names nobody, and so does one whose person is gone:
  a version such a key saves can be refused or saved again, never approved.

``core/models/sdk_api_keys.py`` declares the same column. Create_all-first safe: ``ADD COLUMN IF NOT EXISTS``; no row
changes, it starts NULL. The downgrade drops it.

Revision ID: prd300_key_minted_by_20261223
Revises: prd300_credential_servers_20261223
Create Date: 2026-12-23
"""
from alembic import op

revision = "prd300_key_minted_by_20261223"
down_revision = "prd300_credential_servers_20261223"
branch_labels = None
depends_on = None

_COLUMN = ("ALTER TABLE sdk_api_keys ADD COLUMN IF NOT EXISTS minted_by_user_id INTEGER "
           "REFERENCES users(id) ON DELETE SET NULL;")


def upgrade() -> None:
    op.execute(_COLUMN)


def downgrade() -> None:
    op.execute("ALTER TABLE sdk_api_keys DROP COLUMN IF EXISTS minted_by_user_id;")
