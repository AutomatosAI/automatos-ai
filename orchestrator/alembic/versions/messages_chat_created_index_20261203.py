"""A chat's messages, read by an index (3 Dec 2026).

``messages`` had no index on ``chat_id``: ``create_all`` made the table, the model declared none and no
revision added one, so every read of a chat's messages (a personal chat's, and a room's) scanned the
whole table. This revision adds ``ix_messages_chat_created`` on ``messages (chat_id, created_at, id)``:
a chat's messages, in the order they were written, with ``id`` breaking a tie of ``created_at``.

``core/models/core.py`` declares the same index (name, columns, order), so a database ``create_all``
built has it already: ``IF NOT EXISTS`` makes the upgrade a no-op there, and on a second run.

Locks. Nothing runs in the upgrade's transaction. The index is built ``CONCURRENTLY`` in an
``autocommit_block`` (SHARE UPDATE EXCLUSIVE on ``messages``: reads and writes go on while it builds).
A concurrent build that failed part-way leaves an INVALID index of its name, which ``IF NOT EXISTS``
would keep for good, so an invalid one is dropped first (as ``prd289_w1_rooms_20261202`` and
``prd265_credit_ledger`` do). No column, constraint or row is added or changed.

The downgrade drops the index ``CONCURRENTLY``, in an ``autocommit_block`` too.

Revision ID: messages_chat_created_index_20261203
Revises: prd289_w1_rooms_20261202
Create Date: 2026-12-03
"""
import sqlalchemy as sa
from alembic import op

revision = "messages_chat_created_index_20261203"
down_revision = "prd289_w1_rooms_20261202"
branch_labels = None
depends_on = None

INDEX = "ix_messages_chat_created"
DEFINITION = "ON messages (chat_id, created_at, id)"


def _concurrent_index(name: str, definition: str) -> None:
    """Build ``name`` CONCURRENTLY; an INVALID leftover of a failed build is dropped first, because
    IF NOT EXISTS would keep it for good (as ``prd265_credit_ledger`` does)."""
    invalid = op.get_bind().execute(sa.text(
        "SELECT 1 FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
        "WHERE c.relname = :name AND NOT i.indisvalid"), {"name": name}).first()
    if invalid:
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name};")
    op.execute(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {name} {definition};")


def upgrade() -> None:
    with op.get_context().autocommit_block():
        _concurrent_index(INDEX, DEFINITION)


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {INDEX};")
