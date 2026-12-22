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

One runner at a time. Compose and Railway run ``alembic upgrade heads`` from every container's
entrypoint, so two containers that start together could both run this revision; the second would take
the first's index, still being built, for an INVALID leftover, drop it and build again. So the check
and the build run under a session-level advisory lock on one fixed key (``INDEX_BUILD_LOCK_KEY``, a
single integer in the style of ``core/database/boot_lock.py`` and ``core/jobs/leadership.py``), taken
on the connection that builds and released in a ``finally``. A second runner waits, then finds a VALID
index: the check finds nothing and ``IF NOT EXISTS`` does nothing.

The wait polls ``pg_try_advisory_lock`` rather than blocking in ``pg_advisory_lock``: a session blocked
inside that ``SELECT`` holds a snapshot for as long as it waits, and ``CREATE INDEX CONCURRENTLY``
waits for every snapshot older than its own before it finishes, so the build would wait on the waiter
while the waiter waits on the build's lock (a deadlock; Postgres would cancel one of them, possibly
the build). Between two polls the waiter holds no snapshot.

The downgrade drops the index ``CONCURRENTLY`` in an ``autocommit_block``, under the same lock.

Revision ID: messages_chat_created_index_20261203
Revises: prd289_w1_rooms_20261202
Create Date: 2026-12-03
"""
import time
from contextlib import contextmanager

import sqlalchemy as sa
from alembic import op

revision = "messages_chat_created_index_20261203"
down_revision = "prd289_w1_rooms_20261202"
branch_labels = None
depends_on = None

INDEX = "ix_messages_chat_created"
DEFINITION = "ON messages (chat_id, created_at, id)"
INDEX_BUILD_LOCK_KEY = 2_026_120_301  # one fixed advisory-lock key: this revision's index build
LOCK_POLL_SECONDS = 1.0

_TRY_LOCK = f"SELECT pg_try_advisory_lock({INDEX_BUILD_LOCK_KEY});"
_UNLOCK = f"SELECT pg_advisory_unlock({INDEX_BUILD_LOCK_KEY});"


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
    with op.get_context().autocommit_block(), _one_runner_at_a_time():
        _concurrent_index(INDEX, DEFINITION)


def downgrade() -> None:
    with op.get_context().autocommit_block(), _one_runner_at_a_time():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {INDEX};")
