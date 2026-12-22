"""PRD-313 US-204: each audit row, and each receipt, is signed as it is written.

* ``audit_logs`` gets an event id, a salt and a digest for each of the two parts that can point to a person, the
  signature with the name of its key, and the mark an erasure leaves on a part it empties. All are empty in a row
  that is there already: it is not signed.
* An erasure may empty the salts and write the marks, so the guard is told about those four columns.
* ``audit_receipts`` gets a signature and the name of its key.

No row is rewritten. Safe to run again, and on a database that ``create_all`` made. ``downgrade`` drops the columns.
"""
import sqlalchemy as sa
from alembic import op

revision = "prd313_w2_audit_signed_rows_20261222"
down_revision = "prd313_w2_audit_guard_20261222"
branch_labels = None
depends_on = None

_ROW = {
    "event_id": "UUID", "actor_salt": "VARCHAR(64)", "actor_digest": "VARCHAR(64)", "content_salt": "VARCHAR(64)",
    "content_digest": "VARCHAR(64)", "key_id": "VARCHAR(16)", "signature": "VARCHAR(64)", "actor_mark": "VARCHAR(100)",
    "content_mark": "VARCHAR(100)",
}
_RECEIPT = {"key_id": "VARCHAR(16)", "signature": "VARCHAR(64)"}
_ERASABLE_BEFORE = ("user_id", "ip_address", "user_agent", "actor_erased", "resource_id", "resource_name", "details", "content_erased")
_ERASABLE = ("user_id", "ip_address", "user_agent", "actor_erased", "actor_salt", "actor_mark",
             "resource_id", "resource_name", "details", "content_erased", "content_salt", "content_mark")
_INDEX = "ux_audit_logs_event"


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")
    for table, columns in (("audit_logs", _ROW), ("audit_receipts", _RECEIPT)):
        for name, kind in columns.items():
            op.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {name} {kind}")
    _erasure_may_change(_ERASABLE)
    op.execute("SET LOCAL lock_timeout TO DEFAULT")
    _one_row_for_each_event()


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")
    _erasure_may_change(_ERASABLE_BEFORE)
    op.execute(f"DROP INDEX IF EXISTS {_INDEX}")
    for table, columns in (("audit_logs", _ROW), ("audit_receipts", _RECEIPT)):
        for name in columns:
            op.execute(f"ALTER TABLE {table} DROP COLUMN IF EXISTS {name}")
    op.execute("SET LOCAL lock_timeout TO DEFAULT")


def _erasure_may_change(columns: tuple) -> None:
    said = ", ".join(f"'{column}'" for column in columns)
    op.execute("DROP TRIGGER IF EXISTS audit_logs_written_once ON audit_logs")
    op.execute("CREATE TRIGGER audit_logs_written_once BEFORE UPDATE OR DELETE ON audit_logs "
               f"FOR EACH ROW EXECUTE FUNCTION audit_rows_are_written_once({said})")


def _one_row_for_each_event() -> None:
    """A copy of a signed row has a good signature, so the event id is unique. Built without locking the table;
    one whose build was cut short is there and not valid, so it is dropped first."""
    with op.get_context().autocommit_block():
        invalid = op.get_bind().execute(sa.text(
            "SELECT 1 FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE c.relname = :name AND NOT i.indisvalid"), {"name": _INDEX}).first()
        if invalid:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {_INDEX}")
        op.execute(f"CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS {_INDEX} ON audit_logs (event_id) WHERE event_id IS NOT NULL")
