"""PRD-313 US-203: PostgreSQL refuses to change an audit row.

A trigger on ``audit_logs`` and ``audit_receipts`` refuses UPDATE, DELETE and TRUNCATE. An erasure and the retention
job name themselves for their own transaction (``core/workspaces/audit_maintenance.py``) and are let through, each for
its own work. ``core/workspaces/audit_guard.py`` holds the same statements for a table that ``create_all`` makes.

Needs the paths of ``prd313_w2_audit_erasure_20261222``: code older than that deletes audit rows without saying so,
and is refused. Safe to run again. ``downgrade`` takes the triggers away and changes no row.
"""
from alembic import op

revision = "prd313_w2_audit_guard_20261222"
down_revision = "prd313_w2_audit_erasure_20261222"
branch_labels = None
depends_on = None

_FUNCTION = "audit_rows_are_written_once"
_ERASABLE = {
    "audit_logs": ("user_id", "ip_address", "user_agent", "actor_erased",
                   "resource_id", "resource_name", "details", "content_erased"),
    "audit_receipts": (),
}
_REFUSE = """
CREATE OR REPLACE FUNCTION audit_rows_are_written_once() RETURNS trigger LANGUAGE plpgsql AS $guard$
DECLARE
    purpose text := coalesce(current_setting('automatos.audit_maintenance', true), '');
BEGIN
    IF TG_OP = 'DELETE' AND purpose IN ('erasure', 'retention') THEN
        RETURN OLD;
    END IF;
    IF TG_OP = 'UPDATE' AND purpose = 'erasure' AND to_jsonb(NEW) - TG_ARGV = to_jsonb(OLD) - TG_ARGV THEN
        RETURN NEW;
    END IF;
    RAISE EXCEPTION '% on % refused: an audit row is written once', TG_OP, TG_TABLE_NAME
        USING ERRCODE = 'restrict_violation',
              HINT = 'Only services/audit_erasure.py and services/audit_retention.py may, each for its own purpose.';
END
$guard$
"""


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute(_REFUSE)
    for table, erasable in _ERASABLE.items():
        may_empty = ", ".join(f"'{column}'" for column in erasable)
        _drop_triggers(table)
        op.execute(f"CREATE TRIGGER {table}_written_once BEFORE UPDATE OR DELETE ON {table} "
                   f"FOR EACH ROW EXECUTE FUNCTION {_FUNCTION}({may_empty})")
        op.execute(f"CREATE TRIGGER {table}_not_truncated BEFORE TRUNCATE ON {table} "
                   f"FOR EACH STATEMENT EXECUTE FUNCTION {_FUNCTION}()")
    op.execute("SET LOCAL lock_timeout TO DEFAULT")


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")
    for table in _ERASABLE:
        _drop_triggers(table)
    op.execute(f"DROP FUNCTION IF EXISTS {_FUNCTION}()")
    op.execute("SET LOCAL lock_timeout TO DEFAULT")


def _drop_triggers(table: str) -> None:
    for name in ("written_once", "not_truncated"):
        op.execute(f"DROP TRIGGER IF EXISTS {table}_{name} ON {table}")
