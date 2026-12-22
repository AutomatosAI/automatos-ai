"""PRD-313 US-201 and US-203 to US-205 — their migrations, on PostgreSQL, inside a transaction that is rolled back."""
from __future__ import annotations

import importlib.util
from contextlib import nullcontext
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import text

from core.database.database import engine

VERSIONS = Path(__file__).resolve().parents[1] / "alembic" / "versions"


class InATransaction(Operations):
    """An index is built without a lock, which cannot be done inside a transaction: here, the plain way."""

    def execute(self, statement, *args, **kwargs):
        plain = statement.replace(" CONCURRENTLY", "") if isinstance(statement, str) else statement
        return super().execute(plain, *args, **kwargs)


def _load(name, conn):
    spec = importlib.util.spec_from_file_location(name, VERSIONS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    context = MigrationContext.configure(conn)
    context.autocommit_block = nullcontext
    module.op = InATransaction(context)
    return module


@pytest.fixture
def steps():
    """A connection to be rolled back, and this wave's migrations, oldest first."""
    with engine.connect() as conn:
        transaction = conn.begin()
        conn.execute(text("DROP INDEX ix_audit_logs_resource"))  # the next wave's
        yield conn, [_load(f"prd313_w2_audit_{name}_20261222", conn) for name in ("erasure", "guard", "signed_rows", "seals")]
        transaction.rollback()


def _shape(conn):
    inspector = sa.inspect(conn)
    columns = {column["name"]: str(column["type"]) for column in inspector.get_columns("audit_logs")}
    others = {table: inspector.has_table(table) and {
        column["name"]: (str(column["type"]), column["nullable"]) for column in inspector.get_columns(table)}
        for table in ("audit_receipts", "audit_seals", "audit_seal_rows")}
    indexes = set(conn.execute(text("SELECT indexdef FROM pg_indexes WHERE tablename LIKE 'audit\\_%'")).scalars())
    return columns, len(inspector.get_foreign_keys("audit_logs")), others, indexes


def test_down_and_up_again_gives_what_the_models_declare(steps):
    conn, (migration, guard, signed, seals) = steps
    declared = _shape(conn)
    assert declared[1] == 0
    migration.upgrade()
    signed.upgrade()
    seals.upgrade()
    assert _shape(conn) == declared  # over what create_all built, they change nothing
    conn.execute(text("INSERT INTO audit_logs (workspace_id, user_id, action) VALUES (gen_random_uuid(), NULL, 'agent:created')"))
    conn.execute(text("INSERT INTO audit_logs (workspace_id, user_id, action) VALUES (NULL, 2000000000, 'gdpr:erasure')"))
    seals.downgrade()
    signed.downgrade()
    guard.downgrade()
    migration.downgrade()
    columns, foreign_keys, others, indexes = _shape(conn)
    assert foreign_keys == 2 and not any(others.values()) and "actor_erased" not in columns
    assert any("ix_audit_logs_user" in each for each in declared[3]) and not any("ix_audit_logs_user" in each for each in indexes)
    assert conn.execute(text("SELECT count(*) FROM audit_logs WHERE user_id = 2000000000")).scalar() == 0
    for step in (migration, guard, signed, seals):
        step.upgrade()
    assert _shape(conn) == declared


def _guards(conn):
    """The guard as PostgreSQL has it: what the function does, and the triggers that call it."""
    functions = conn.execute(text(
        "SELECT pg_get_functiondef(oid) FROM pg_proc WHERE proname = 'audit_rows_are_written_once'")).scalars().all()
    triggers = conn.execute(text(
        "SELECT pg_get_triggerdef(oid) FROM pg_trigger WHERE NOT tgisinternal AND tgrelid IN "
        "(SELECT oid FROM pg_class WHERE relname IN ('audit_logs', 'audit_receipts', 'audit_seals', 'audit_seal_rows')) ORDER BY 1")).scalars().all()
    return functions, triggers


def test_the_guards_migration_makes_what_create_all_makes(steps):
    conn, (_, guard, signed, seals) = steps
    declared = _guards(conn)
    assert (len(declared[0]), len(declared[1])) == (1, 8)
    seals.downgrade()
    guard.downgrade()
    assert _guards(conn) == ([], [])
    guard.upgrade()
    assert _guards(conn) != declared  # it knows no salts yet
    for _ in range(2):
        guard.upgrade()
        signed.upgrade()
        seals.upgrade()
    assert _guards(conn) == declared
