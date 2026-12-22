"""PRD-313 US-201 — its migration, on PostgreSQL, inside a transaction that is rolled back."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import text

from core.database.database import engine

FILE = Path(__file__).resolve().parents[1] / "alembic" / "versions" / "prd313_w2_audit_erasure_20261222.py"


@pytest.fixture
def steps():
    spec = importlib.util.spec_from_file_location("prd313_w2_audit_erasure", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with engine.connect() as conn:
        transaction = conn.begin()
        module.op = Operations(MigrationContext.configure(conn))
        yield conn, module
        transaction.rollback()


def _shape(conn):
    inspector = sa.inspect(conn)
    columns = {column["name"]: str(column["type"]) for column in inspector.get_columns("audit_logs")}
    receipts = inspector.has_table("audit_receipts") and {
        column["name"]: (str(column["type"]), column["nullable"]) for column in inspector.get_columns("audit_receipts")}
    return columns, len(inspector.get_foreign_keys("audit_logs")), receipts


def test_down_and_up_again_gives_what_the_models_declare(steps):
    conn, migration = steps
    declared = _shape(conn)
    assert declared[1] == 0
    migration.upgrade()
    assert _shape(conn) == declared  # over what create_all built, it changes nothing
    conn.execute(text("INSERT INTO audit_logs (workspace_id, user_id, action) VALUES (gen_random_uuid(), NULL, 'agent:created')"))
    conn.execute(text("INSERT INTO audit_logs (workspace_id, user_id, action) VALUES (NULL, 2000000000, 'gdpr:erasure')"))
    migration.downgrade()
    columns, foreign_keys, receipts = _shape(conn)
    assert foreign_keys == 2 and not receipts and "actor_erased" not in columns
    assert conn.execute(text("SELECT count(*) FROM audit_logs WHERE user_id = 2000000000")).scalar() == 0
    migration.upgrade()
    assert _shape(conn) == declared
