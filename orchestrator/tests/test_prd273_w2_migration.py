"""PRD-273 W2 — prd273_w2_workspace_import_sources migration parity test."""
from __future__ import annotations

import ast
import importlib.util
import re
import uuid
from pathlib import Path
from types import SimpleNamespace

import sqlalchemy as sa
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext

import core.models  # noqa: F401
from core.models.workspace_move import WorkspaceImportSource

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
MIGRATION = VERSIONS / "prd273_w2_workspace_import_sources.py"
REVISION, BASE_HEAD = "prd273_w2_workspace_import_sources", "prd300_w2_module_pages_a2ui_20261211"
TABLE = "workspace_import_sources"
COLUMNS = (
    "workspace_id", "source_workspace_id", "table_name", "source_row_id",
    "target_row_id", "created_at", "updated_at",
)
ROW_WRITES = re.compile(r"\b(ALTER TABLE|DELETE FROM|TRUNCATE|UPDATE \w+ SET|INSERT INTO)\b")


def _constants() -> dict:
    found = {}
    for node in ast.parse(MIGRATION.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return found


def _load():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _statements(step: str) -> list:
    module = _load()
    statements: list = []
    module.op = SimpleNamespace(execute=statements.append)
    getattr(module, step)()
    return statements


def test_w2_migration_chains_onto_base_head_and_has_expected_ddl():
    constants = _constants()
    assert (constants["revision"], constants["down_revision"]) == (REVISION, BASE_HEAD)
    assert [name for name, _sql in constants["_TABLES"]] == [TABLE]
    upgrade = _statements("upgrade")
    assert upgrade == [constants["_TABLES"][0][1], *constants["_INDEXES"]]
    assert upgrade[0].strip().startswith(f"CREATE TABLE IF NOT EXISTS {TABLE} (")
    assert not any(ROW_WRITES.search(s) for s in upgrade)
    assert _statements("downgrade") == [f"DROP TABLE IF EXISTS {TABLE};"]


def test_w2_model_and_ddl_match():
    table = WorkspaceImportSource.__table__
    assert tuple(table.columns.keys()) == COLUMNS
    ddl = _constants()["_TABLES"][0][1]
    for col in COLUMNS:
        assert col in ddl


def test_w2_create_all_and_migration_build_same_table(db_session):
    schema_a = f"prd273_w2_a_{uuid.uuid4().hex[:8]}"
    schema_b = f"prd273_w2_b_{uuid.uuid4().hex[:8]}"
    conn = db_session.connection()
    conn.execute(sa.text(f"CREATE SCHEMA {schema_a}"))
    conn.execute(sa.text(f"CREATE SCHEMA {schema_b}"))
    for schema in (schema_a, schema_b):
        conn.execute(sa.text(f"CREATE TABLE {schema}.workspaces (id UUID PRIMARY KEY)"))

    # Schema A: create_all
    conn.execute(sa.text(f"SET LOCAL search_path TO {schema_a}"))
    WorkspaceImportSource.__table__.create(bind=conn, checkfirst=True)
    # Re-running migration over create_all-built table is a no-op
    module = _load()
    ctx = MigrationContext.configure(conn)
    module.op = Operations(ctx)
    module.upgrade()

    # Schema B: migration only
    conn.execute(sa.text(f"SET LOCAL search_path TO {schema_b}"))
    module.upgrade()

    def _cols(s: str):
        return conn.execute(sa.text(
            "SELECT column_name, data_type, is_nullable FROM information_schema.columns "
            "WHERE table_schema = :s AND table_name = :t ORDER BY ordinal_position"
        ), {"s": s, "t": TABLE}).fetchall()

    assert _cols(schema_a) == _cols(schema_b)
    conn.execute(sa.text("SET LOCAL search_path TO public"))
