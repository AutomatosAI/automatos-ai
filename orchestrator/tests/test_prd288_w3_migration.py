"""PRD-288 Wave 3 (§11.2, §11.6): prd288_w3_records_and_pages_20261203, the wave's one migration.

* The revision chains onto ``messages_chat_created_index_20261203`` and sits under the one head: it is the head,
  or an ancestor of it (a revision chained on later moves only the head pins). Both head pins name it.
* Its upgrade makes ``module_records`` and ``page_documents``, their indexes, and adds
  ``workspace_modules.records_exported_at`` and ``records_export_started_at``, each only when missing, writing
  no row; its downgrade removes exactly those.
* The file names no table to make or remove above ``def downgrade`` and no SQL words in its docstring:
  ``scripts/generate_schema_baseline.py`` reads migration files as text.
* The models declare what the DDL builds: every column of both tables, the new columns, every index.
* On Postgres, inside a transaction rolled back at the end: the upgrade twice over ``create_all``'s tables
  changes nothing; after the downgrade and the upgrade again the columns, keys and indexes are what
  ``create_all`` built; a workspace's records and page versions go with the workspace; a page has at most one
  shown and one waiting version; an existing workspace row's two new times are empty.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

import core.models  # noqa: F401  (registers every table on Base)
from core.models.module_host import ModuleRecord, PageDocument, WorkspaceModule

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd288_w3_records_and_pages_20261203", "messages_chat_created_index_20261203"
MIGRATION = VERSIONS / f"{REVISION}.py"
TABLES = ("module_records", "page_documents")
INDEXES = ("ix_module_records_workspace_module_type_created", "ix_page_documents_owner_page_created",
           "uq_page_documents_one_shown", "uq_page_documents_one_waiting")
NEW_COLUMNS = ("records_exported_at", "records_export_started_at")
ROW_WRITES = re.compile(r"\b(DELETE FROM|TRUNCATE|UPDATE \w+ SET|INSERT INTO|RENAME)\b", re.IGNORECASE)


def _assigned() -> dict:
    found = {}
    for node in ast.parse(MIGRATION.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return found


def _module():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _statements(step: str) -> list:
    """What ``step`` sends, through an ``op`` with no connection, as in offline mode."""
    module = _module()
    statements: list = []
    module.op = SimpleNamespace(execute=statements.append)
    getattr(module, step)()
    return statements


def _parents(down) -> list:
    return list(down) if isinstance(down, (list, tuple)) else [down] if down else []


def _revisions() -> dict:
    revisions = {}
    for path in VERSIONS.glob("*.py"):
        values = {}
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ("revision", "down_revision"):
                    values[node.targets[0].id] = ast.literal_eval(node.value)
        if isinstance(values.get("revision"), str):
            revisions[values["revision"]] = values.get("down_revision")
    return revisions


def _ancestors(revisions: dict, start: str) -> set:
    seen, todo = set(), [start]
    while todo:
        for parent in _parents(revisions.get(todo.pop())):
            if parent not in seen:
                seen.add(parent)
                todo.append(parent)
    return seen


# --------------------------------------------------------------------------- the file


def test_the_revision_chains_onto_the_messages_chat_index_and_sits_under_the_one_head():
    assert (_assigned()["revision"], _assigned()["down_revision"]) == (REVISION, PARENT)
    revisions = _revisions()
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    heads = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    assert len(heads) == 1
    (head,) = heads
    assert head == REVISION or REVISION in _ancestors(revisions, head)
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert REVISION in single_head and f'EXPECTED_HEAD = "{head}"' in single_head
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_upgrade_makes_only_what_is_missing_and_writes_no_row():
    statements = _statements("upgrade")
    assert [s.strip().split("(")[0].strip() for s in (statements[0], statements[2])] == [
        f"CREATE TABLE IF NOT EXISTS {table}" for table in TABLES]
    indexes = [s for s in statements if "INDEX" in s]
    assert all(s.startswith(("CREATE INDEX IF NOT EXISTS ", "CREATE UNIQUE INDEX IF NOT EXISTS ")) for s in indexes)
    assert [re.search(r"EXISTS (\w+)", s).group(1) for s in indexes] == list(INDEXES)
    assert statements[-2:] == [f"ALTER TABLE workspace_modules ADD COLUMN IF NOT EXISTS {column} "
                               "TIMESTAMP WITH TIME ZONE;" for column in NEW_COLUMNS]
    assert len(statements) == 8 and not [s for s in statements if ROW_WRITES.search(s)]


def test_the_downgrade_removes_exactly_what_the_upgrade_added():
    assert _statements("downgrade") == [
        "ALTER TABLE workspace_modules DROP COLUMN IF EXISTS records_export_started_at;",
        "ALTER TABLE workspace_modules DROP COLUMN IF EXISTS records_exported_at;",
        "DROP TABLE IF EXISTS page_documents;",
        "DROP TABLE IF EXISTS module_records;",
    ]


def test_the_file_reads_safely_as_text():
    source = MIGRATION.read_text(encoding="utf-8")
    upgrade_part = source.split("def downgrade")[0]
    docstring = ast.get_docstring(ast.parse(source))
    comments = "\n".join(line for line in source.splitlines() if line.strip().startswith("#"))
    assert not re.search(r"\b(DROP|TRUNCATE)\b", upgrade_part)
    assert not re.search(r"create table|drop table|\bdrop\b|truncate", docstring + comments, re.IGNORECASE)
    for statement in _statements("upgrade") + _statements("downgrade"):
        assert not re.search(r"(?<![:\w]):\w", statement) and "%" not in statement


def test_the_models_declare_every_column_and_index_the_ddl_builds():
    sql = MIGRATION.read_text(encoding="utf-8")
    for model in (ModuleRecord, PageDocument):
        assert f"CREATE TABLE IF NOT EXISTS {model.__tablename__}" in sql
        for column in model.__table__.columns:
            assert f"\n    {column.name} " in sql, (model.__tablename__, column.name)
    declared = {index.name for model in (ModuleRecord, PageDocument) for index in model.__table__.indexes}
    assert declared == set(INDEXES)
    for name in NEW_COLUMNS:
        column = WorkspaceModule.__table__.columns[name]
        assert column.nullable and f"{name} TIMESTAMP WITH TIME ZONE" in sql


def test_the_new_tables_are_classified_and_stay_behind_on_a_move():
    from services.workspace_move.table_map import rule_for

    for table in TABLES:
        rule = rule_for(table)
        assert rule is not None and not rule.moved and "D45" in rule.reason


# --------------------------------------------------------------------------- Postgres (CI)


def _run(db, step: str) -> None:
    module = _module()
    module.op = SimpleNamespace(execute=lambda sql: db.execute(text(sql)))
    getattr(module, step)()


def _columns(db) -> list:
    return [tuple(row) for row in db.execute(text(
        "SELECT table_name, column_name, data_type, character_maximum_length, is_nullable, column_default "
        "FROM information_schema.columns WHERE table_schema = current_schema() "
        "AND (table_name = ANY(:tables) OR (table_name = 'workspace_modules' AND column_name = ANY(:columns))) "
        "ORDER BY table_name, column_name"), {"tables": list(TABLES), "columns": list(NEW_COLUMNS)})]


def _constraints(db) -> list:
    return [tuple(row) for row in db.execute(text(
        "SELECT conrelid::regclass::text, conname, contype, confdeltype, pg_get_constraintdef(oid) "
        "FROM pg_constraint WHERE conrelid::regclass::text = ANY(:tables) ORDER BY 1, 2"),
        {"tables": list(TABLES)})]


def _indexes(db) -> list:
    return [tuple(row) for row in db.execute(text(
        "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = current_schema() "
        "AND tablename = ANY(:tables) ORDER BY indexname"), {"tables": list(TABLES)})]


def _schema(db) -> tuple:
    return _columns(db), _constraints(db), _indexes(db)


@pytest.fixture
def pg(db_session, seed_workspace):
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    return SimpleNamespace(db=db_session, workspace=seed_workspace(), module=f"test.m{uuid.uuid4().hex[:10]}")


def test_over_create_all_the_upgrade_twice_changes_nothing(pg):
    before = _schema(pg.db)
    assert len(before[0]) == 11 + 13 + len(NEW_COLUMNS)
    assert {name for name, _ in before[2]} >= set(INDEXES)

    _run(pg.db, "upgrade")
    _run(pg.db, "upgrade")

    assert _schema(pg.db) == before


def test_the_migration_builds_what_create_all_builds(pg):
    before = _schema(pg.db)

    _run(pg.db, "downgrade")
    assert _schema(pg.db) == ([], [], [])
    _run(pg.db, "upgrade")

    assert _schema(pg.db) == before


def _record(db, workspace_id, module_id) -> None:
    db.execute(text("INSERT INTO module_records (id, workspace_id, module_id, type, data) "
                    "VALUES (CAST(:id AS uuid), CAST(:ws AS uuid), :m, 'incident', '{}')"),
               {"id": str(uuid.uuid4()), "ws": workspace_id, "m": module_id})


def _page(db, workspace_id, module_id, status) -> None:
    db.execute(text("INSERT INTO page_documents (id, workspace_id, owner_kind, owner_id, page_id, document, "
                    "default_digest, status) VALUES (CAST(:id AS uuid), CAST(:ws AS uuid), 'module', :m, 'incidents', "
                    "'{}', :digest, :status)"),
               {"id": str(uuid.uuid4()), "ws": workspace_id, "m": module_id, "digest": "0" * 64, "status": status})


def _count(db, table, module_id) -> int:
    column = "module_id" if table == "module_records" else "owner_id"
    return db.execute(text(f"SELECT count(*) FROM {table} WHERE {column} = :m"), {"m": module_id}).scalar_one()


def test_a_workspaces_records_and_page_versions_go_with_it(pg):
    _record(pg.db, pg.workspace, pg.module)
    _page(pg.db, pg.workspace, pg.module, "shown")
    assert (_count(pg.db, "module_records", pg.module), _count(pg.db, "page_documents", pg.module)) == (1, 1)

    pg.db.execute(text("DELETE FROM workspaces WHERE id = CAST(:ws AS uuid)"), {"ws": pg.workspace})

    assert (_count(pg.db, "module_records", pg.module), _count(pg.db, "page_documents", pg.module)) == (0, 0)


@pytest.mark.parametrize("status", ["shown", "waiting"])
def test_a_page_has_at_most_one_version_with_that_status(pg, status):
    _page(pg.db, pg.workspace, pg.module, status)
    _page(pg.db, pg.workspace, pg.module, "replaced")
    _page(pg.db, pg.workspace, pg.module, "replaced")
    with pytest.raises(IntegrityError, match=f"uq_page_documents_one_{status}"):
        with pg.db.begin_nested():
            _page(pg.db, pg.workspace, pg.module, status)
    assert _count(pg.db, "page_documents", pg.module) == 3


def test_an_existing_workspace_rows_export_times_are_empty(pg):
    pg.db.execute(text("INSERT INTO workspace_modules (workspace_id, module_id) VALUES (CAST(:ws AS uuid), :m)"),
                  {"ws": pg.workspace, "m": pg.module})
    _run(pg.db, "upgrade")
    row = pg.db.execute(text("SELECT records_exported_at, records_export_started_at FROM workspace_modules "
                             "WHERE module_id = :m"), {"m": pg.module}).one()
    assert tuple(row) == (None, None)
