"""prd291_w3_agents_unmapped_columns_20261203: the three agent columns nothing maps go (PRD-291 US-304, D23).

* The revision chains onto ``prd290_w1_module_owner_20261203`` and sits under the one head: it is the head,
  or an ancestor of it (another revision may chain onto it later; then only the head pins move). Both
  head pins name it.
* The upgrade, between a bounded wait for a lock (``SET LOCAL lock_timeout``) and its reset, drops
  ``priority_level``, ``max_concurrent_tasks`` and ``auto_start`` from ``agents``, each ``IF EXISTS``. It
  reads and writes no row. The downgrade adds the three back nullable, with the first revision's types
  (``208275450a15``), each ``IF NOT EXISTS``; its statements sit below ``def downgrade``.
* The file names no table to create or drop, anywhere, prose included: ``scripts/generate_schema_baseline.py``
  reads every migration file as text for the tables it creates, and the upgrade part of it for the tables
  it drops.
* The ``Agent`` model maps none of the three, so ``create_all`` never makes them, and the SQL script run by
  hand (``core/database/migrations/001_add_9_stage_workflow_columns.sql``) names none of them.
* On Postgres, inside a transaction rolled back at the end: over the schema ``create_all`` built (no such
  columns), the upgrade twice changes nothing; on a database that has them (the downgrade adds them, and an
  agent holds a value in each), the upgrade removes all three and keeps the agent, and a second run
  changes nothing; the downgrade gives back the three columns, nullable and empty.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import uuid
from pathlib import Path
from types import SimpleNamespace

from sqlalchemy import text

from core.models import Agent

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd291_w3_agents_unmapped_columns_20261203", "prd290_w1_module_owner_20261203"
MIGRATION = VERSIONS / f"{REVISION}.py"
COLUMNS = ("priority_level", "max_concurrent_tasks", "auto_start")
SET_LOCK_TIMEOUT = "SET LOCAL lock_timeout = '10s';"
DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"
DROPS = tuple(f"ALTER TABLE agents DROP COLUMN IF EXISTS {column};" for column in COLUMNS)
ADDS = (
    "ALTER TABLE agents ADD COLUMN IF NOT EXISTS priority_level VARCHAR(50);",
    "ALTER TABLE agents ADD COLUMN IF NOT EXISTS max_concurrent_tasks INTEGER;",
    "ALTER TABLE agents ADD COLUMN IF NOT EXISTS auto_start BOOLEAN;",
)
# scripts/generate_schema_baseline.py's two patterns (``_created_by``, ``_final_state_dropped``).
BASELINE_CREATES = re.compile(r"CREATE TABLE\s+(?:IF NOT EXISTS\s+)?[\"']?([A-Za-z_]\w*)", re.I)
BASELINE_DROPS = re.compile(
    r"op\.drop_table\(\s*['\"]([A-Za-z_]\w*)['\"]|DROP TABLE\s+(?:IF EXISTS\s+)?[\"']?([A-Za-z_]\w*)", re.I)


def _assigned() -> dict:
    found = {}
    for node in ast.parse(MIGRATION.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return found


def _statements(step: str) -> list:
    """What ``step`` sends through ``op.execute``."""
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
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


def _ancestors(revisions: dict, revision: str) -> set:
    seen, todo = set(), [revision]
    while todo:
        for parent in _parents(revisions.get(todo.pop())):
            if parent not in seen:
                seen.add(parent)
                todo.append(parent)
    return seen


# --------------------------------------------------------------------------- the file


def test_the_revision_chains_onto_its_parent_and_sits_under_the_one_head():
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


def test_the_upgrade_bounds_its_wait_and_drops_only_the_three_columns_if_they_exist():
    assert _statements("upgrade") == [SET_LOCK_TIMEOUT, *DROPS, DEFAULT_LOCK_TIMEOUT]
    for statement in _statements("upgrade"):
        assert not re.search(r"\b(UPDATE \w+ SET|DELETE FROM|INSERT INTO|SELECT)\b", statement), statement


def test_the_downgrade_adds_the_three_back_nullable_with_the_first_revisions_types():
    assert _statements("downgrade") == [SET_LOCK_TIMEOUT, *ADDS, DEFAULT_LOCK_TIMEOUT]
    first = (VERSIONS / "208275450a15_postgresql_migration_remove_sqlite_.py").read_text(encoding="utf-8")
    for declared in ("sa.Column('priority_level', sa.String(length=50), nullable=True)",
                     "sa.Column('max_concurrent_tasks', sa.Integer(), nullable=True)",
                     "sa.Column('auto_start', sa.Boolean(), nullable=True)"):
        assert declared in first
    for statement in ADDS:
        assert "NOT NULL" not in statement and "DEFAULT" not in statement


def test_the_schema_baseline_finds_no_table_created_or_dropped_in_the_file():
    """Both of ``generate_schema_baseline.py``'s patterns find nothing, over the whole file."""
    source = MIGRATION.read_text(encoding="utf-8")
    assert BASELINE_CREATES.findall(source) == []
    assert BASELINE_DROPS.findall(source) == []
    assert "op.create_table" not in source and "op.drop_table" not in source


def test_every_downgrade_statement_sits_below_def_downgrade():
    source = MIGRATION.read_text(encoding="utf-8")
    assert source.count("def downgrade") == 1  # the baseline reader splits the file there
    above = source.split("def downgrade")[0]
    assert "ADD COLUMN" not in above and "def upgrade" in above
    assert "_COLUMN_TYPES = (" in source.split("def downgrade")[1]


def test_no_statement_has_a_bind_parameter_or_a_percent_sign():
    """``op.execute`` reads a string as ``text()``: ``:word`` would be a parameter."""
    for statement in _statements("upgrade") + _statements("downgrade"):
        assert not re.search(r"(?<![:\w]):\w", statement) and "%" not in statement


def test_the_model_maps_none_of_the_three():
    assert not set(COLUMNS) & {column.name for column in Agent.__table__.columns}


def test_the_manual_sql_script_never_adds_the_three_back():
    """``core/database/migrations/001_add_9_stage_workflow_columns.sql`` is run by hand; it names none of them."""
    script = (ORCH / "core" / "database" / "migrations" / "001_add_9_stage_workflow_columns.sql").read_text(
        encoding="utf-8")
    assert [column for column in COLUMNS if column in script] == []


# --------------------------------------------------------------------------- Postgres (CI)


def _run(db, step: str) -> None:
    for statement in _statements(step):
        db.execute(text(statement))


def _agent_columns(db) -> dict:
    rows = db.execute(text(
        "SELECT column_name, data_type, is_nullable FROM information_schema.columns "
        "WHERE table_schema = current_schema() AND table_name = 'agents'")).all()
    return {name: (kind, nullable) for name, kind, nullable in rows}


def _agent(db, workspace_id: str) -> int:
    return db.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status) "
        "VALUES ('Unmapped', 'custom', CAST(:w AS uuid), 'active') RETURNING id"), {"w": workspace_id}).scalar()


def test_over_create_all_there_are_no_such_columns_and_the_upgrade_twice_changes_nothing(
        db_session, seed_workspace):
    agent_id = _agent(db_session, seed_workspace())
    before = _agent_columns(db_session)
    assert not set(COLUMNS) & set(before)

    _run(db_session, "upgrade")
    _run(db_session, "upgrade")

    assert _agent_columns(db_session) == before
    assert db_session.execute(text("SELECT name FROM agents WHERE id = :i"), {"i": agent_id}).scalar() == "Unmapped"
    setting, default = db_session.execute(text(
        "SELECT setting, reset_val FROM pg_settings WHERE name = 'lock_timeout'")).one()
    assert setting == default


def test_on_a_database_that_has_them_the_upgrade_removes_them_keeps_the_agent_and_runs_twice(
        db_session, seed_workspace):
    agent_id = _agent(db_session, seed_workspace())
    built = _agent_columns(db_session)

    _run(db_session, "downgrade")  # the columns as the first revision made them
    db_session.execute(text(
        "UPDATE agents SET priority_level = 'high', max_concurrent_tasks = 3, auto_start = true WHERE id = :i"),
        {"i": agent_id})

    _run(db_session, "upgrade")
    assert _agent_columns(db_session) == built
    assert db_session.execute(text("SELECT name FROM agents WHERE id = :i"), {"i": agent_id}).scalar() == "Unmapped"
    _run(db_session, "upgrade")
    assert _agent_columns(db_session) == built


def test_the_downgrade_gives_back_the_three_columns_nullable_and_empty(db_session, seed_workspace):
    agent_id = _agent(db_session, seed_workspace())

    _run(db_session, "downgrade")

    columns = _agent_columns(db_session)
    assert {column: columns[column] for column in COLUMNS} == {
        "priority_level": ("character varying", "YES"),
        "max_concurrent_tasks": ("integer", "YES"),
        "auto_start": ("boolean", "YES"),
    }
    row = db_session.execute(text(
        "SELECT priority_level, max_concurrent_tasks, auto_start FROM agents WHERE id = :i"), {"i": agent_id}).one()
    assert tuple(row) == (None, None, None)
    _run(db_session, "downgrade")  # IF NOT EXISTS: a second run changes nothing
    assert _agent_columns(db_session) == columns
