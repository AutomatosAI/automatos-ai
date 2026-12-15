"""PRD-300 Wave 1 (US-107): prd300_w1_dashboards_20261210, the wave's one migration.

* The revision chains onto ``rooms_member_last_read_at_20261210`` and sits under the one head: it is the head, or
  an ancestor of it (a revision chained on later moves only the head pins). Both head pins name it.
* Its upgrade makes ``dashboards`` and ``dashboard_feed_values`` and their indexes, each only when missing, writing
  no row; its downgrade removes exactly those.
* The file names no table to make or remove above ``def downgrade`` and no SQL words in its docstring:
  ``scripts/generate_schema_baseline.py`` reads migration files as text.
* The models declare what the DDL builds: every column of both tables, every index. Both tables stay behind on a
  workspace move (D15). ``page_documents`` has an owner kind for a dashboard.
* Wave 2's migration (``prd300_w2_feed_tried_at_20261211``) adds ``dashboard_feed_values.tried_at``: this wave's
  DDL builds every other column, and the round trip below runs Wave 2's upgrade after this one's.
* On Postgres, inside a transaction rolled back at the end: the upgrade twice over ``create_all``'s tables changes
  nothing; after the downgrade and the upgrade again the columns, keys and indexes are what ``create_all`` built;
  a workspace's dashboards and feed values go with the workspace, and a dashboard's feed values go with it.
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

import core.models  # noqa: F401  (registers every table on Base)
from core.models.dashboards import Dashboard, DashboardFeedValue
from core.models.module_host import PAGE_OWNER_DASHBOARD, PAGE_OWNER_MODULE

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd300_w1_dashboards_20261210", "rooms_member_last_read_at_20261210"
MIGRATION = VERSIONS / f"{REVISION}.py"
WAVE_2 = VERSIONS / "prd300_w2_feed_tried_at_20261211.py"
PRD308_W1 = VERSIONS / "prd308_w1_telemetry_datasources_20261215.py"
PRD308_W3 = VERSIONS / "prd309_w1_credential_sources_20261215.py"
WAVE_2_COLUMNS = {
    ("dashboard_feed_values", "tried_at"),
    ("dashboard_feed_values", "feed_kind"),
    ("dashboard_feed_values", "has_alert_rule"),
    ("dashboard_feed_values", "alert_status"),
    ("dashboard_feed_values", "alert_pending_since"),
    ("dashboard_feed_values", "alert_active_fired_at"),
    ("dashboard_feed_values", "alert_cooldown_until"),
    ("dashboard_feed_values", "alert_clean_ticks"),
    ("dashboard_feed_values", "alert_active_task_id"),
    ("dashboard_feed_values", "alert_active_room_id"),
}
TABLES = ("dashboards", "dashboard_feed_values")
INDEXES = ("ix_dashboards_workspace_updated", "ix_dashboard_feed_values_next_run",
           "ix_dashboard_feed_values_workspace")
PRD308_W1_INDEXES = ("ix_dashboard_feed_values_kind_next_run",)
ROW_WRITES = re.compile(r"\b(DELETE FROM|TRUNCATE|UPDATE \w+ SET|INSERT INTO|RENAME|ALTER TABLE)\b", re.IGNORECASE)
COUNT_FEED_VALUES = "SELECT count(*) FROM dashboard_feed_values WHERE dashboard_id = CAST(:id AS uuid)"
COUNT_DASHBOARDS = "SELECT count(*) FROM dashboards WHERE id = CAST(:id AS uuid)"


def _assigned() -> dict:
    found = {}
    for node in ast.parse(MIGRATION.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return found


def _module(path: Path = MIGRATION):
    spec = importlib.util.spec_from_file_location(f"{path.stem}_{uuid.uuid4().hex[:8]}", path)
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


def test_the_revision_chains_onto_the_rooms_read_mark_and_sits_under_the_one_head():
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
    tables = [s for s in statements if "TABLE" in s]
    assert [s.strip().split("(")[0].strip() for s in tables] == [
        f"CREATE TABLE IF NOT EXISTS {table}" for table in TABLES]
    indexes = [s for s in statements if "INDEX" in s]
    assert all(s.startswith("CREATE INDEX IF NOT EXISTS ") for s in indexes)
    assert [re.search(r"EXISTS (\w+)", s).group(1) for s in indexes] == list(INDEXES)
    assert len(statements) == 5 and not [s for s in statements if ROW_WRITES.search(s)]


def test_the_downgrade_removes_exactly_what_the_upgrade_added():
    assert _statements("downgrade") == [
        "DROP TABLE IF EXISTS dashboard_feed_values;",
        "DROP TABLE IF EXISTS dashboards;",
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
    for model in (Dashboard, DashboardFeedValue):
        assert f"CREATE TABLE IF NOT EXISTS {model.__tablename__}" in sql
        for column in model.__table__.columns:
            if (model.__tablename__, column.name) in WAVE_2_COLUMNS:
                continue
            assert f"\n    {column.name} " in sql, (model.__tablename__, column.name)
    declared = {index.name for model in (Dashboard, DashboardFeedValue) for index in model.__table__.indexes}
    assert declared == set(INDEXES) | set(PRD308_W1_INDEXES)
    assert [column.name for column in DashboardFeedValue.__table__.primary_key.columns] == ["dashboard_id",
                                                                                          "feed_key"]


def test_a_page_version_may_belong_to_a_dashboard():
    assert (PAGE_OWNER_MODULE, PAGE_OWNER_DASHBOARD) == ("module", "dashboard")


def test_the_new_tables_are_classified_and_stay_behind_on_a_move():
    from services.workspace_move.table_map import rule_for

    for table in TABLES:
        rule = rule_for(table)
        assert rule is not None and not rule.moved and "D15" in rule.reason


# --------------------------------------------------------------------------- Postgres (CI)


def _run(db, step: str, path: Path = MIGRATION) -> None:
    from contextlib import nullcontext

    module = _module(path)
    def _exec(sql):
        # Test runs inside a savepoint transaction where CONCURRENTLY cannot execute.
        cleaned = sql.replace(" CONCURRENTLY ", " ") if isinstance(sql, str) else sql
        return db.execute(text(cleaned) if isinstance(cleaned, str) else cleaned)

    module.op = SimpleNamespace(
        execute=_exec,
        get_bind=lambda: db,
        get_context=lambda: SimpleNamespace(autocommit_block=nullcontext),
    )
    getattr(module, step)()


def _columns(db) -> list:
    return [tuple(row) for row in db.execute(text(
        "SELECT table_name, column_name, data_type, character_maximum_length, is_nullable, column_default "
        "FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = ANY(:tables) "
        "ORDER BY table_name, column_name"), {"tables": list(TABLES)})]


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
    return SimpleNamespace(db=db_session, workspace=seed_workspace())


def test_over_create_all_the_upgrade_twice_changes_nothing(pg):
    before = _schema(pg.db)
    assert len(before[0]) == 10 + 21
    assert {name for name, _ in before[2]} >= set(INDEXES) | set(PRD308_W1_INDEXES)

    _run(pg.db, "upgrade")
    _run(pg.db, "upgrade")

    assert _schema(pg.db) == before


def test_the_migration_builds_what_create_all_builds(pg):
    before = _schema(pg.db)

    _run(pg.db, "downgrade")
    assert _schema(pg.db) == ([], [], [])
    _run(pg.db, "upgrade")
    _run(pg.db, "upgrade", WAVE_2)
    _run(pg.db, "upgrade", PRD308_W1)
    _run(pg.db, "upgrade", PRD308_W3)

    assert _schema(pg.db) == before


def _dashboard(db, workspace_id) -> str:
    dashboard_id = str(uuid.uuid4())
    db.execute(text("INSERT INTO dashboards (id, workspace_id, title, audience, made_by_auto) "
                    "VALUES (CAST(:id AS uuid), CAST(:ws AS uuid), 'Shop this week', 'managers', false)"),
               {"id": dashboard_id, "ws": workspace_id})
    db.execute(text("INSERT INTO dashboard_feed_values (dashboard_id, feed_key, workspace_id, definition_digest, "
                    "status, failures) VALUES (CAST(:id AS uuid), 'orders', CAST(:ws AS uuid), :digest, "
                    "'pending', 0)"),
               {"id": dashboard_id, "ws": workspace_id, "digest": "0" * 64})
    return dashboard_id


def _counts(db, dashboard_id) -> tuple:
    return (db.execute(text(COUNT_DASHBOARDS), {"id": dashboard_id}).scalar_one(),
            db.execute(text(COUNT_FEED_VALUES), {"id": dashboard_id}).scalar_one())


def test_a_workspaces_dashboards_and_feed_values_go_with_it(pg):
    dashboard_id = _dashboard(pg.db, pg.workspace)
    assert _counts(pg.db, dashboard_id) == (1, 1)

    pg.db.execute(text("DELETE FROM workspaces WHERE id = CAST(:ws AS uuid)"), {"ws": pg.workspace})

    assert _counts(pg.db, dashboard_id) == (0, 0)


def test_a_dashboards_feed_values_go_with_it(pg):
    dashboard_id = _dashboard(pg.db, pg.workspace)

    pg.db.execute(text("DELETE FROM dashboards WHERE id = CAST(:id AS uuid)"), {"id": dashboard_id})

    assert _counts(pg.db, dashboard_id) == (0, 0)
