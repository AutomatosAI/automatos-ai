"""PRD-288 Wave 1 (§9.2): prd288_w1_module_host_20261202, the wave's one migration.

* The revision chains onto ``prd287_w1_key_state_and_facts_20261202``; PRD-287 Wave 2's
  ``prd287_w2_suggested_model_20261202`` chains onto it, PRD-289 Wave 1's ``prd289_w1_rooms_20261202``
  onto that, and ``messages_chat_created_index_20261203`` onto that, and ``prd287_w4_key_tried_at_20261203`` onto that,
  and ``prd288_w3_records_and_pages_20261203`` onto that, ``prd289_w4_room_mute_20261203`` onto that, ``prd289_w2_agent_asks_20261203`` onto that, ``prd290_w1_module_owner_20261203`` onto that, ``prd291_w3_agents_unmapped_columns_20261203`` onto that, ``prd294_w1_scoring_removed_20261205`` onto that, ``prd293_w1_dead_settings_20261205`` onto that, the one head both head pins name
  (``test_prd209_alembic_single_head.py``'s ``EXPECTED_HEAD``, ``test_prd236_w1_routes.py``'s chain).
* Its upgrade creates ``module_packages`` and ``workspace_modules`` and adds ``sdk_api_keys.module_id``
  and its index, each only when missing, writing no row; its downgrade drops exactly those.
* The models declare what the DDL builds: every column, in both tables, and the key column. A package's
  file texts are deferred; whether every listed file is stored is a column of its own.
* On Postgres, inside a transaction rolled back at the end: the upgrade twice over ``create_all``'s
  tables changes nothing; after the downgrade and the upgrade again the columns, keys and index are
  what ``create_all`` built; an existing key's ``module_id`` is empty; a workspace's row goes with its
  workspace, loses its ticket when the ticket goes, and outlives its module's package.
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
from core.models.module_host import ModulePackage, WorkspaceModule
from core.models.sdk_api_keys import SdkApiKey

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd288_w1_module_host_20261202", "prd287_w1_key_state_and_facts_20261202"
CHILD = "prd287_w2_suggested_model_20261202"  # PRD-287 Wave 2's revision, on this one
HEAD = "prd324_w3_stage2_drop_legacy_alerts_unique_20261229"  # PRD-321 Wave 3: release provenance & incident links, on PRD-321 Wave 2: rootless container builds & merge opt-in, on PRD-321 Wave 1B: PDLC approvals & GitHub links, on PRD-321 Wave 1A: PDLC apps and run-owned sandboxes, on indexes for frequent reads, on PRD-320 Wave 4: what starts a workflow by itself, on Wave 3: approvals, on Wave 2: drafts of workflows, on PRD-320 Wave 1: workflows, on PRD-317: what a prompt version aims at, on PRD-300: who made each server key, on PRD-300: the servers each telemetry datasource credential is sent to, on PRD-274: the spend cap, on PRD-304 Wave 2: multi-player Kanban owners/reviewers, optimistic lock_version, and deliverable creator, on PRD-303 US-C1: a product's end users in rooms, on the GDPR erasure audit change (audit_logs.workspace_id nullable), on PRD-301 US-104: a workspace's Studio look and its locks on theme_workspace_settings, on PRD-273 Wave 2: workspace_import_sources idempotency map, on PRD-300 W2 US-220: converts a module's stored page versions from automatos-page/v1 to A2UI 1.0 messages, on PRD-300 W2 US-201: adds dashboard_feed_values.tried_at, when a tool feed last ran, on agent slugs unique per workspace on every database, on PRD-300 Wave 1: the tables of dashboards and of their stored feed values, on PRD-294 Wave 3: a HARNESS change can name the stored prompt it targets, on PRD-294: the tables of prompt test cases and test runs, on one live version per stored prompt, and the table of prompt changes, on PRD-293 Wave 2, US-210: a model key and a channel credential record when and by whom they were set, on PRD-293 Wave 2, US-111: reranking has one switch and the Cohere key moves to the install's key store, on PRD-293 Wave 2, US-202: the two request limits get their new names and their defaults, and a spend limit somebody chose is marked as set here, on PRD-293 Wave 2, US-205 and US-117: the six seeded top P and penalty rows are deleted by category and key (bound parameters), on Auto's thinking level is Off in every workspace that never chose one, on PRD-293's spend limit, on who set a setting, on PRD-293 Wave 1's dead settings, on PRD-294 Wave 1's scoring drop, on PRD-291 Wave 3's agent columns, on PRD-290 Wave 1's module owner, on PRD-289 Wave 2's agent asks, on PRD-289 Wave 4's room mute, on PRD-288 Wave 3's, on PRD-287 Wave 4's key-check column, on the messages chat index, on PRD-289 Wave 1's, on CHILD
MIGRATION = VERSIONS / f"{REVISION}.py"
TABLES = ("module_packages", "workspace_modules")
KEY_INDEX = "ix_sdk_api_keys_module_id"
# Columns a later revision adds to these tables: PRD-288 Wave 3's records_exported_at and
# records_export_started_at (prd288_w3_records_and_pages_20261203, tests/test_prd288_w3_migration.py). This file
# holds Wave 1's.
LATER_COLUMNS = frozenset({("workspace_modules", "records_exported_at"),
                           ("workspace_modules", "records_export_started_at")})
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


# --------------------------------------------------------------------------- the file


def test_the_revision_chains_onto_prd287_w1_and_prd287_w2_chains_onto_it():
    assert (_assigned()["revision"], _assigned()["down_revision"]) == (REVISION, PARENT)
    revisions = _revisions()
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    heads = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    # PRD-287 Wave 2 chained prd287_w2_suggested_model_20261202 onto this revision, and PRD-289 Wave 1
    # prd289_w1_rooms_20261202 onto that, and messages_chat_created_index_20261203 onto that, and
    # prd287_w4_key_tried_at_20261203 onto that, and prd288_w3_records_and_pages_20261203 onto that, prd289_w4_room_mute_20261203 onto that, prd289_w2_agent_asks_20261203 onto that, prd290_w1_module_owner_20261203 onto that, prd291_w3_agents_unmapped_columns_20261203 onto that, prd294_w1_scoring_removed_20261205 onto that, prd293_w1_dead_settings_20261205 onto that, prd293_w1_setting_set_by_20261205 onto that, prd293_w1_spend_limit_20261205 onto that, so the one head
    # is PRD-293 Wave 1's (tests/test_prd289_w2_migration.py pins it).
    assert [rev for rev, down in revisions.items() if REVISION in _parents(down)] == [CHILD]
    assert heads == {HEAD}
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert REVISION in single_head and f'EXPECTED_HEAD = "{HEAD}"' in single_head
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_upgrade_creates_only_when_missing_and_writes_no_row():
    statements = _statements("upgrade")
    assert [s.strip().split("(")[0].strip() for s in statements[:2]] == [
        f"CREATE TABLE IF NOT EXISTS {table}" for table in TABLES]
    assert statements[2:] == [
        "ALTER TABLE sdk_api_keys ADD COLUMN IF NOT EXISTS module_id VARCHAR(64);",
        f"CREATE INDEX IF NOT EXISTS {KEY_INDEX} ON sdk_api_keys (module_id);",
    ]
    assert not [s for s in statements if ROW_WRITES.search(s)]


def test_the_downgrade_drops_exactly_what_the_upgrade_added():
    assert _statements("downgrade") == [
        f"DROP INDEX IF EXISTS {KEY_INDEX};",
        "ALTER TABLE sdk_api_keys DROP COLUMN IF EXISTS module_id;",
        "DROP TABLE IF EXISTS workspace_modules;",
        "DROP TABLE IF EXISTS module_packages;",
    ]


def test_the_models_declare_every_column_the_ddl_builds():
    sql = MIGRATION.read_text(encoding="utf-8")
    for model in (ModulePackage, WorkspaceModule):
        assert f"CREATE TABLE IF NOT EXISTS {model.__tablename__}" in sql
        for column in model.__table__.columns:
            if (model.__tablename__, column.name) in LATER_COLUMNS:
                continue
            assert f"\n    {column.name} " in sql, (model.__tablename__, column.name)
    column = SdkApiKey.__table__.columns["module_id"]
    assert column.nullable and column.index and column.type.length == 64


def test_a_workspaces_row_has_no_key_to_the_package_and_the_package_has_no_workspace():
    assert not WorkspaceModule.__table__.columns["module_id"].foreign_keys
    assert "workspace_id" not in ModulePackage.__table__.columns
    assert "REFERENCES module_packages" not in MIGRATION.read_text(encoding="utf-8")


def test_no_statement_has_a_bind_parameter_or_a_percent_sign():
    for statement in _statements("upgrade") + _statements("downgrade"):
        assert not re.search(r"(?<![:\w]):\w", statement) and "%" not in statement


# --------------------------------------------------------------------------- Postgres (CI)


def _run(db, step: str) -> None:
    module = _module()
    module.op = SimpleNamespace(execute=lambda sql: db.execute(text(sql)))
    getattr(module, step)()


def _columns(db) -> list:
    """Wave 1's columns as the database has them (a later revision's are left out: ``LATER_COLUMNS``)."""
    return [tuple(row) for row in db.execute(text(
        "SELECT table_name, column_name, data_type, character_maximum_length, is_nullable, column_default "
        "FROM information_schema.columns WHERE table_schema = current_schema() "
        "AND (table_name = ANY(:tables) OR (table_name = 'sdk_api_keys' AND column_name = 'module_id')) "
        "ORDER BY table_name, column_name"), {"tables": list(TABLES)}) if (row[0], row[1]) not in LATER_COLUMNS]


def _constraints(db) -> list:
    return [tuple(row) for row in db.execute(text(
        "SELECT conrelid::regclass::text, conname, contype, confdeltype, pg_get_constraintdef(oid) "
        "FROM pg_constraint WHERE conrelid::regclass::text = ANY(:tables) ORDER BY 1, 2"),
        {"tables": list(TABLES)})]


def _key_index(db) -> list:
    return [row[0] for row in db.execute(text(
        "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() AND indexname = :name"),
        {"name": KEY_INDEX})]


@pytest.fixture
def pg(db_session, seed_workspace):
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    return SimpleNamespace(db=db_session, workspace=seed_workspace(), module=f"test.m{uuid.uuid4().hex[:10]}")


def test_over_create_all_the_upgrade_twice_changes_nothing(pg):
    before = (_columns(pg.db), _constraints(pg.db), _key_index(pg.db))
    assert len(before[0]) == 10 + 9 + 1 and before[2]

    _run(pg.db, "upgrade")
    _run(pg.db, "upgrade")

    assert (_columns(pg.db), _constraints(pg.db), _key_index(pg.db)) == before


def test_the_migration_builds_what_create_all_builds(pg):
    before = (_columns(pg.db), _constraints(pg.db), _key_index(pg.db))

    _run(pg.db, "downgrade")
    assert _columns(pg.db) == [] and _constraints(pg.db) == [] and _key_index(pg.db) == []
    _run(pg.db, "upgrade")

    assert (_columns(pg.db), _constraints(pg.db), _key_index(pg.db)) == before


def test_an_existing_keys_module_is_empty(pg):
    from core.services.api_key_service import ApiKeyService

    minted = ApiKeyService.create_api_key(pg.db, uuid.UUID(pg.workspace), "prd288 migration", key_type="server")
    _run(pg.db, "upgrade")
    assert pg.db.execute(text("SELECT module_id FROM sdk_api_keys WHERE id = CAST(:id AS uuid)"),
                         {"id": minted["id"]}).scalar_one() is None


def _ticket(db, workspace_id) -> int:
    return db.execute(text("INSERT INTO board_tasks (workspace_id, title, status) "
                           "VALUES (CAST(:ws AS uuid), 'Install a module', 'inbox') RETURNING id"),
                      {"ws": workspace_id}).scalar_one()


def _workspace_row(db, workspace_id, module_id, task_id=None) -> None:
    db.execute(text("INSERT INTO workspace_modules (workspace_id, module_id, install_request_task_id) "
                    "VALUES (CAST(:ws AS uuid), :m, :t)"), {"ws": workspace_id, "m": module_id, "t": task_id})


def _workspace_rows(db, module_id) -> list:
    return [tuple(row) for row in db.execute(text(
        "SELECT workspace_id::text, is_on, install_request_task_id FROM workspace_modules WHERE module_id = :m"),
        {"m": module_id})]


def test_a_workspaces_row_loses_its_ticket_and_outlives_the_package(pg):
    task_id = _ticket(pg.db, pg.workspace)
    pg.db.execute(text("INSERT INTO module_packages (module_id, version, manifest) VALUES (:m, '0.1.0', '{}')"),
                  {"m": pg.module})
    _workspace_row(pg.db, pg.workspace, pg.module, task_id)
    assert _workspace_rows(pg.db, pg.module) == [(pg.workspace, False, task_id)]  # off until switched on

    pg.db.execute(text("DELETE FROM board_tasks WHERE id = :t"), {"t": task_id})
    pg.db.execute(text("DELETE FROM module_packages WHERE module_id = :m"), {"m": pg.module})

    assert _workspace_rows(pg.db, pg.module) == [(pg.workspace, False, None)]


def test_a_workspaces_row_goes_with_its_workspace(pg):
    _workspace_row(pg.db, pg.workspace, pg.module)
    pg.db.execute(text("DELETE FROM workspaces WHERE id = CAST(:ws AS uuid)"), {"ws": pg.workspace})
    assert _workspace_rows(pg.db, pg.module) == []


def test_a_package_stored_with_no_files_holds_an_empty_object(pg):
    pg.db.execute(text("INSERT INTO module_packages (module_id, version, manifest) VALUES (:m, '0.1.0', '{}')"),
                  {"m": pg.module})
    row = pg.db.execute(text("SELECT files, all_files_stored, services_confirmed, signed_key_id "
                             "FROM module_packages WHERE module_id = :m"), {"m": pg.module}).one()
    assert (row.files, row.all_files_stored, row.services_confirmed, row.signed_key_id) == ({}, False, False, None)


def test_the_file_texts_are_deferred_and_the_stored_flag_is_not():
    from sqlalchemy import inspect as mapper_of

    columns = mapper_of(ModulePackage).column_attrs
    assert columns["files"].deferred is True
    assert not columns["all_files_stored"].deferred and not columns["manifest"].deferred
