"""PRD-316 Wave 1: prd316_w1_signed_changes_20261222, the feature's one migration.

* It chains onto ``product_spend_cap_20261113``, and the one head is HEAD.
* It creates three tables and their indexes, each only when missing. It alters no table and writes no row, and its
  downgrade drops exactly those three.
* No column can hold a private key: an approval key's row has the public half and the browser's own id for it.
* On Postgres, in a new empty schema inside a rolled-back transaction: over tables ``create_all`` built the upgrade
  changes nothing, twice; the migration builds what ``create_all`` builds; the downgrade drops them.
"""
from __future__ import annotations

import importlib.util
import re
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext

import core.models  # noqa: F401  (registers every table on Base)
from core.database.base import Base
from core.models.change_proposals import ApproverKey, ChangeExecutor, ChangeProposal
from tests.test_prd277_w4_migration import _parents, _revisions

ORCH = Path(__file__).resolve().parents[1]
REVISION, PARENT = "prd316_w1_signed_changes_20261222", "product_spend_cap_20261113"
HEAD = "prd324_w3_stage2_drop_legacy_alerts_unique_20261229"  # PRD-321 Wave 3: release provenance & incident links, on PRD-321 Wave 2: rootless container builds & merge opt-in, on PRD-321 Wave 1B: PDLC approvals & GitHub links, on PRD-321 Wave 1A: PDLC apps and run-owned sandboxes, on indexes for frequent reads, on PRD-320 Wave 4: what starts a workflow by itself, on Wave 3: approvals, on Wave 2: drafts of workflows, on PRD-320 Wave 1: workflows, on PRD-317: what a prompt version aims at, on PRD-300: who made each server key, on the servers each telemetry datasource credential is sent to, on PRD-307 Wave 3: a workspace's own prompts, on this one
MIGRATION = ORCH / "alembic" / "versions" / f"{REVISION}.py"
MODELS = (ChangeProposal, ApproverKey, ChangeExecutor)
TABLES = tuple(model.__tablename__ for model in MODELS)
OTHER_TABLES = "workspaces", "users", "board_tasks", "approval_grants", "sdk_api_keys"
ROW_WRITES = re.compile(r"\b(DELETE FROM|TRUNCATE|UPDATE \w+ SET|INSERT INTO|ALTER TABLE)\b")


def _load():
    spec = importlib.util.spec_from_file_location(f"{REVISION}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _statements(step: str) -> list:
    module, said = _load(), []
    module.op = SimpleNamespace(execute=said.append)
    getattr(module, step)()
    return said


def test_it_chains_onto_its_parent_and_there_is_one_head():
    module, revisions = _load(), _revisions()
    assert (module.revision, module.down_revision) == (REVISION, PARENT)
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    assert set(revisions) - {p for down in revisions.values() for p in _parents(down)} == {HEAD}


def test_it_only_adds_three_tables_and_their_indexes():
    upgrade = _statements("upgrade")
    assert [re.search(r"CREATE TABLE IF NOT EXISTS (\w+)", s).group(1) for s in upgrade[:3]] == list(TABLES)
    assert len(upgrade) == 7 and all(s.startswith("CREATE INDEX IF NOT EXISTS ") for s in upgrade[3:])
    assert not any(ROW_WRITES.search(statement) for statement in upgrade)
    assert _statements("downgrade") == [f"DROP TABLE IF EXISTS {name}" for name in reversed(TABLES)]


def test_an_approval_keys_row_has_no_place_for_a_private_key():
    assert list(ApproverKey.__table__.columns.keys()) == [
        "id", "workspace_id", "user_id", "keyid", "credential_id", "public_key", "name", "synced", "created_at",
        "last_used_at", "removed_at"]


# --------------------------------------------------------------------------- Postgres (CI)


@pytest.fixture(scope="module")
def engine():
    from core.database.database import get_database_url

    eng = sa.create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def pg(engine):
    """A connection in a new schema holding only the tables these three point at, always rolled back."""
    with engine.connect() as conn:
        trans = conn.begin()
        try:
            conn.execute(sa.text("SET LOCAL lock_timeout = '5s'"))
            name = f"prd316_w1_{uuid.uuid4().hex[:12]}"
            conn.execute(sa.text(f"CREATE SCHEMA {name}"))
            conn.execute(sa.text(f"SET LOCAL search_path TO {name}"))
            for table in OTHER_TABLES:
                kind = "UUID" if table in ("workspaces", "sdk_api_keys") else "INTEGER"
                conn.execute(sa.text(f"CREATE TABLE {table} (id {kind} PRIMARY KEY)"))
            yield conn
        finally:
            trans.rollback()


def _run(conn, step: str = "upgrade") -> None:
    with Operations.context(MigrationContext.configure(conn)):
        getattr(_load(), step)()


_SNAPSHOT = (
    "SELECT table_name, column_name, data_type, character_maximum_length, is_nullable, column_default "
    "FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = ANY(:t)",
    "SELECT tablename, indexname, regexp_replace(indexdef, ' ON [a-z0-9_]+\\\\.', ' ON ') FROM pg_indexes "
    "WHERE schemaname = current_schema() AND tablename = ANY(:t)",
    "SELECT conrelid::regclass::text, pg_get_constraintdef(oid) FROM pg_constraint "
    "WHERE connamespace = current_schema()::regnamespace AND conrelid::regclass::text = ANY(:t)",
)


def _schema(conn) -> list:
    return [sorted(tuple(str(value) for value in row) for row in conn.execute(sa.text(sql), {"t": list(TABLES)}))
            for sql in _SNAPSHOT]


def _create_all(conn) -> None:
    Base.metadata.create_all(conn, tables=[model.__table__ for model in MODELS], checkfirst=False)


def test_over_create_all_the_upgrade_changes_nothing(pg):
    _create_all(pg)
    by_model = _schema(pg)
    _run(pg)
    _run(pg)
    assert _schema(pg) == by_model and all(by_model)


def test_the_migration_builds_what_create_all_builds_and_the_downgrade_drops_it(pg):
    _create_all(pg)
    by_model = _schema(pg)
    _run(pg, "downgrade")
    assert _schema(pg) == [[], [], []]
    _run(pg)
    assert _schema(pg) == by_model
