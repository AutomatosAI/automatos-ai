"""PRD-320 US-102: saved versions, loading files from a repository, moving to another workspace, and the migration."""
from __future__ import annotations

import importlib.util
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext

from core.database.base import Base
from core.models.person_groups import PersonGroups
from core.models.workflow_definitions import (
    WorkflowDefinition, WorkflowDraft, WorkflowRun, WorkflowStandingRule, WorkflowStart, WorkflowVersion,
    WorkflowWebhookDelivery,
)
from services.workflow_engine import start, store
from services.workflow_engine.format import BadWorkflow
from tests.helpers_prd320 import FACTS, flow
from tests.test_prd277_w4_migration import _parents, _revisions

pytest_plugins = ("tests.helpers_prd320",)

ONE = flow("  - {id: rest, title: Rest, wait: {for: 1h}}\n")
TWO = ONE.replace("1h", "2h")


@pytest.fixture
def db(world):
    with world.sessions() as session:
        yield session


def test_a_file_is_kept_word_for_word_and_each_save_is_a_version(world, db):
    source = "# why we do this\n" + ONE
    first = store.create(db, world.id, source, saved_by=world.people["editor"])
    second = store.save(db, world.id, first.definition_id, TWO, saved_by=world.people["admin"], based_on=1, note="Longer")
    db.commit()
    assert (first.source, second.version, second.note, second.saved_by) == (source, 2, "Longer", world.people["admin"])
    found = store.definition(db, world.id, first.definition_id)
    assert [one.version for one in store.versions(db, found)] == [2, 1] and store.version(db, found, 1).source == source


def test_the_same_file_makes_no_version(world, db):
    first = store.create(db, world.id, ONE, saved_by=world.people["editor"])
    assert store.save(db, world.id, first.definition_id, ONE, saved_by=world.people["editor"], based_on=1).version == 1


def test_a_save_over_a_newer_version_is_refused(world, db):
    first = store.create(db, world.id, ONE, saved_by=world.people["editor"])
    store.save(db, world.id, first.definition_id, TWO, saved_by=world.people["editor"], based_on=1)
    with pytest.raises(store.OutOfDate, match="Version 2 was saved after you opened version 1"):
        store.save(db, world.id, first.definition_id, ONE.replace("1h", "3h"), saved_by=world.people["editor"], based_on=1)


def test_a_name_is_one_workflow(world, db):
    first = store.create(db, world.id, ONE, saved_by=world.people["editor"])
    with pytest.raises(store.NameTaken):
        store.create(db, world.id, TWO, saved_by=world.people["editor"])
    with pytest.raises(BadWorkflow, match="called live"):
        store.save(db, world.id, first.definition_id, ONE.replace("name: live", "name: other"), saved_by=world.people["editor"], based_on=1)


def test_another_workspace_sees_nothing(world, db):
    first = store.create(db, world.id, ONE, saved_by=world.people["editor"])
    with pytest.raises(store.NotFound):
        store.definition(db, uuid.uuid4(), first.definition_id)
    assert store.definitions(db, uuid.uuid4()) == []


def test_an_archived_workflow_starts_nothing(world, db):
    first = store.create(db, world.id, ONE, saved_by=world.people["editor"])
    store.set_archived(db, world.id, first.definition_id, True, by=world.people["admin"])
    assert store.definitions(db, world.id) == [] and len(store.definitions(db, world.id, archived=True)) == 1
    with pytest.raises(start.CannotStart, match="archived"):
        start.start(db, world.id, first.definition_id, FACTS, start.Starter(world.people["editor"], "1"))


def test_files_are_loaded_together_or_not_at_all(world, db):
    store.create(db, world.id, ONE, saved_by=world.people["editor"])
    store.create(db, world.id, ONE.replace("name: live", "name: kept"), saved_by=world.people["editor"])
    new, bad = ONE.replace("name: live", "name: new"), ONE.replace("wait:", "wiat:").replace("name: live", "name: bad")

    good, results = store.load(db, world.id, [("a.yaml", TWO), ("b.yaml", bad), ("c.yaml", new)], saved_by=world.people["admin"], dry_run=False)
    assert not good and next(one for one in results if one.path == "b.yaml").line and len(store.definitions(db, world.id)) == 2

    for dry in (True, False):
        good, results = store.load(db, world.id, [("a.yaml", TWO), ("c.yaml", new)], saved_by=world.people["admin"], dry_run=dry)
        assert good and [(one.name, one.result, one.version) for one in results] == [
            ("live", "changed", 2), ("new", "new", 1), ("kept", "only here", 1)]
        assert len(store.definitions(db, world.id)) == (2 if dry else 3)
    _, again = store.load(db, world.id, [("a.yaml", TWO)], saved_by=world.people["admin"], dry_run=False)
    assert again[0].result == "same"


def test_each_save_has_an_audit_row_with_its_digest(world, db):
    first = store.create(db, world.id, ONE, saved_by=world.people["editor"])
    db.commit()
    rows = db.execute(sa.text("SELECT user_id, details FROM audit_logs WHERE workspace_id = :ws AND action = 'workflow:saved'"),
                      {"ws": world.id}).all()
    assert [(row.user_id, row.details["version"], row.details["digest"]) for row in rows] == [(world.people["editor"], 1, first.digest)]


# --- moving a workspace ---------------------------------------------------------------------------------------------------

def test_a_moved_workflow_does_not_take_the_name_of_one_that_is_here(world, db):
    from services.workspace_move.import_rows import _disambiguate_workspace_uniques, _keep_the_latest_version

    here = store.create(db, world.id, ONE, saved_by=world.people["editor"])
    state, meta = SimpleNamespace(target_workspace_id=str(world.id)), SimpleNamespace(name="workflow_definitions")
    for name, as_it_was in (("live", False), ("another", True)):
        row = {"name": name}
        _disambiguate_workspace_uniques(db, meta, row, state)
        assert (row["name"] == name) is as_it_was and row["name"].startswith(name) and len(row["name"]) <= 63
    store.save(db, world.id, here.definition_id, TWO, saved_by=world.people["editor"], based_on=1)
    row = {"latest_version": 1}
    _keep_the_latest_version(db, meta, here.definition_id, row)
    assert row["latest_version"] == 2


# --- the migration ----------------------------------------------------------------------------------------------------------

PARENT = "prd317_prompt_version_aim_20261223"
REVISIONS = ("prd320_w1_workflows_20261225", "prd320_w2_workflow_drafts_20261225", "prd320_w3_approvals_20261225",
             "prd320_w4_starts_20261225")  # in their order
LATER_REVISIONS = ("prd324_w2_saas_webhooks_20261229",)
MODELS = (WorkflowDefinition, WorkflowVersion, WorkflowRun, WorkflowDraft, WorkflowStandingRule, WorkflowStart, PersonGroups,
          WorkflowWebhookDelivery)
TABLES = [model.__tablename__ for model in MODELS]
_SNAPSHOT = (
    "SELECT table_name, column_name, data_type, character_maximum_length, is_nullable, column_default "
    "FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = ANY(:t)",
    "SELECT tablename, indexname, regexp_replace(indexdef, ' ON [a-z0-9_]+\\\\.', ' ON ') FROM pg_indexes "
    "WHERE schemaname = current_schema() AND tablename = ANY(:t)",
    "SELECT conrelid::regclass::text, pg_get_constraintdef(oid) FROM pg_constraint "
    "WHERE connamespace = current_schema()::regnamespace AND conrelid::regclass::text = ANY(:t)",
)


def _migration(revision):
    path = Path(__file__).resolve().parents[1] / "alembic" / "versions" / f"{revision}.py"
    spec = importlib.util.spec_from_file_location(revision, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def empty(db):
    """A connection in a new schema with only the tables these point at, always rolled back."""
    conn = db.connection()
    conn.execute(sa.text(f"CREATE SCHEMA prd320_{uuid.uuid4().hex[:12]}"))
    schema = conn.execute(sa.text("SELECT nspname FROM pg_namespace WHERE nspname LIKE 'prd320_%' ORDER BY oid DESC LIMIT 1")).scalar()
    conn.execute(sa.text(f"SET LOCAL search_path TO {schema}"))
    for table, kind in (("workspaces", "UUID"), ("users", "INTEGER"), ("orchestration_runs", "UUID")):
        conn.execute(sa.text(f"CREATE TABLE {table} (id {kind} PRIMARY KEY)"))
    conn.execute(sa.text("CREATE TABLE approval_grants (subject_type VARCHAR, details JSONB)"))
    yield conn
    db.rollback()


def _run(conn, step="upgrade"):
    chain = (*REVISIONS, *LATER_REVISIONS)
    with Operations.context(MigrationContext.configure(conn)):
        for revision in chain if step == "upgrade" else chain[::-1]:
            getattr(_migration(revision), step)()


def _schema(conn):
    return [sorted(tuple(map(str, row)) for row in conn.execute(sa.text(sql), {"t": TABLES})) for sql in _SNAPSHOT]


def test_the_migrations_are_one_after_another_and_lead_to_the_one_head():
    revisions = _revisions()
    assert [_migration(one).revision for one in REVISIONS] == list(REVISIONS)
    assert [_parents(revisions[one]) for one in REVISIONS] == [[PARENT], *([one] for one in REVISIONS[:-1])]
    (head,) = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    under_it = [head]
    for one in under_it:  # every revision the head stands on, the head itself among them
        under_it += [parent for parent in _parents(revisions[one]) if parent not in under_it]
    assert REVISIONS[-1] in under_it


def test_the_migrations_build_what_the_models_say(empty):
    Base.metadata.create_all(empty, tables=[model.__table__ for model in MODELS], checkfirst=False)
    by_model = _schema(empty)
    _run(empty)
    assert _schema(empty) == by_model and all(by_model)
    _run(empty, "downgrade")
    assert _schema(empty) == [[], [], []]
    _run(empty)
    _run(empty)
    assert _schema(empty) == by_model
