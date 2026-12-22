"""prd294_w2_test_cases_20261205 (PRD-294 US-201): a prompt's test cases and test runs.

* The file names its revision, chains onto Wave 1's, and ``scripts/generate_schema_baseline.py`` finds it
  making both tables and, above ``def downgrade``, dropping none.
* The models declare what the upgrade adds (both tables, their indexes, the "at least one check" rule, a
  run's finished time and why it failed, one queued or running run per prompt, the change row's
  ``without_test``), so a database ``create_all`` built already has them; the run's states are named
  constants.
* On Postgres, inside a transaction rolled back at the end: over ``create_all``'s schema the upgrade twice
  changes nothing; from the schema before it (made by the downgrade) the upgrade builds the same tables,
  indexes, check and column, and a second run changes nothing. The lock timeout is set back. A case with no
  check is refused by the database, and a second case of one name in a prompt too; so is a second queued or
  running run of a prompt, beside any number of finished ones.
"""
from __future__ import annotations

import importlib.util
import re
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from core.models.system_prompts import (
    CASE_HAS_A_CHECK,
    CASE_NAME_INDEX,
    CASE_SEEDED_AS_INDEX,
    RUN_ACTIVE_SQL,
    RUN_DONE,
    RUN_FAILED,
    RUN_ONE_ACTIVE_INDEX,
    RUN_QUEUED,
    RUN_RUNNING,
    RUN_STATES,
    SystemPromptChange,
    SystemPromptTestCase,
    SystemPromptTestRun,
)

ORCH = Path(__file__).resolve().parents[1]
REVISION = "prd294_w2_test_cases_20261205"
MIGRATION = ORCH / "alembic" / "versions" / f"{REVISION}.py"
TABLES = ("system_prompt_test_cases", "system_prompt_test_runs")
# scripts/generate_schema_baseline.py's two patterns (``_created_by``, ``_final_state_dropped``).
BASELINE_CREATES = re.compile(r"CREATE TABLE\s+(?:IF NOT EXISTS\s+)?[\"']?([A-Za-z_]\w*)", re.I)
BASELINE_DROPS = re.compile(
    r"op\.drop_table\(\s*['\"]([A-Za-z_]\w*)['\"]|DROP TABLE\s+(?:IF EXISTS\s+)?[\"']?([A-Za-z_]\w*)", re.I)


def _module(bind):
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.op = SimpleNamespace(get_bind=lambda: bind)
    return module


# --------------------------------------------------------------------------- the file and the models


def test_the_file_names_its_revision_chains_onto_wave_1_and_the_baseline_reads_it():
    source = MIGRATION.read_text(encoding="utf-8")
    assert f'revision = "{REVISION}"' in source and f"Revision ID: {REVISION}\n" in source
    assert 'down_revision = "prd294_w1_prompt_changes_20261205"' in source
    assert BASELINE_CREATES.findall(source) == list(TABLES)
    above = source.split("def downgrade")[0]
    assert BASELINE_DROPS.findall(above) == [] and source.count("def downgrade") == 1


def test_the_models_declare_what_the_upgrade_adds():
    cases = SystemPromptTestCase.__table__
    assert {"prompt_id", "name", "input", "must_contain", "must_not_contain", "expectation", "seeded_as",
            "created_by", "created_at", "updated_at", "deleted_at"} <= set(cases.columns.keys())
    indexes = {index.name: index for index in cases.indexes}
    assert [c.name for c in indexes[CASE_NAME_INDEX].columns] == ["prompt_id", "name"]
    assert str(indexes[CASE_NAME_INDEX].dialect_options["postgresql"]["where"]) == "deleted_at IS NULL"
    assert [c.name for c in indexes[CASE_SEEDED_AS_INDEX].columns] == ["prompt_id", "seeded_as"]
    assert indexes[CASE_NAME_INDEX].unique and indexes[CASE_SEEDED_AS_INDEX].unique
    assert CASE_HAS_A_CHECK in {constraint.name for constraint in cases.constraints}

    runs = SystemPromptTestRun.__table__
    assert {"prompt_id", "draft_version_id", "live_version_id", "route_service", "route_provider", "route_model",
            "started_by", "started_at", "state", "cases_run", "answers_changed", "draft_passed", "draft_failed",
            "live_passed", "live_failed", "total_cost", "results", "finished_at",
            "error"} == set(runs.columns.keys()) - {"id"}
    assert sorted(tuple(c.name for c in index.columns) for index in runs.indexes) == [
        ("draft_version_id",), ("prompt_id",), ("prompt_id",)]
    [one_active] = [index for index in runs.indexes if index.name == RUN_ONE_ACTIVE_INDEX]
    assert one_active.unique and str(one_active.dialect_options["postgresql"]["where"]) == RUN_ACTIVE_SQL
    assert RUN_STATES == (RUN_QUEUED, RUN_RUNNING, RUN_DONE, RUN_FAILED)
    assert "without_test" in SystemPromptChange.__table__.columns


# --------------------------------------------------------------------------- Postgres (CI)


def _shape(db) -> dict:
    columns = {table: [row[0] for row in db.execute(text(
        "SELECT column_name FROM information_schema.columns WHERE table_schema = current_schema() "
        "AND table_name = :t ORDER BY column_name"), {"t": table})] for table in TABLES}
    indexes = sorted(tuple(row) for row in db.execute(text(
        "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = current_schema() "
        "AND tablename IN ('system_prompt_test_cases', 'system_prompt_test_runs') "
        "AND indexname NOT LIKE '%\\_pkey'")))
    checks = [row[0] for row in db.execute(text(
        "SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = :n"), {"n": CASE_HAS_A_CHECK})]
    without_test = [tuple(row) for row in db.execute(text(
        "SELECT data_type, is_nullable, column_default FROM information_schema.columns "
        "WHERE table_schema = current_schema() AND table_name = 'system_prompt_changes' "
        "AND column_name = 'without_test'"))]
    return {"columns": columns, "indexes": indexes, "checks": checks, "without_test": without_test}


def _lock_timeout_is_the_default(db) -> bool:
    setting, default = db.execute(text(
        "SELECT setting, reset_val FROM pg_settings WHERE name = 'lock_timeout'")).one()
    return setting == default


def _prompt(db) -> str:
    prompt_id = str(uuid.uuid4())
    db.execute(text(
        "INSERT INTO system_prompts (id, slug, display_name, category, is_active, created_at, updated_at) "
        "VALUES (CAST(:i AS uuid), :s, 'Cases', 'general', true, now(), now())"),
        {"i": prompt_id, "s": f"cases-{prompt_id[:8]}"})
    return prompt_id


def _case(db, prompt_id, name, must_contain="[\"Hello\"]"):
    db.execute(text(
        "INSERT INTO system_prompt_test_cases (id, prompt_id, name, must_contain, created_at, updated_at) "
        "VALUES (CAST(:c AS uuid), CAST(:i AS uuid), :n, CAST(:m AS jsonb), now(), now())"),
        {"c": str(uuid.uuid4()), "i": prompt_id, "n": name, "m": must_contain})


def test_over_create_all_the_upgrade_twice_changes_nothing(db_session):
    module = _module(db_session.connection())
    before = _shape(db_session)
    assert all(before["columns"].values()) and len(before["indexes"]) == 6 and len(before["checks"]) == 1
    assert {"finished_at", "error"} <= set(before["columns"]["system_prompt_test_runs"])
    assert before["without_test"] == [("boolean", "NO", "false")]

    module.upgrade()
    module.upgrade()

    assert _shape(db_session) == before
    assert _lock_timeout_is_the_default(db_session)


def test_from_the_schema_before_the_upgrade_builds_the_same_tables_and_rules(db_session):
    module = _module(db_session.connection())
    built = _shape(db_session)
    module.downgrade()
    assert _shape(db_session) == {"columns": {table: [] for table in TABLES}, "indexes": [], "checks": [],
                                  "without_test": []}

    module.upgrade()
    assert _shape(db_session) == built
    module.upgrade()
    assert _shape(db_session) == built
    assert _lock_timeout_is_the_default(db_session)

    prompt_id = _prompt(db_session)
    _case(db_session, prompt_id, "Greets")
    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            _case(db_session, prompt_id, "Greets")
    with pytest.raises(IntegrityError):
        _case(db_session, prompt_id, "Checks nothing", must_contain="[]")


def _version(db, prompt_id) -> str:
    version_id = str(uuid.uuid4())
    db.execute(text(
        "INSERT INTO system_prompt_versions (id, prompt_id, version_number, content, status, created_at) "
        "VALUES (CAST(:v AS uuid), CAST(:i AS uuid), 1, 'Text', 'draft', now())"), {"v": version_id, "i": prompt_id})
    return version_id


def _run(db, prompt_id, version_id, state):
    db.execute(text(
        "INSERT INTO system_prompt_test_runs (id, prompt_id, draft_version_id, route_service, started_at, state, "
        "cases_run, answers_changed, draft_passed, draft_failed, live_passed, live_failed, total_cost) "
        "VALUES (gen_random_uuid(), CAST(:i AS uuid), CAST(:v AS uuid), 'planner', now(), :s, 0, 0, 0, 0, 0, 0, 0)"),
        {"i": prompt_id, "v": version_id, "s": state})


def test_from_the_schema_before_a_prompt_holds_one_queued_or_running_run_at_a_time(db_session):
    module = _module(db_session.connection())
    module.downgrade()
    module.upgrade()
    prompt_id = _prompt(db_session)
    version_id = _version(db_session, prompt_id)
    for state in (RUN_DONE, RUN_FAILED, RUN_DONE, RUN_QUEUED):
        _run(db_session, prompt_id, version_id, state)
    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            _run(db_session, prompt_id, version_id, RUN_RUNNING)
    assert db_session.execute(text(
        "SELECT without_test FROM system_prompt_changes LIMIT 0")).all() == []
