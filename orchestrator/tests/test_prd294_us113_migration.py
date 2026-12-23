"""prd294_w1_prompt_changes_20261205 (PRD-294 US-113, US-115): the record table, one live version, the usage column.

* The file names its revision; ``scripts/generate_schema_baseline.py`` finds it making
  ``system_prompt_changes`` and, above ``def downgrade``, dropping no table.
* The model declares what the upgrade adds (the table, the partial unique index, ``llm_usage.prompt_versions``),
  so a database ``create_all`` built already has them.
* On Postgres, inside a transaction rolled back at the end: over ``create_all``'s schema the upgrade twice
  changes nothing; from the schema before it (made by the downgrade) with two live versions of one prompt,
  the upgrade leaves the higher-numbered live and the other archived, adds the index (a second live version
  is then refused), the table and the column; a second run changes nothing. The lock timeout is set back.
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

from core.models.core import LLMUsage
from core.models.system_prompts import ONE_LIVE_INDEX, SystemPromptChange, SystemPromptVersion

ORCH = Path(__file__).resolve().parents[1]
REVISION = "prd294_w1_prompt_changes_20261205"
MIGRATION = ORCH / "alembic" / "versions" / f"{REVISION}.py"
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


# --------------------------------------------------------------------------- the file and the model


def test_the_file_names_its_revision_and_the_baseline_reads_it():
    source = MIGRATION.read_text(encoding="utf-8")
    assert f'revision = "{REVISION}"' in source and f"Revision ID: {REVISION}\n" in source
    assert BASELINE_CREATES.findall(source) == ["system_prompt_changes"]
    above = source.split("def downgrade")[0]
    assert BASELINE_DROPS.findall(above) == [] and source.count("def downgrade") == 1


def test_the_models_declare_what_the_upgrade_adds():
    assert SystemPromptChange.__tablename__ == "system_prompt_changes"
    [index] = [i for i in SystemPromptVersion.__table__.indexes if i.name == ONE_LIVE_INDEX]
    assert index.unique and [c.name for c in index.columns] == ["prompt_id"]
    assert str(index.dialect_options["postgresql"]["where"]) == "status = 'active'"
    assert "prompt_versions" in LLMUsage.__table__.columns


# --------------------------------------------------------------------------- Postgres (CI)


def _shape(db) -> dict:
    columns = db.execute(text(
        "SELECT column_name FROM information_schema.columns WHERE table_schema = current_schema() "
        "AND table_name = 'llm_usage' AND column_name = 'prompt_versions'")).all()
    index = db.execute(text("SELECT indexdef FROM pg_indexes WHERE indexname = :n"), {"n": ONE_LIVE_INDEX}).all()
    table = db.execute(text("SELECT to_regclass('system_prompt_changes') IS NOT NULL")).scalar()
    return {"column": len(columns), "index": [row[0] for row in index], "table": table}


def _prompt(db, live_numbers) -> str:
    prompt_id = str(uuid.uuid4())
    db.execute(text(
        "INSERT INTO system_prompts (id, slug, display_name, category, is_active, created_at, updated_at) "
        "VALUES (CAST(:i AS uuid), :s, 'Two live', 'general', true, now(), now())"),
        {"i": prompt_id, "s": f"two-live-{prompt_id[:8]}"})
    for number in (1, 2, 3):
        db.execute(text(
            "INSERT INTO system_prompt_versions (id, prompt_id, version_number, content, status, created_at) "
            "VALUES (CAST(:v AS uuid), CAST(:i AS uuid), :n, 'Text', :s, now())"),
            {"v": str(uuid.uuid4()), "i": prompt_id, "n": number,
             "s": "active" if number in live_numbers else "draft"})
    return prompt_id


def _states(db, prompt_id) -> list:
    return [tuple(row) for row in db.execute(text(
        "SELECT version_number, status FROM system_prompt_versions WHERE prompt_id = CAST(:i AS uuid) "
        "ORDER BY version_number"), {"i": prompt_id})]


def _lock_timeout_is_the_default(db) -> bool:
    setting, default = db.execute(text(
        "SELECT setting, reset_val FROM pg_settings WHERE name = 'lock_timeout'")).one()
    return setting == default


def test_over_create_all_the_upgrade_twice_changes_nothing(db_session):
    module = _module(db_session.connection())
    prompt_id = _prompt(db_session, live_numbers={3})
    before = _shape(db_session)
    assert before["column"] == 1 and before["table"] is True and len(before["index"]) == 1

    module.upgrade()
    module.upgrade()

    assert _shape(db_session) == before
    assert _states(db_session, prompt_id) == [(1, "draft"), (2, "draft"), (3, "active")]
    assert _lock_timeout_is_the_default(db_session)


def test_from_two_live_versions_the_upgrade_keeps_the_highest_and_builds_the_rest(db_session):
    module = _module(db_session.connection())
    built = _shape(db_session)
    module.downgrade()
    assert _shape(db_session) == {"column": 0, "index": [], "table": False}
    prompt_id = _prompt(db_session, live_numbers={1, 3})

    module.upgrade()
    assert _states(db_session, prompt_id) == [(1, "archived"), (2, "draft"), (3, "active")]
    assert _shape(db_session) == built
    module.upgrade()
    assert _states(db_session, prompt_id) == [(1, "archived"), (2, "draft"), (3, "active")]
    assert _lock_timeout_is_the_default(db_session)

    with pytest.raises(IntegrityError):
        db_session.execute(text(
            "UPDATE system_prompt_versions SET status = 'active' "
            "WHERE prompt_id = CAST(:i AS uuid) AND version_number = 2"), {"i": prompt_id})
