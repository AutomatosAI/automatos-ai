"""prd293_w1_dead_settings_20261205: the seeded settings nothing reads leave system_settings (PRD-293 US-101).

* The revision chains onto ``prd291_w3_agents_unmapped_columns_20261203`` and sits under the one head: it is
  the head, or an ancestor of it (another revision may chain onto it later; then only the head pins move).
  Both head pins name it.
* Its list is exactly the seed test's list of removed settings (``test_prd293_us101_seed_settings.py``).
* Each row goes by category and key, with bound parameters; the downgrade does nothing.
* On Postgres, inside a transaction rolled back at the end: the upgrade deletes the removed rows and keeps
  every other row, including a removed key's name in another category; a second run deletes nothing; on a
  database holding none of them it changes nothing.
"""
from __future__ import annotations

import ast
import importlib.util
import logging
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from tests.test_prd293_us101_seed_settings import REMOVED

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd293_w1_dead_settings_20261205", "prd291_w3_agents_unmapped_columns_20261203"
MIGRATION = VERSIONS / f"{REVISION}.py"
MIGRATION_LOGGER = "alembic.runtime.migration"
MARK = "prd293-us101-test"
# Rows the upgrade must keep: a kept key in a touched category, and a removed key's name in another one.
KEPT_ROWS = (
    ("general", "memory_store_max_chars"),
    ("system_logging", "log_level"),
    ("api_rate_limiting", "requests_per_window"),
    ("backend_api_keys", "cohere_api_key"),
    ("decision_engine", "timeout_seconds"),
    ("chatbot", "max_tool_iterations"),
)
REMOVED_ROWS = (
    ("general", "deploy_host"),
    ("orchestrator_llm", "timeout_seconds"),
    ("embeddings", "chunk_overlap"),
    ("api_rate_limiting", "enabled"),
    ("llm_cost_audit", "log_every_call"),
    ("coordinator", "task_max_tool_iterations"),
)


def _migration():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    mig = _migration()
    assert (mig.revision, mig.down_revision) == (REVISION, PARENT)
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


def test_the_revision_deletes_exactly_the_removed_settings():
    removed = _migration().REMOVED_SETTINGS
    assert len(removed) == len(set(removed)) == 50
    assert set(removed) == set(REMOVED)


def test_each_row_goes_by_category_and_key_with_bound_parameters():
    mig = _migration()
    assert mig.DELETE_ONE == "DELETE FROM system_settings WHERE category = :category AND key = :key"
    assert "%" not in mig.DELETE_ONE and "{" not in mig.DELETE_ONE


def test_the_downgrade_does_nothing():
    mig = _migration()
    calls: list = []
    mig.op = SimpleNamespace(get_bind=lambda: calls.append("get_bind"), execute=calls.append)
    mig.downgrade()
    assert calls == []


# --------------------------------------------------------------------------- Postgres (CI)


def _insert(db, rows) -> None:
    for category, key in rows:
        db.execute(text(
            "INSERT INTO system_settings (category, key, value, default_value, created_by) "
            "VALUES (:c, :k, 'v', 'v', :m)"), {"c": category, "k": key, "m": MARK})


def _count(db, rows) -> int:
    return sum(db.execute(text(
        "SELECT COUNT(*) FROM system_settings WHERE category = :c AND key = :k"), {"c": c, "k": k}).scalar()
        for c, k in rows)


def _marked(db) -> set:
    rows = db.execute(text("SELECT category, key FROM system_settings WHERE created_by = :m"), {"m": MARK}).all()
    return {(category, key) for category, key in rows}


@pytest.fixture
def run(db_session, caplog):
    """Runs the upgrade on db_session's connection; returns the count it logged."""
    mig = _migration()
    mig.op = SimpleNamespace(get_bind=db_session.connection)
    caplog.set_level(logging.INFO, logger=MIGRATION_LOGGER)

    def _run() -> str:
        caplog.clear()
        mig.upgrade()
        return caplog.text

    return _run


def test_the_upgrade_deletes_the_removed_rows_and_keeps_every_other_row(db_session, run):
    _insert(db_session, KEPT_ROWS + REMOVED_ROWS)

    run()

    assert _count(db_session, REMOVED) == 0
    assert _marked(db_session) == set(KEPT_ROWS)


def test_a_second_run_deletes_nothing(db_session, run):
    _insert(db_session, KEPT_ROWS + REMOVED_ROWS)
    run()

    assert "0 unread setting row(s) deleted" in run()
    assert _marked(db_session) == set(KEPT_ROWS)


def test_a_database_without_the_rows_changes_nothing(db_session, run):
    run()  # whatever an earlier seed left in the test database goes first
    _insert(db_session, KEPT_ROWS)

    assert "0 unread setting row(s) deleted" in run()
    assert _marked(db_session) == set(KEPT_ROWS)
