"""prd293_w1_setting_set_by_20261205: a setting records when a person last set it, and who (PRD-293 US-109).

* The revision chains onto ``prd293_w1_dead_settings_20261205`` and sits under the one head; both head pins
  name it.
* ``system_settings`` gains ``set_at`` (with time zone) and ``set_by`` (integer), both nullable, with
  ``ADD COLUMN IF NOT EXISTS``, as the model declares them; the upgrade bounds its wait for a lock and sets
  it back as its last statement. The downgrade drops only those two columns, with ``IF EXISTS``.
* On Postgres, inside a transaction rolled back at the end: the back-fill gives ``set_at = updated_at`` only
  to a row whose value differs from its default, never ``set_by``; a second run changes nothing; the
  downgrade then the upgrade puts both columns back.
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
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

import core.models  # noqa: F401  (registers every table on Base)
from core.models.system_settings import SystemSetting

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd293_w1_setting_set_by_20261205", "prd293_w1_dead_settings_20261205"
MIGRATION = VERSIONS / f"{REVISION}.py"
COLUMNS = ("set_at", "set_by")
SET_TIMEOUT = "SET LOCAL lock_timeout = '10s';"
DEFAULT_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"
MARK = "prd293-us109-test"
UPDATED_AT = "2026-11-01 09:30:00+00"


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


def _ancestors(revisions: dict, revision: str) -> set:
    seen, todo = set(), [revision]
    while todo:
        for parent in _parents(revisions.get(todo.pop())):
            if parent not in seen:
                seen.add(parent)
                todo.append(parent)
    return seen


# --------------------------------------------------------------------------- the file


def test_the_revision_chains_onto_the_dead_settings_revision_and_sits_under_the_one_head():
    module = _module()
    assert (module.revision, module.down_revision) == (REVISION, PARENT)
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


def test_the_upgrade_bounds_its_wait_adds_both_columns_if_missing_and_back_fills():
    assert _statements("upgrade") == [
        SET_TIMEOUT,
        "ALTER TABLE system_settings ADD COLUMN IF NOT EXISTS set_at TIMESTAMP WITH TIME ZONE;",
        "ALTER TABLE system_settings ADD COLUMN IF NOT EXISTS set_by INTEGER;",
        "UPDATE system_settings SET set_at = updated_at WHERE set_at IS NULL AND value <> default_value;",
        DEFAULT_TIMEOUT,
    ]


def test_the_downgrade_drops_only_the_two_columns():
    assert _statements("downgrade") == [
        "ALTER TABLE system_settings DROP COLUMN IF EXISTS set_at;",
        "ALTER TABLE system_settings DROP COLUMN IF EXISTS set_by;",
    ]


def test_the_model_declares_what_the_upgrade_adds():
    ddl = str(CreateTable(SystemSetting.__table__).compile(dialect=postgresql.dialect()))
    assert "set_at TIMESTAMP WITH TIME ZONE," in ddl and "set_by INTEGER," in ddl
    assert all(SystemSetting.__table__.c[column].nullable for column in COLUMNS)


def test_no_statement_has_a_bind_parameter_or_a_percent_sign():
    """``op.execute`` reads a string as ``text()``: ``:word`` would be a parameter, ``%`` is doubled."""
    for statement in _statements("upgrade") + _statements("downgrade"):
        assert not re.search(r"(?<![:\w]):\w", statement) and "%" not in statement


# --------------------------------------------------------------------------- Postgres (CI)


@pytest.fixture
def pg(db_session):
    """The table ``create_all`` built, with three marked rows; rolled back with ``db_session``."""
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    for key, value, default in (("changed", "mine", "seeded"), ("at_default", "seeded", "seeded"),
                                ("no_default", "mine", None)):
        db_session.execute(text(
            "INSERT INTO system_settings (category, key, value, default_value, created_by, updated_at) "
            "VALUES (:c, :k, :v, :d, :m, CAST(:u AS timestamptz))"),
            {"c": MARK, "k": key, "v": value, "d": default, "m": MARK, "u": UPDATED_AT})
    return SimpleNamespace(db=db_session)


def _run(db, step: str) -> None:
    module = _module()
    module.op = SimpleNamespace(execute=lambda sql: db.execute(text(sql)))
    getattr(module, step)()


def _columns(db) -> set:
    return set(db.execute(text("SELECT column_name FROM information_schema.columns "
                               "WHERE table_schema = 'public' AND table_name = 'system_settings'")).scalars())


def _marks(db) -> dict:
    rows = db.execute(text(
        "SELECT key, set_at = updated_at AS from_updated, set_at IS NULL AS unset, set_by "
        "FROM system_settings WHERE category = :c"), {"c": MARK}).all()
    return {key: ("updated_at" if from_updated else None if unset else "other", set_by)
            for key, from_updated, unset, set_by in rows}


def test_the_back_fill_marks_only_a_row_that_differs_from_its_default(pg):
    _run(pg.db, "upgrade")

    assert _marks(pg.db) == {"changed": ("updated_at", None), "at_default": (None, None),
                             "no_default": (None, None)}


def test_a_second_run_changes_nothing(pg):
    _run(pg.db, "upgrade")
    pg.db.execute(text("UPDATE system_settings SET set_at = now(), set_by = 7 WHERE category = :c AND key = 'changed'"),
                  {"c": MARK})
    before = _marks(pg.db)

    _run(pg.db, "upgrade")

    assert _marks(pg.db) == before == {"changed": ("other", 7), "at_default": (None, None),
                                       "no_default": (None, None)}
    assert set(COLUMNS) <= _columns(pg.db)


def test_after_the_upgrade_lock_timeout_is_back_to_its_default(pg):
    _run(pg.db, "upgrade")
    setting, default = pg.db.execute(text(
        "SELECT setting, reset_val FROM pg_settings WHERE name = 'lock_timeout'")).one()
    assert setting == default


def test_the_downgrade_drops_both_columns_and_the_upgrade_adds_and_back_fills_them_again(pg):
    assert set(COLUMNS) <= _columns(pg.db)  # create_all built them

    _run(pg.db, "downgrade")
    assert not set(COLUMNS) & _columns(pg.db)

    _run(pg.db, "upgrade")
    assert set(COLUMNS) <= _columns(pg.db)
    assert _marks(pg.db)["changed"] == ("updated_at", None)
