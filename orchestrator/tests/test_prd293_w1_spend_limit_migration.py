"""prd293_w1_spend_limit_20261205: ``daily_budget_alert_usd`` leaves system_settings, a chosen value kept (PRD-293 US-110).

* The revision chains onto ``prd293_w1_setting_set_by_20261205`` and sits under the one head; both head
  pins name it.
* Every statement uses bound parameters; the downgrade does nothing.
* The seeded value is recognised as a number, in each of its spellings; ``nan`` and ``inf`` are not chosen.
* On Postgres, inside a transaction rolled back at the end: a chosen value (50) is copied to
  ``spend_ceiling_usd`` with who set it and when; the seeded 20 is not; an existing ``spend_ceiling_usd`` that holds a number is
  kept, one that is empty takes the chosen value; the old row is deleted in every case; a second run
  changes nothing; a database without the rows changes nothing.
"""
from __future__ import annotations

import importlib.util
import logging
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from tests.test_prd293_w1_dead_settings_migration import ORCH, VERSIONS, _ancestors, _parents, _revisions

REVISION, PARENT = "prd293_w1_spend_limit_20261205", "prd293_w1_setting_set_by_20261205"
MIGRATION = VERSIONS / f"{REVISION}.py"
MIGRATION_LOGGER = "alembic.runtime.migration"
CATEGORY, OLD_KEY, LIMIT_KEY = "llm_cost_audit", "daily_budget_alert_usd", "spend_ceiling_usd"
MARK = "prd293-us110-test"
SEEDED_SPELLINGS = ("20", "20.0", "20.00", " 20.00 ")


def _migration():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def test_every_statement_uses_bound_parameters():
    mig = _migration()
    for statement in (mig.SELECT_ROWS, mig.INSERT_LIMIT, mig.UPDATE_VALUE, mig.DELETE_ROWS):
        assert "%" not in statement and "{" not in statement
    assert ":category" in mig.DELETE_ROWS and ":key" in mig.DELETE_ROWS
    assert (mig.CATEGORY, mig.OLD_KEY, mig.LIMIT_KEY) == (CATEGORY, OLD_KEY, LIMIT_KEY)


@pytest.mark.parametrize("value", SEEDED_SPELLINGS)
def test_the_seeded_value_in_any_spelling_is_not_a_chosen_one(value):
    assert _migration()._chosen(value) is False


@pytest.mark.parametrize("value, chosen", [("50", True), ("0", True), ("20.5", True), ("", False),
                                           (None, False), ("off", False)])
def test_a_chosen_value_is_a_number_other_than_the_seeded_one(value, chosen):
    assert _migration()._chosen(value) is chosen


@pytest.mark.parametrize("value", ["nan", "NaN", "inf", "-inf", "Infinity", "1e400"])
def test_a_value_that_is_not_a_finite_number_is_not_chosen(value):
    assert _migration()._chosen(value) is False


def test_the_downgrade_does_nothing():
    mig = _migration()
    calls: list = []
    mig.op = SimpleNamespace(get_bind=lambda: calls.append("get_bind"), execute=calls.append)
    mig.downgrade()
    assert calls == []


# --------------------------------------------------------------------------- Postgres (CI)


def _put(db, key: str, value) -> None:
    db.execute(text(
        "INSERT INTO system_settings (category, key, value, default_value, value_type, is_sensitive, "
        "is_required, created_by) VALUES (:c, :k, :v, :v, 'number', false, false, :m)"),
        {"c": CATEGORY, "k": key, "v": value, "m": MARK})


def _mark_set(db, key: str, user_pk: int) -> None:
    db.execute(text("UPDATE system_settings SET set_at = NOW(), set_by = :u WHERE category = :c AND key = :k"),
               {"u": user_pk, "c": CATEGORY, "k": key})


def _set_by(db, key: str) -> tuple:
    row = db.execute(text("SELECT set_at, set_by FROM system_settings WHERE category = :c AND key = :k"),
                     {"c": CATEGORY, "k": key}).one()
    return row[0] is not None, row[1]


def _values(db, key: str) -> list:
    return [row[0] for row in db.execute(text(
        "SELECT value FROM system_settings WHERE category = :c AND key = :k ORDER BY id"),
        {"c": CATEGORY, "k": key}).all()]


@pytest.fixture
def run(db_session, caplog):
    """Clears both keys (whatever an earlier seed left goes first), then returns a runner that
    upgrades on db_session's connection and answers what it logged."""
    db_session.execute(text("DELETE FROM system_settings WHERE category = :c AND key IN (:a, :b)"),
                       {"c": CATEGORY, "a": OLD_KEY, "b": LIMIT_KEY})
    mig = _migration()
    mig.op = SimpleNamespace(get_bind=db_session.connection)
    caplog.set_level(logging.INFO, logger=MIGRATION_LOGGER)

    def _run() -> str:
        caplog.clear()
        mig.upgrade()
        return caplog.text

    return _run


def test_a_chosen_value_is_carried_to_the_limit_and_the_old_row_goes(db_session, run):
    _put(db_session, OLD_KEY, "50")
    _mark_set(db_session, OLD_KEY, 7)

    assert "1 chosen limit(s) carried over, 1 old row(s) deleted" in run()

    assert _values(db_session, LIMIT_KEY) == ["50"]
    assert _values(db_session, OLD_KEY) == []
    assert _set_by(db_session, LIMIT_KEY) == (True, 7)
    default = db_session.execute(text(
        "SELECT default_value FROM system_settings WHERE category = :c AND key = :k"),
        {"c": CATEGORY, "k": LIMIT_KEY}).scalar()
    assert default == ""


@pytest.mark.parametrize("value", SEEDED_SPELLINGS)
def test_the_seeded_value_is_not_carried(db_session, run, value):
    _put(db_session, OLD_KEY, value)

    assert "0 chosen limit(s) carried over, 1 old row(s) deleted" in run()

    assert _values(db_session, LIMIT_KEY) == []
    assert _values(db_session, OLD_KEY) == []


def test_a_limit_that_holds_a_number_is_kept(db_session, run):
    _put(db_session, LIMIT_KEY, "75")
    _put(db_session, OLD_KEY, "50")

    run()

    assert _values(db_session, LIMIT_KEY) == ["75"]
    assert _values(db_session, OLD_KEY) == []


def test_an_empty_limit_takes_the_chosen_value(db_session, run):
    _put(db_session, LIMIT_KEY, "")
    _put(db_session, OLD_KEY, "50")
    _mark_set(db_session, OLD_KEY, 7)

    run()

    assert _values(db_session, LIMIT_KEY) == ["50"]
    assert _values(db_session, OLD_KEY) == []
    assert _set_by(db_session, LIMIT_KEY) == (True, 7)


def test_a_second_run_changes_nothing(db_session, run):
    _put(db_session, OLD_KEY, "50")
    run()

    assert "0 chosen limit(s) carried over, 0 old row(s) deleted" in run()
    assert _values(db_session, LIMIT_KEY) == ["50"]
    assert _values(db_session, OLD_KEY) == []


def test_a_database_without_the_rows_changes_nothing(db_session, run):
    assert "0 chosen limit(s) carried over, 0 old row(s) deleted" in run()
    assert _values(db_session, LIMIT_KEY) == []
