"""prd293_w2_limit_keys_20261205: the request limits start unset under their new names (PRD-293 US-202).

* The revision chains onto ``prd293_w2_sampling_rows_20261205`` and sits under the one head; both head
  pins name it.
* Every statement uses bound parameters; the downgrade does nothing.
* On Postgres (a database ``create_all`` built), inside a transaction rolled back at the end, run twice:
  the old rows go, whatever they held; a row under a new name is put back to its default and set by
  nobody; afterwards no request limit applies (read through the settings resolver) and no limit row is
  set here. A daily spend limit that holds a number is marked set here, so it is kept; an empty one is
  not. A stored log level is put back to its default and set by nobody, so ``LOG_LEVEL`` or the default
  decides the level; one that differs from its default is named in one info line first (also checked
  without a database). A second run changes nothing.
"""
from __future__ import annotations

import importlib.util
import logging
import uuid
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from config import config
from core.auth.request_limit_sync import RequestLimitSync
from core.auth.request_limits import (
    keep_limit_rows,
    limit_applies,
    requests_per_minute,
    server_key_requests_per_minute,
)
from core.monitoring.log_level_sync import current_level_setting
from core.settings_register import resolver
from tests.test_prd293_w1_dead_settings_migration import ORCH, VERSIONS, _ancestors, _parents, _revisions

REVISION, PARENT = "prd293_w2_limit_keys_20261205", "prd293_w2_sampling_rows_20261205"
MIGRATION = VERSIONS / f"{REVISION}.py"
MIGRATION_LOGGER = "alembic.runtime.migration"
LIMITS, SPEND = "api_rate_limiting", "llm_cost_audit"
OLD_KEYS = ("requests_per_window", "window_seconds")
NEW_KEYS = ("requests_per_minute", "server_key_requests_per_minute")
SPEND_KEY = "spend_ceiling_usd"
LOGGING, LOG_KEY = "system_logging", "log_level"
TWINS = ("APP_RATE_LIMIT_PER_MINUTE", "SERVER_KEY_REQUESTS_PER_MINUTE", "SPEND_CEILING_USD", "LOG_LEVEL")
MARK = "prd293-us202-migration-test"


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
    for statement in (mig.DELETE_ROWS, mig.CLEAR_SET, mig.UNMARKED_ROWS, mig.MARK_SET, mig.STORED_LEVELS):
        assert "%" not in statement and "{" not in statement
    for statement in (mig.DELETE_ROWS, mig.CLEAR_SET, mig.UNMARKED_ROWS, mig.STORED_LEVELS):
        assert ":category" in statement and ":key" in statement
    assert (mig.OLD_KEYS, mig.NEW_KEYS, mig.SPEND_KEY) == (OLD_KEYS, NEW_KEYS, SPEND_KEY)


def test_the_downgrade_does_nothing():
    mig = _migration()
    calls: list = []
    mig.op = SimpleNamespace(get_bind=lambda: calls.append("get_bind"), execute=calls.append)
    mig.downgrade()
    assert calls == []


class _LevelBind:
    """A connection answering the stored log level rows, ``(value, default_value)``, and recording each ask."""

    def __init__(self, rows) -> None:
        self.rows = rows
        self.asked: list = []

    def execute(self, statement, params):
        self.asked.append(params)
        return SimpleNamespace(fetchall=lambda: self.rows)


def _level_lines(caplog) -> list:
    return [r.getMessage() for r in caplog.records
            if r.name == MIGRATION_LOGGER and "held the log level" in r.getMessage()]


def test_a_stored_level_that_differs_from_its_default_is_named_before_it_is_reset(caplog):
    caplog.set_level(logging.INFO, logger=MIGRATION_LOGGER)
    bind = _LevelBind([("DEBUG", "INFO")])
    _migration()._name_stored_levels(bind)
    (line,) = _level_lines(caplog)
    assert "system_logging.log_level" in line and "'DEBUG'" in line and "'INFO'" in line
    assert bind.asked == [{"category": LOGGING, "key": LOG_KEY}]


@pytest.mark.parametrize("rows", [[], [("INFO", "INFO")], [("", "INFO")], [(None, "INFO")]])
def test_no_line_when_no_level_is_stored_or_it_is_the_default(caplog, rows):
    caplog.set_level(logging.INFO, logger=MIGRATION_LOGGER)
    _migration()._name_stored_levels(_LevelBind(rows))
    assert _level_lines(caplog) == []


@pytest.mark.parametrize("value, number", [("25", True), ("0", True), (" 12.50 ", True), ("", False),
                                           (None, False), ("twenty", False), ("nan", False), ("inf", False)])
def test_a_spend_limit_is_kept_only_when_it_holds_a_number(value, number):
    assert _migration()._is_number(value) is number


# --------------------------------------------------------------------------- Postgres (CI)


def _put(db, category: str, key: str, value, *, set_by=None) -> None:
    """A row as a person left it: set here (with who) when ``set_by`` is given, else seeded."""
    db.execute(text(
        "INSERT INTO system_settings (category, key, value, default_value, value_type, is_sensitive, "
        "is_required, created_by, set_at, set_by) VALUES (:c, :k, :v, :d, 'number', false, false, :m, "
        "CASE WHEN CAST(:u AS integer) IS NULL THEN NULL ELSE NOW() END, :u)"),
        {"c": category, "k": key, "v": value, "d": "60", "m": MARK, "u": set_by})


def _rows(db, category: str, key: str) -> list:
    return [tuple(row) for row in db.execute(text(
        "SELECT value, set_at IS NOT NULL, set_by FROM system_settings WHERE category = :c AND key = :k ORDER BY id"),
        {"c": category, "k": key}).all()]


@pytest.fixture
def run(db_session, caplog, monkeypatch):
    """Clears every key the revision touches (whatever an earlier seed left goes first), points the settings
    resolver at db_session, and returns a runner that upgrades on db_session's connection and answers what
    it logged. No environment twin is set and the policy plane is off."""
    for category, keys in ((LIMITS, OLD_KEYS + NEW_KEYS), (SPEND, (SPEND_KEY,)), (LOGGING, (LOG_KEY,))):
        for key in keys:
            db_session.execute(text("DELETE FROM system_settings WHERE category = :c AND key = :k"),
                               {"c": category, "k": key})
    for name in TWINS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "LOG_LEVEL", "")
    monkeypatch.setattr(config, "POLICY_PLANE_ENABLED", False)
    monkeypatch.setattr(config, "SETTINGS_ENVIRONMENT_LOCK", False)
    monkeypatch.setattr(resolver, "_session_scope", lambda: nullcontext(db_session))
    mig = _migration()
    mig.op = SimpleNamespace(get_bind=db_session.connection)
    caplog.set_level(logging.INFO, logger=MIGRATION_LOGGER)
    resolver.forget()
    keep_limit_rows({})

    def _run() -> str:
        caplog.clear()
        mig.upgrade()
        resolver.forget()
        assert RequestLimitSync().tick() is True  # the request limits' refresher reads the rows the revision left
        return caplog.text

    yield _run
    resolver.forget()
    keep_limit_rows({})


def test_old_values_never_start_limiting_and_no_row_is_set_here(db_session, run, monkeypatch):
    monkeypatch.setattr(config, "SERVER_KEY_REQUESTS_PER_MINUTE", 600)
    _put(db_session, LIMITS, "requests_per_window", "5", set_by=7)  # a changed value nothing ever read
    _put(db_session, LIMITS, "window_seconds", "1", set_by=7)
    _put(db_session, LIMITS, "requests_per_minute", "40", set_by=7)  # a seed wrote it, then somebody set it

    assert "2 old limit row(s) deleted, 1 limit row(s) put back" in run()

    for key in OLD_KEYS:
        assert _rows(db_session, LIMITS, key) == []
    assert _rows(db_session, LIMITS, "requests_per_minute") == [("60", False, None)]
    assert limit_applies() is False
    assert requests_per_minute() == 60  # the row's default, not the 40 or the 5 somebody stored
    assert server_key_requests_per_minute() == 600  # no row: the configured ceiling


def test_a_spend_limit_that_holds_a_number_is_kept_as_set_here(db_session, run):
    _put(db_session, SPEND, SPEND_KEY, "25")

    assert "1 spend limit(s) kept" in run()
    assert _rows(db_session, SPEND, SPEND_KEY) == [("25", True, None)]
    assert resolver.source_of(SPEND, SPEND_KEY) == resolver.SOURCE_HERE


@pytest.mark.parametrize("value", ["", "twenty"])
def test_a_spend_limit_that_holds_no_number_is_left_unset(db_session, run, value):
    _put(db_session, SPEND, SPEND_KEY, value)

    assert "0 spend limit(s) kept" in run()
    assert _rows(db_session, SPEND, SPEND_KEY) == [(value, False, None)]


def test_a_second_run_changes_nothing(db_session, run):
    _put(db_session, LIMITS, "requests_per_window", "5", set_by=7)
    _put(db_session, LIMITS, "server_key_requests_per_minute", "60", set_by=7)
    _put(db_session, SPEND, SPEND_KEY, "25")
    run()

    assert "0 old limit row(s) deleted, 0 limit row(s) put back, 0 spend limit(s) kept" in run()
    assert _rows(db_session, LIMITS, "server_key_requests_per_minute") == [("60", False, None)]
    assert _rows(db_session, SPEND, SPEND_KEY) == [("25", True, None)]


def test_a_database_without_the_rows_changes_nothing(db_session, run):
    assert "0 old limit row(s) deleted, 0 limit row(s) put back, 0 spend limit(s) kept" in run()
    assert limit_applies() is False


# --------------------------------------------------------------------------- the log level


def _put_level(db, value: str, *, set_here: bool) -> None:
    """The log level row: ``value`` over the default ``INFO``, marked as set here when ``set_here``."""
    db.execute(text(
        "INSERT INTO system_settings (category, key, value, default_value, value_type, is_sensitive, "
        "is_required, created_by, set_at) VALUES (:c, :k, :v, 'INFO', 'string', false, false, :m, "
        "CASE WHEN CAST(:here AS boolean) THEN NOW() ELSE NULL END)"),
        {"c": LOGGING, "k": LOG_KEY, "v": value, "m": MARK, "here": set_here})


def test_the_revision_names_the_log_level_and_the_one_statement_it_runs_on_it():
    mig = _migration()
    assert (mig.LOG_CATEGORY, mig.LOG_KEYS) == (LOGGING, (LOG_KEY,))


@pytest.mark.parametrize("set_here", [True, False])
def test_a_stored_level_is_put_back_and_the_environment_or_the_default_still_decides(
    db_session, run, monkeypatch, set_here,
):
    _put_level(db_session, "DEBUG", set_here=set_here)

    logged = run()
    assert "1 log level(s) put back" in logged
    assert "held the log level 'DEBUG', which never applied; it is reset to its default 'INFO'" in logged

    assert _rows(db_session, LOGGING, LOG_KEY) == [("INFO", False, None)]
    assert current_level_setting() == "INFO"
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    monkeypatch.setattr(config, "LOG_LEVEL", "WARNING")
    resolver.forget()
    assert current_level_setting() == "WARNING"


def test_a_level_at_its_default_is_left_and_a_second_run_changes_nothing(db_session, run):
    _put_level(db_session, "INFO", set_here=False)
    assert "0 log level(s) put back" in run()

    marked = db_session.execute(text(
        "UPDATE system_settings SET value = 'ERROR', set_at = NOW() WHERE category = :c AND key = :k"),
        {"c": LOGGING, "k": LOG_KEY})
    assert marked.rowcount == 1
    assert "1 log level(s) put back" in run()
    second = run()
    assert "0 log level(s) put back" in second and "held the log level" not in second
    assert _rows(db_session, LOGGING, LOG_KEY) == [("INFO", False, None)]
