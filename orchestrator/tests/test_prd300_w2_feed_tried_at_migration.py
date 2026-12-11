"""PRD-300 Wave 2 (US-201): prd300_w2_feed_tried_at_20261211, the wave's one migration.

* The revision chains onto ``agents_slug_per_workspace_20261211`` (the revision main gained beside it, itself on Wave 1's)
  and sits under the one head; both head pins name it.
* Its upgrade adds ``dashboard_feed_values.tried_at`` only when missing and writes no row; its downgrade removes
  exactly that column. The model declares the same column, nullable, with its zone.
* On Postgres, inside a transaction rolled back at the end: the upgrade twice over ``create_all``'s table changes
  nothing; after the downgrade and the upgrade again the column is what ``create_all`` built.
* The timer stores the time of every run in ``tried_at``, whether the run worked or not; a changed definition
  clears it.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import text

import core.models  # noqa: F401  (registers every table on Base)
from core.models.dashboards import DashboardFeedValue
from services.dashboards import feed_claims, feed_rows
from services.dashboards.feed_run import FeedOutcome
from services.dashboards.feeds.definition import checked_feed
from tests import helpers_prd300_runtime as r

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd300_w2_feed_tried_at_20261211", "agents_slug_per_workspace_20261211"
MIGRATION = VERSIONS / f"{REVISION}.py"
ADD = "ALTER TABLE dashboard_feed_values ADD COLUMN IF NOT EXISTS tried_at TIMESTAMP WITH TIME ZONE;"
DROP = "ALTER TABLE dashboard_feed_values DROP COLUMN IF EXISTS tried_at;"
ROW_WRITES = re.compile(r"\b(DELETE FROM|TRUNCATE|UPDATE \w+ SET|INSERT INTO|RENAME)\b", re.IGNORECASE)
MOMENT = datetime(2026, 12, 11, 9, 0, tzinfo=timezone.utc)
COLUMN_INFO = ("SELECT data_type, is_nullable, column_default FROM information_schema.columns "
               "WHERE table_schema = current_schema() AND table_name = 'dashboard_feed_values' "
               "AND column_name = 'tried_at'")


def _module():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _statements(step: str) -> list:
    module = _module()
    statements: list = []
    module.op = SimpleNamespace(execute=statements.append)
    getattr(module, step)()
    return statements


def _assigned() -> dict:
    found = {}
    for node in ast.parse(MIGRATION.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return found


# --------------------------------------------------------------------------- the file


def test_the_revision_chains_onto_its_parent_and_both_head_pins_name_it():
    assert (_assigned()["revision"], _assigned()["down_revision"]) == (REVISION, PARENT)
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert REVISION in single_head
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain


def test_the_upgrade_adds_the_column_only_when_missing_and_writes_no_row():
    statements = _statements("upgrade")
    assert [s for s in statements if "dashboard_feed_values" in s] == [ADD]
    assert not [s for s in statements if ROW_WRITES.search(s)]
    assert statements[0].startswith("SET LOCAL lock_timeout") and statements[-1].startswith("SET LOCAL")


def test_the_downgrade_removes_exactly_that_column():
    assert [s for s in _statements("downgrade") if "dashboard_feed_values" in s] == [DROP]


def test_the_model_declares_the_column_nullable_with_its_zone():
    column = DashboardFeedValue.__table__.columns["tried_at"]
    assert column.nullable is True and column.type.timezone is True and column.server_default is None


# --------------------------------------------------------------------------- Postgres (CI)


def _run(db, step: str) -> None:
    module = _module()
    module.op = SimpleNamespace(execute=lambda sql: db.execute(text(sql)))
    getattr(module, step)()


def test_over_create_all_the_upgrade_twice_changes_nothing_and_the_round_trip_matches(db_session):
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    built = tuple(db_session.execute(text(COLUMN_INFO)).first())
    assert built == ("timestamp with time zone", "YES", None)

    _run(db_session, "upgrade")
    _run(db_session, "upgrade")
    assert tuple(db_session.execute(text(COLUMN_INFO)).first()) == built

    _run(db_session, "downgrade")
    assert db_session.execute(text(COLUMN_INFO)).first() is None
    _run(db_session, "upgrade")
    assert tuple(db_session.execute(text(COLUMN_INFO)).first()) == built


# --------------------------------------------------------------------------- the timer's writes


def _feed():
    return checked_feed("orders", r.orders_feed("SHOPIFY", "SHOPIFY_GET_ORDERS"))


class _OneRow:
    """A session stand-in whose locked read answers one row; commits are counted."""

    def __init__(self, row):
        self.row, self.commits = row, 0

    def query(self, _model):
        return self

    def filter(self, *_args):
        return self

    def with_for_update(self):
        return self

    def first(self):
        return self.row

    def commit(self):
        self.commits += 1


def _claimed(feed):
    return feed_claims.Claimed(dashboard_id="d", workspace_id="ws", feed=feed)


@pytest.mark.parametrize("status, error", [("ok", None), ("partial", None), ("failed", "The app did not answer.")])
def test_every_run_stores_when_it_was_tried(status, error):
    feed = _feed()
    row = feed_rows.new_row("ws", "d", feed, MOMENT)
    assert row.tried_at is None
    outcome = FeedOutcome(status=status, data={"value": 3} if error is None else None, error=error, took_ms=12)

    assert feed_claims.settle(_OneRow(row), _claimed(feed), outcome, MOMENT) is True

    assert (row.tried_at, row.duration_ms, row.status) == (MOMENT, 12, status)
    assert row.fetched_at == (MOMENT if error is None else None)


def test_a_changed_definition_clears_when_it_was_tried():
    feed = _feed()
    row = feed_rows.new_row("ws", "d", feed, MOMENT)
    row.tried_at = MOMENT

    feed_rows.reset(row, "1" * 64, MOMENT)

    assert row.tried_at is None
