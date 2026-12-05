"""PRD-293 US-212 — the Weekly review card reads when the last weekly review was filed and its address.

Proven against Postgres, inside the suite's rolled-back transaction (conftest ``db_session``). HARNESS files
its review as an ``agent_reports`` row of type ``AUDIT_REPORT_TYPE`` titled ``AUDIT_REPORT_TITLE``; the read
picks the workspace's newest one not deleted, and opens it as a Deliverable. No review yet reads nulls.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text

from services.harness_last_review import last_weekly_review, weekly_review_or_none
from services.harness_service import AUDIT_REPORT_TITLE, AUDIT_REPORT_TYPE

NO_REVIEW = {"last_at": None, "href": None}
DAY = timedelta(days=1)
# agent_reports is raw DDL (alembic prd76) a schema built by create_all lacks: a temp table with the
# columns the read and these inserts use (the test_prd268_signals precedent).
REPORTS_DDL = """
    CREATE TEMP TABLE agent_reports (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(), workspace_id UUID NOT NULL, agent_id INTEGER NOT NULL,
        report_type VARCHAR(30) NOT NULL DEFAULT 'standup', title VARCHAR(255) NOT NULL,
        file_path VARCHAR(1024) NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())
"""
# Added by a later migration (prd133b) to a table the database may already hold.
DELETED_AT_DDL = "ALTER TABLE agent_reports ADD COLUMN IF NOT EXISTS deleted_at TIMESTAMPTZ"


@pytest.fixture
def db(db_session):
    """The rolled-back session, with ``agent_reports`` as the read expects it."""
    if not db_session.execute(text("SELECT to_regclass('agent_reports') IS NOT NULL")).scalar():
        db_session.execute(text(REPORTS_DDL))
    db_session.execute(text(DELETED_AT_DDL))
    return db_session


@pytest.fixture
def now(db) -> datetime:
    return db.execute(text("SELECT now()")).scalar()


def _workspace(db, seed_workspace) -> tuple[UUID, int]:
    ws = UUID(seed_workspace())
    agent = int(db.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, configuration) "
        "VALUES ('Auto', 'custom', CAST(:w AS uuid), 'active', CAST('{}' AS json)) RETURNING id"),
        {"w": str(ws)}).scalar())
    return ws, agent


def _report(db, owner: tuple[UUID, int], at: datetime, *, report_type: str = AUDIT_REPORT_TYPE,
            title: str = AUDIT_REPORT_TITLE.format(iteration=1), deleted_at=None) -> str:
    ws, agent = owner
    return str(db.execute(text(
        "INSERT INTO agent_reports (workspace_id, agent_id, report_type, title, file_path, created_at, deleted_at) "
        "VALUES (CAST(:ws AS uuid), :agent, :type, :title, 'reports/auto/review.md', :at, :deleted) RETURNING id"),
        {"ws": str(ws), "agent": agent, "type": report_type, "title": title, "at": at,
         "deleted": deleted_at}).scalar())


def test_no_review_yet_reads_nulls_not_an_error(db, seed_workspace):
    ws, _agent = _workspace(db, seed_workspace)

    assert last_weekly_review(db, ws) == NO_REVIEW
    assert weekly_review_or_none(db, ws) == NO_REVIEW


def test_the_newest_live_review_of_this_workspace_is_read_with_its_address(db, seed_workspace, now):
    mine, theirs = _workspace(db, seed_workspace), _workspace(db, seed_workspace)
    _report(db, mine, now - 14 * DAY, title=AUDIT_REPORT_TITLE.format(iteration=1))
    latest = _report(db, mine, now - 7 * DAY, title=AUDIT_REPORT_TITLE.format(iteration=2))
    _report(db, mine, now - DAY, report_type="task")  # another kind of report
    _report(db, mine, now - DAY, title="Quarterly audit")  # an audit that is not the weekly review
    _report(db, mine, now - DAY, title=AUDIT_REPORT_TITLE.format(iteration=3), deleted_at=now)
    _report(db, theirs, now, title=AUDIT_REPORT_TITLE.format(iteration=9))

    facts = last_weekly_review(db, mine[0])

    assert datetime.fromisoformat(facts["last_at"]) == now - 7 * DAY
    assert facts["href"] == f"/deliverables?deliverable={latest}"


class _Broken:
    def execute(self, *_args, **_kwargs):
        raise RuntimeError("database unavailable")


def test_a_read_that_fails_gives_none_so_the_rest_of_the_settings_read_stands():
    assert weekly_review_or_none(_Broken(), uuid4()) is None
