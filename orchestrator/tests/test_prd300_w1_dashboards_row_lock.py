"""PRD-300 §5.4 (review R1-09): every act that writes a dashboard locks the dashboard's row first.

A delete removes a dashboard's versions by workspace, owner kind and owner id: ``page_documents`` has no column
that points at ``dashboards``. A save that had already found the dashboard could store a version after the delete,
a row nothing reads. So a change, a save, a decision on the waiting version, a refresh and a delete each find the
dashboard with ``access.dashboard_to_change``: its row locked ``FOR NO KEY UPDATE`` until the transaction ends,
before anything else is locked or written. Two such acts on one dashboard take turns, and the one that waited for
a delete reads the row again and finds none.

* Each of the five sends the locked read of ``dashboards`` before its first write and before any other row lock.
* A manager who only reads a dashboard (its history) locks nothing.
* An act on a dashboard that is gone answers 404 with the sentence of a dashboard not there, and stores no version.

The statements are read off the session's connection, in order. Real Postgres, in a transaction rolled back at the
end (``savepoint_session``).
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, List

import pytest
from sqlalchemy import event

from config import config
from core.models.module_host import PAGE_OWNER_DASHBOARD, PageDocument
from services.dashboards import history, live, records, versions
from services.dashboards.access import NO_DASHBOARD
from services.module_host.module_pages import NOT_FOUND, PageProblem
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r

DASHBOARD_ROW = ("FROM dashboards", "FOR NO KEY UPDATE")
WRITES = ("INSERT", "UPDATE", "DELETE")
ROW_LOCKS = ("FOR UPDATE", "FOR NO KEY UPDATE", "FOR SHARE", "FOR KEY SHARE")
FEEDS = {"board": d.board_feed()}


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    f.deny(monkeypatch)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def owner(db):
    ws = h.workspace(db)
    return r.caller_of(ws, h.member(db, ws, "owner")[1])


@pytest.fixture
def approving(db, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CALLS_COMPOSIO", "true")


@contextmanager
def _sent(db) -> Iterator[List[str]]:
    """The statements sent on the test's connection while the block runs, in order, on one line each."""
    seen: List[str] = []

    def _seen(conn, cursor, statement, parameters, context, executemany):
        seen.append(" ".join(statement.split()))

    bind = db.get_bind()
    event.listen(bind, "before_cursor_execute", _seen)
    try:
        yield seen
    finally:
        event.remove(bind, "before_cursor_execute", _seen)


def _dashboard_row_first(seen: List[str]) -> None:
    """The locked read of the dashboard's row comes before the first write and before any other row lock."""
    rows = [i for i, s in enumerate(seen) if all(part in s for part in DASHBOARD_ROW)]
    others = [i for i, s in enumerate(seen)
              if i not in rows and (s.startswith(WRITES) or any(lock in s for lock in ROW_LOCKS))]
    assert rows and others, seen
    assert rows[0] < others[0], seen


def _change(db, caller, dashboard_id):
    return records.change_dashboard(db, caller, dashboard_id, title="Shop this month")


def _save(db, caller, dashboard_id):
    return versions.save_dashboard_version(db, caller, dashboard_id, d.document(FEEDS, heading="Shop this month"))


def _refresh(db, caller, dashboard_id):
    return live.refresh_dashboard(db, caller, dashboard_id)


def _delete(db, caller, dashboard_id):
    return records.delete_dashboard(db, caller, dashboard_id)


ACTS = {"change": _change, "save": _save, "refresh": _refresh, "delete": _delete}


def _versions(db, dashboard_id) -> int:
    """How many versions are stored for the dashboard, shown or not."""
    return (db.query(PageDocument)
            .filter(PageDocument.owner_kind == PAGE_OWNER_DASHBOARD, PageDocument.owner_id == str(dashboard_id))
            .count())


@pytest.mark.parametrize("act", sorted(ACTS))
def test_an_act_that_writes_a_dashboard_locks_its_row_first(db, owner, act):
    dashboard_id = r.dashboard_id_of(r.make(db, owner, FEEDS))

    with _sent(db) as seen:
        ACTS[act](db, owner, dashboard_id)
        db.flush()

    _dashboard_row_first(seen)


def test_a_decision_on_the_waiting_version_locks_the_dashboards_row_first(db, owner, approving):
    made = r.make(db, owner, FEEDS)
    assert made["waiting"] is not None

    with _sent(db) as seen:
        versions.decide_dashboard_version(db, owner, r.dashboard_id_of(made), made["waiting"]["version"], False)
        db.flush()

    _dashboard_row_first(seen)


def test_a_manager_who_only_reads_a_dashboard_locks_nothing(db, owner):
    dashboard_id = r.dashboard_id_of(r.make(db, owner, FEEDS))

    with _sent(db) as seen:
        answer = history.dashboard_history(db, owner, dashboard_id)

    assert len(answer["versions"]) == 1
    assert [s for s in seen if any(lock in s for lock in ROW_LOCKS)] == []


@pytest.mark.parametrize("act", sorted(ACTS))
def test_an_act_on_a_dashboard_that_is_gone_is_the_404_and_stores_no_version(db, owner, act):
    dashboard_id = r.dashboard_id_of(r.make(db, owner, FEEDS))
    records.delete_dashboard(db, owner, dashboard_id)
    db.commit()

    with pytest.raises(PageProblem) as refused:
        ACTS[act](db, owner, dashboard_id)

    assert (refused.value.status, refused.value.message) == (NOT_FOUND, NO_DASHBOARD)
    assert _versions(db, dashboard_id) == 0
