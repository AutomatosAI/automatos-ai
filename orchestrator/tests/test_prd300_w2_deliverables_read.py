"""PRD-300 W2 (G9): ``deliverables.recent``, core's named read of the Deliverables made in a period.

* It is listed for a member (any workspace role) and usable by one, as the Deliverables list route lets any
  member in.
* On an empty workspace its answer's keys are its declared outline's, and so are a latest item's once there is one.
* With Deliverables made in this period and in the one before, ``total``, ``previous_total`` and ``change`` are
  right; ``latest`` is newest first, at most ``LATEST_MAX``, each item only ``LATEST_KEYS``. A heartbeat (the
  Deliverables page's feed leaves them out), a deleted Deliverable and another workspace's are never counted.
* A list answer that is not a success fails the read, and the feed's state is ``failed``, never a 0.
* An unknown ``period`` is refused by the existing parameter check.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``). ``v_workspace_outputs`` is
migration-managed and CI's create_all database has none: the session makes a TEMP view over ``deliverables`` (it
shadows the real one where that exists), dropped with the transaction.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text

from config import config
from services.dashboards import view_reads
from services.dashboards.feeds.allowed import feed_problem
from services.dashboards.feeds.definition import checked_feed
from services.dashboards.feeds.reads import (
    DELIVERABLES_RECENT, LATEST_KEYS, LATEST_MAX, NAMED_READS, DeliverablesUnread, may_use,
)
from services.dashboards.feeds.sources import list_sources
from services.dashboards.shapes.outline import outline_names, outline_of
from services.deliverable_service import DeliverableService
from services.module_host import entitlement
from services.module_host.entitlement import ProviderRegistry
from services.module_host.module_pages import PageCaller
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_feeds as f

ANSWER_KEYS = ["change", "latest", "period", "previous_total", "total"]
OUTPUTS_VIEW = "CREATE OR REPLACE TEMP VIEW v_workspace_outputs AS SELECT * FROM deliverables"
TOTAL = {"kind": "value", "field": "/total"}


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    f.deny(monkeypatch)
    session, finish = h.savepoint_session(test_engine)
    session.execute(text(OUTPUTS_VIEW))
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def viewer(db, ws):
    return h.member(db, ws, "viewer")


def _made(db, ws, title, days_ago, *, source_type="chat", deleted=False):
    """A Deliverable of ``ws`` made ``days_ago`` days (and an hour) before now."""
    made = datetime.now(timezone.utc) - timedelta(days=days_ago, hours=1)
    db.execute(text(
        "INSERT INTO deliverables (workspace_id, source_type, artifact_type, title, summary, file_path, agent_name, "
        "deleted_at, created_at, updated_at) VALUES (CAST(:w AS uuid), :s, 'document', :t, 'A summary', :p, "
        "'Writer', CASE WHEN :d THEN now() ELSE NULL END, :at, :at)"),
        {"w": str(ws), "s": source_type, "t": title, "p": f"outputs/{uuid.uuid4().hex}.md", "d": deleted,
         "at": made})


def _feed(params=None):
    source = {"kind": "automatos", "read": DELIVERABLES_RECENT}
    if params is not None:
        source["params"] = params
    return checked_feed("made", {"source": source, "shape": dict(TOTAL)})


# --------------------------------------------------------------------------- who may use it


def test_the_read_is_listed_for_a_member_and_usable_by_one(db, ws):
    read = NAMED_READS[DELIVERABLES_RECENT]

    listed = [item["read"] for item in list_sources(db, ws, "viewer")["automatos"]]

    assert DELIVERABLES_RECENT in listed and read.managers_only is False
    assert all(may_use(read, role) for role in ("owner", "admin", "editor", "viewer"))
    assert read.label == "Deliverables: how many were made, and the latest"
    assert dict(read.params) == {"period": ("1d", "7d", "30d", "90d")}


# --------------------------------------------------------------------------- the answer against the route


def test_on_an_empty_workspace_it_answers_its_declared_outline(db, viewer):
    read = NAMED_READS[DELIVERABLES_RECENT]

    answer = read.run(db, viewer[0], {})

    assert json.loads(json.dumps(answer)) == answer
    assert answer == {"total": 0, "previous_total": 0, "change": 0, "period": "7d", "latest": []}
    assert sorted(outline_of(answer, outline_names(read.outline))) == sorted(read.outline) == ANSWER_KEYS


def test_this_period_against_the_one_before_and_the_latest_newest_first(db, ws, viewer):
    for days in range(6):
        _made(db, ws, f"Made {days} days ago", days)
    _made(db, ws, "Last week's first", 8)
    _made(db, ws, "Last week's second", 12)
    _made(db, ws, "Long ago", 20)
    _made(db, ws, "An agent's heartbeat", 1, source_type="heartbeat")
    _made(db, ws, "Deleted", 1, deleted=True)
    _made(db, h.workspace(db), "Another workspace's", 1)
    db.flush()
    read = NAMED_READS[DELIVERABLES_RECENT]

    answer = read.run(db, viewer[0], {"period": "7d"})

    assert (answer["total"], answer["previous_total"], answer["change"], answer["period"]) == (6, 2, 4, "7d")
    assert [item["title"] for item in answer["latest"]] == [f"Made {days} days ago" for days in range(LATEST_MAX)]
    assert all(sorted(item) == sorted(LATEST_KEYS) for item in answer["latest"])
    assert sorted(answer["latest"][0]) == sorted(read.outline["latest"]["first"])
    assert answer["latest"][0]["agent_name"] == "Writer" and answer["latest"][0]["artifact_type"] == "document"


def test_a_longer_period_counts_what_a_shorter_one_leaves_out(db, ws, viewer):
    _made(db, ws, "This week", 2)
    _made(db, ws, "Three weeks ago", 20)
    _made(db, ws, "Six weeks ago", 45)

    answer = NAMED_READS[DELIVERABLES_RECENT].run(db, viewer[0], {"period": "30d"})

    assert (answer["total"], answer["previous_total"], answer["change"]) == (2, 1, 1)


# --------------------------------------------------------------------------- a failure is a failure


def _failing_when(fails):
    def listed(self, **kw):
        if fails(kw):
            return {"success": False, "error": "list failed", "deliverables": [], "total": 0, "limit": 1,
                    "offset": 0}
        return {"success": True, "deliverables": [], "total": 3, "limit": kw["limit"], "offset": 0}
    return listed


@pytest.mark.parametrize("fails", [lambda kw: True, lambda kw: kw["date_to"] is not None])
def test_a_list_answer_that_is_not_a_success_fails_the_read(db, ws, viewer, monkeypatch, fails):
    monkeypatch.setattr(DeliverableService, "list_deliverables", _failing_when(fails))

    with pytest.raises(DeliverablesUnread):
        NAMED_READS[DELIVERABLES_RECENT].run(db, viewer[0], {})

    outcome = view_reads.automatos_outcome(db, viewer[0], PageCaller(workspace_id=ws, user_id=viewer[1],
                                                                      role="viewer"),
                                           _feed(), datetime.now(timezone.utc))
    assert (outcome.status, outcome.data, outcome.error) == ("failed", None, view_reads.READ_FAILED)


def test_a_success_reaches_the_tile(db, ws, viewer, monkeypatch):
    monkeypatch.setattr(DeliverableService, "list_deliverables", _failing_when(lambda kw: False))

    outcome = view_reads.automatos_outcome(db, viewer[0], PageCaller(workspace_id=ws, user_id=viewer[1],
                                                                      role="viewer"),
                                           _feed({"period": "1d"}), datetime.now(timezone.utc))

    assert (outcome.status, outcome.data) == ("ok", {"value": 3})


# --------------------------------------------------------------------------- the parameter


def test_an_unknown_period_is_refused_by_the_parameter_check(db, ws):
    problem = feed_problem(db, ws, _feed({"period": "2d"}))

    assert problem is not None and problem.status == "failed"
    assert problem.message == ("The feed 'made' gives the read deliverables.recent the period \"2d\": use one of "
                               "1d, 7d, 30d or 90d.")
    assert feed_problem(db, ws, _feed({"period": "30d"})) is None
