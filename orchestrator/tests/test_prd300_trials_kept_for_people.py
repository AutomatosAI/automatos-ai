"""PRD-300 §5.9 (since 23 Dec 2026): the hour's trials have a share for each server key and agent, and some kept for
people.

* One server key or one agent tries at most ``DASHBOARD_FEED_TRIES_PER_MAKER_PER_HOUR`` feeds an hour; past it it is
  refused (429) with its own sentence, and another key or agent of the workspace still may.
* Server keys and agents together never take the last ``DASHBOARD_FEED_TRIES_KEPT_FOR_PEOPLE`` of the workspace's
  ``DASHBOARD_FEED_TRIES_PER_HOUR``: a manager still tries feeds after they have used their share, up to the
  workspace's hour.
* A key's or an agent's row is found by its maker in the details, so a row whose details are cut for their size
  keeps its maker (``audit_clean.clean_details``), and is still counted.
* A draft's tool feed refused this way is ``unavailable`` with the same sentence (``draft.admit_draft_feed``).

Real Postgres, in a transaction rolled back at the end (``savepoint_session``); nothing is run, only admitted.
"""
from __future__ import annotations

import pytest

from config import config
from core.workspaces.audit_clean import MAX_DETAILS_BYTES, TRUNCATED, clean_details
from services.dashboards import audit, draft, trial
from services.dashboards.feeds.definition import checked_feed
from services.dashboards.makers import MAKER_AGENT, MAKER_KEY, Maker, maker_caller
from services.module_host.module_pages import PageProblem
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r

CONNECTION = "33333333-3333-3333-3333-333333333333"
BOARD = {"source": {"kind": "automatos", "read": "board.stats"}, "shape": dict(f.TOTAL_TASKS)}


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    f.deny(monkeypatch)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def person(db, ws):
    return r.caller_of(ws, h.member(db, ws, "owner")[1])


def _limits(monkeypatch, *, hour, each, kept):
    monkeypatch.setattr(config, "DASHBOARD_FEED_TRIES_PER_HOUR", hour)
    monkeypatch.setattr(config, "DASHBOARD_FEED_TRIES_PER_MAKER_PER_HOUR", each)
    monkeypatch.setattr(config, "DASHBOARD_FEED_TRIES_KEPT_FOR_PEOPLE", kept)


def _key(ws, number):
    return maker_caller(ws, Maker(MAKER_KEY, f"sdk:key-{number}", f"Backend {number}"))


def _agent(ws, number):
    return maker_caller(ws, Maker(MAKER_AGENT, str(number), f"Agent {number}"))


def _refusal(db, caller):
    """None when ``caller``'s outline read is admitted as a trial, else the refusal's status and sentence."""
    try:
        trial.admit_outline_read(db, caller, CONNECTION)
    except PageProblem as problem:
        return problem.status, problem.message
    return None


def _tried(db, ws):
    db.flush()
    return len([row for row in d.audit_rows(db, ws) if row[0] == audit.FEED_TRIED])


def test_one_key_past_its_own_share_is_refused_and_another_key_still_tries(db, ws, monkeypatch):
    _limits(monkeypatch, hour=10, each=2, kept=0)
    first, second = _key(ws, 1), _key(ws, 2)

    answers = [_refusal(db, first) for _ in range(3)]

    assert answers[:2] == [None, None]
    assert answers[2] == (429, trial.ONE_MAKERS_TRIES.format(what="server key", limit=2))
    assert _refusal(db, second) is None
    assert _tried(db, ws) == 3


def test_an_agent_past_its_own_share_is_told_it_is_an_agent(db, ws, monkeypatch):
    _limits(monkeypatch, hour=10, each=1, kept=0)
    agent = _agent(ws, 7)

    assert _refusal(db, agent) is None
    assert _refusal(db, agent) == (429, trial.ONE_MAKERS_TRIES.format(what="agent", limit=1))
    assert _refusal(db, _agent(ws, 8)) is None


def test_keys_and_agents_together_leave_the_trials_kept_for_people(db, ws, person, monkeypatch):
    _limits(monkeypatch, hour=4, each=10, kept=2)

    assert [_refusal(db, _key(ws, 1)), _refusal(db, _agent(ws, 7))] == [None, None]
    assert _refusal(db, _key(ws, 2)) == (429, trial.MAKERS_SHARE_USED.format(limit=2))
    assert [_refusal(db, person), _refusal(db, person)] == [None, None]
    assert _refusal(db, person) == (429, trial.TOO_MANY_TRIES.format(limit=4))
    assert _tried(db, ws) == 4


def test_a_person_is_held_to_the_workspaces_hour_alone(db, ws, person, monkeypatch):
    _limits(monkeypatch, hour=3, each=0, kept=3)

    assert [_refusal(db, person) for _ in range(3)] == [None, None, None]
    assert _refusal(db, _key(ws, 1)) == (429, trial.TOO_MANY_TRIES.format(limit=3))


def test_with_every_trial_kept_for_people_a_key_tries_none(db, ws, monkeypatch):
    _limits(monkeypatch, hour=5, each=5, kept=9)

    assert trial.makers_share() == 0
    assert _refusal(db, _key(ws, 1)) == (429, trial.MAKERS_SHARE_USED.format(limit=0))
    assert _tried(db, ws) == 0


def test_a_feed_trial_counts_toward_the_keys_own_share(db, ws, monkeypatch):
    _limits(monkeypatch, hour=10, each=1, kept=0)
    key = _key(ws, 1)

    trial.admit_trial(db, key, BOARD)

    assert _refusal(db, key) == (429, trial.ONE_MAKERS_TRIES.format(what="server key", limit=1))


def test_a_drafts_feed_past_the_keys_share_is_refused_with_its_sentence(db, ws, monkeypatch):
    _limits(monkeypatch, hour=10, each=1, kept=0)
    key, feed = _key(ws, 1), checked_feed("orders", BOARD)

    assert draft.admit_draft_feed(db, key, feed) is None
    assert draft.admit_draft_feed(db, key, feed) == trial.ONE_MAKERS_TRIES.format(what="server key", limit=1)
    assert _tried(db, ws) == 1


def test_details_cut_for_their_size_keep_who_acted_first():
    maker = {"kind": MAKER_KEY, "id": "sdk:key-1", "name": "Backend 1"}

    kept = clean_details({"body": "x" * (MAX_DETAILS_BYTES + 1), "maker": maker})

    assert list(kept)[0] == "maker" and kept["maker"] == maker
    assert kept[TRUNCATED] is True and kept["fields"] == ["body", "maker"]


def test_a_keys_row_cut_for_its_size_still_counts_toward_its_share(db, ws, monkeypatch):
    _limits(monkeypatch, hour=10, each=1, kept=0)
    key = _key(ws, 1)
    audit.audit_workspace(db, key, audit.FEED_TRIED, {"kind": "tool", "body": "x" * (MAX_DETAILS_BYTES + 1)})
    db.flush()

    assert audit.maker_acts_since(db, ws, audit.FEED_TRIED, trial.TRIES_WINDOW_SECONDS, key.maker) == 1
    assert _refusal(db, key) == (429, trial.ONE_MAKERS_TRIES.format(what="server key", limit=1))
