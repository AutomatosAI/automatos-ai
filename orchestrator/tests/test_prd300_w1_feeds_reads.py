"""PRD-300 §5.5 (US-110, the list): core's named reads.

* The list is exactly the PRD's, in its order, each with its label, its parameters and whether only a manager may
  use it.
* Each read, run on an empty workspace through its route's own function, answers plain JSON whose keys are the ones
  its route's code writes, and the top-level keys of ``outline_of(answer)`` are its declared outline's keys, so the
  outline cannot drift from the route.
* A parameter reaches the route; one left out takes the route's own default.
* ``deliverables.recent`` (PRD-300 W2) reads a migration-managed view, so its answer is held to its outline in
  ``test_prd300_w2_deliverables_read.py``, not here.
* ``may_use``: an owner and an admin use every read; an editor and a viewer use the six that are not a manager's;
  no role uses none.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

import json

import pytest

from config import config
from services.dashboards.feeds.reads import NAMED_READS, may_use, read_listing
from services.dashboards.shapes.outline import outline_names, outline_of
from services.module_host import entitlement
from services.module_host.entitlement import ProviderRegistry
from tests import helpers_prd288_w1_modules as h

PERIODS = ("1d", "7d", "30d", "90d")
MANAGERS_ONLY = ("cost.tracker", "agent.performance", "playbook.metrics")
ANSWER_KEYS = {
    "activity.stats": ["agents_active", "channels_live", "completed_today", "needs_attention", "period",
                       "tasks_in_queue", "working_now"],
    "board.stats": ["columns", "priorities", "total_tasks", "types", "workload"],
    "needs_you": ["counts", "rows", "total"],
    "schedule": ["scheduled", "scheduler_active"],
    "agent_reports": ["reports"],
    "cost.tracker": ["change_pct", "daily_trend", "period", "top_agents", "total_cost"],
    "agent.performance": ["agents", "period", "total_agents"],
    "playbook.metrics": ["period", "playbooks", "total"],
}


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def owner(db, ws):
    return h.member(db, ws, "owner")[0]


# --------------------------------------------------------------------------- the list


def test_the_list_is_the_prds_in_its_order():
    assert list(NAMED_READS) == ["activity.stats", "board.stats", "needs_you", "schedule", "agent_reports",
                                 "cost.tracker", "agent.performance", "playbook.metrics", "deliverables.recent"]
    assert [name for name, read in NAMED_READS.items() if read.managers_only] == list(MANAGERS_ONLY)
    assert all(read.name == name and read.label for name, read in NAMED_READS.items())


def test_each_read_takes_the_parameters_its_route_takes_with_their_allowed_values():
    taken = {name: dict(read.params) for name, read in NAMED_READS.items()}
    assert taken == {
        "activity.stats": {"period": PERIODS}, "board.stats": {"period": PERIODS}, "needs_you": {},
        "schedule": {"range": ("7d", "14d", "30d")}, "agent_reports": {},
        "cost.tracker": {"period": PERIODS}, "agent.performance": {"period": PERIODS},
        "playbook.metrics": {"period": PERIODS}, "deliverables.recent": {"period": PERIODS},
    }


def test_a_reads_listing_is_new_plain_data():
    listing = read_listing(NAMED_READS["board.stats"])
    listing["outline"]["changed"] = True

    assert (listing["read"], listing["params"]) == ("board.stats", {"period": list(PERIODS)})
    assert "changed" not in NAMED_READS["board.stats"].outline
    assert sorted(listing["outline"]) == ["changed", "columns", "priorities", "total_tasks", "types", "workload"]


# --------------------------------------------------------------------------- each read against its route


@pytest.mark.parametrize("name", list(ANSWER_KEYS))
def test_each_read_answers_its_routes_keys_and_its_declared_outline_on_an_empty_workspace(db, owner, name):
    read = NAMED_READS[name]

    answer = read.run(db, owner, {})

    assert json.loads(json.dumps(answer)) == answer  # plain JSON data
    assert sorted(answer) == ANSWER_KEYS[name]
    # A key of the real answer the declared outline does not hold would be counted under "…" and fail here.
    assert sorted(outline_of(answer, outline_names(read.outline))) == sorted(read.outline)


@pytest.mark.parametrize("name, given, default", [
    ("activity.stats", "7d", "1d"),
    ("cost.tracker", "7d", "30d"),
    ("agent.performance", "90d", "30d"),
    ("playbook.metrics", "1d", "30d"),
])
def test_a_period_reaches_the_route_and_one_left_out_is_the_routes_default(db, owner, name, given, default):
    read = NAMED_READS[name]

    assert read.run(db, owner, {"period": given})["period"] == given
    assert read.run(db, owner, {})["period"] == default


def test_an_empty_workspace_counts_nothing_on_its_board(db, owner):
    answer = NAMED_READS["board.stats"].run(db, owner, {"period": "30d"})

    assert answer["total_tasks"] == 0
    assert [column["status"] for column in answer["columns"]] == ["inbox", "assigned", "in_progress", "review",
                                                                  "blocked", "done"]


# --------------------------------------------------------------------------- who may use a read


@pytest.mark.parametrize("role, managers_reads", [
    ("owner", True), ("admin", True), ("editor", False), ("viewer", False),
])
def test_may_use_gives_managers_every_read_and_the_others_all_but_the_managers(role, managers_reads):
    for name, read in NAMED_READS.items():
        expected = managers_reads if name in MANAGERS_ONLY else True
        assert may_use(read, role) is expected, (role, name)


@pytest.mark.parametrize("role", [None, "", "service", "super_admin"])
def test_no_workspace_role_uses_no_read(role):
    assert not any(may_use(read, role) for read in NAMED_READS.values())
