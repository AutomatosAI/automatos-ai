"""PRD-300 §5.4 (23 Dec 2026): an agent on the workspace's own work reads the dashboards the whole workspace sees.

* An agent reads, lists, opens the history of, drafts from and refreshes a dashboard shown to the whole workspace,
  and one it made or saved a version of; a dashboard shown to managers alone that it did not make is the same 404
  as one not there, and is left out of its list.
* Another agent's dashboard is not this agent's own.
* A person who manages the workspace, and a server key, read every dashboard as before.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

import uuid

import pytest

from config import config
from core.models.dashboards import AUDIENCE_WORKSPACE, Dashboard
from services.dashboards import agent_reach
from services.dashboards.draft import check_draft
from services.dashboards.history import dashboard_history
from services.dashboards.live import refresh_dashboard
from services.dashboards.makers import MAKER_AGENT, MAKER_KEY, Maker, maker_caller
from services.dashboards.reading import list_dashboards, read_dashboard
from services.dashboards.records import NewDashboard, make_dashboard
from services.module_host.module_pages import NOT_FOUND, PageCaller, PageProblem
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d

AGENT, OTHER_AGENT = "41", "42"
READS = {
    "read": lambda db, caller, dashboard_id: read_dashboard(db, caller, dashboard_id),
    "history": lambda db, caller, dashboard_id: dashboard_history(db, caller, dashboard_id),
    "draft": lambda db, caller, dashboard_id: check_draft(db, caller, d.document(), dashboard_id),
    "refresh": lambda db, caller, dashboard_id: refresh_dashboard(db, caller, dashboard_id),
}


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


def _agent(ws, agent_id=AGENT):
    return maker_caller(ws, Maker(MAKER_AGENT, agent_id, "Scout"))


def _owner(db, ws):
    return PageCaller(workspace_id=ws, user_id=h.member(db, ws, "owner")[1], role="owner")


def _made(db, caller, audience=None):
    dashboard_id = make_dashboard(db, caller, NewDashboard(title=d.TITLE, document=d.document()))["dashboard"]["id"]
    if audience is not None:
        db.query(Dashboard).filter(Dashboard.id == uuid.UUID(dashboard_id)).update({"audience": audience})
        db.flush()
    return dashboard_id


def _listed(db, caller):
    return {row["id"] for row in list_dashboards(db, caller)["dashboards"]}


@pytest.mark.parametrize("read", sorted(READS))
def test_an_agent_does_not_reach_a_managers_dashboard_it_did_not_make(db, ws, read):
    managers_only = _made(db, _owner(db, ws))

    with pytest.raises(PageProblem) as refused:
        READS[read](db, _agent(ws), managers_only)

    assert refused.value.status == NOT_FOUND
    assert managers_only not in _listed(db, _agent(ws))


def test_an_agent_reads_and_lists_a_dashboard_the_whole_workspace_sees(db, ws):
    everyones = _made(db, _owner(db, ws), audience=AUDIENCE_WORKSPACE)

    assert read_dashboard(db, _agent(ws), everyones)["dashboard"]["id"] == everyones
    assert dashboard_history(db, _agent(ws), everyones)
    assert everyones in _listed(db, _agent(ws))


def test_an_agent_reads_its_own_dashboard_and_another_agent_does_not(db, ws):
    its_own = _made(db, _agent(ws))

    assert read_dashboard(db, _agent(ws), its_own)["dashboard"]["id"] == its_own
    assert its_own in _listed(db, _agent(ws))
    assert agent_reach.agents_own(db, ws, AGENT) == {its_own}
    with pytest.raises(PageProblem):
        read_dashboard(db, _agent(ws, OTHER_AGENT), its_own)
    assert its_own not in _listed(db, _agent(ws, OTHER_AGENT))


def test_a_manager_and_a_key_read_every_dashboard_as_before(db, ws):
    owner = _owner(db, ws)
    managers_only = _made(db, owner)
    key = maker_caller(ws, Maker(MAKER_KEY, "sdk:00000000-0000-4000-8000-000000000301", "acme"))

    for caller in (owner, key):
        assert read_dashboard(db, caller, managers_only)["dashboard"]["id"] == managers_only
        assert managers_only in _listed(db, caller)
