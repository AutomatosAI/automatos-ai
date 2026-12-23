"""PRD-300 §5.4 (23 Dec 2026): an agent on the workspace's own work changes only the dashboards it may read.

* An agent's change of title or audience, new version and delete of a dashboard shown to managers alone that it did
  not make is the same 404 as one not there; refused before any card is raised (``out_of_the_agents_reach``), and by
  the service if one ever reaches it. A dashboard shown to the whole workspace, or one it made, it may change.
* Saving a version of another's dashboard does not make that dashboard its own: once it is shown to managers alone,
  the agent no longer reaches it.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

import uuid

import pytest

from config import config
from core.models.dashboards import AUDIENCE_MANAGERS, AUDIENCE_WORKSPACE, Dashboard
from modules.tools.discovery import dashboard_standing as standing
from services.dashboards.access import NO_DASHBOARD
from services.dashboards.makers import MAKER_AGENT, Maker, maker_caller
from services.dashboards.reading import read_dashboard
from services.dashboards.records import NewDashboard, change_dashboard, delete_dashboard, make_dashboard
from services.dashboards.versions import save_dashboard_version
from services.module_host.module_pages import NOT_FOUND, PageCaller, PageProblem
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d

AGENT = "41"
AS_THE_AGENT = {standing.KIND: standing.AGENT, standing.IDENT: AGENT}
CHANGES = {
    "title": lambda db, caller, dashboard_id: change_dashboard(db, caller, dashboard_id, title="Renamed"),
    "version": lambda db, caller, dashboard_id: save_dashboard_version(db, caller, dashboard_id, d.document()),
    "delete": lambda db, caller, dashboard_id: delete_dashboard(db, caller, dashboard_id),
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


def _agent(ws):
    return maker_caller(ws, Maker(MAKER_AGENT, AGENT, "Scout"))


def _owners(db, ws, audience=None):
    owner = PageCaller(workspace_id=ws, user_id=h.member(db, ws, "owner")[1], role="owner")
    dashboard_id = make_dashboard(db, owner, NewDashboard(title=d.TITLE, document=d.document()))["dashboard"]["id"]
    if audience is not None:
        _shown_to(db, dashboard_id, audience)
    return dashboard_id


def _shown_to(db, dashboard_id, audience):
    db.query(Dashboard).filter(Dashboard.id == uuid.UUID(dashboard_id)).update({"audience": audience})
    db.flush()


@pytest.mark.parametrize("change", sorted(CHANGES))
def test_an_agents_change_of_a_managers_dashboard_it_did_not_make_is_not_found(db, ws, change):
    managers_only = _owners(db, ws)

    with pytest.raises(PageProblem) as refused:
        CHANGES[change](db, _agent(ws), managers_only)

    assert refused.value.status == NOT_FOUND


@pytest.mark.parametrize("action", sorted(standing.ASKS_A_PERSON | {standing.CHANGE}))
def test_the_call_is_refused_before_any_card(db, ws, action):
    managers_only, everyones = _owners(db, ws), _owners(db, ws, AUDIENCE_WORKSPACE)

    refused = standing.out_of_the_agents_reach(db, ws, action, {"dashboard_id": managers_only}, AS_THE_AGENT)

    assert refused == {"success": False, "error": NO_DASHBOARD}
    assert standing.out_of_the_agents_reach(db, ws, action, {"dashboard_id": everyones}, AS_THE_AGENT) is None
    assert standing.out_of_the_agents_reach(db, ws, action, {"dashboard_id": str(uuid.uuid4())}, AS_THE_AGENT) is None
    assert standing.out_of_the_agents_reach(db, ws, action, {}, AS_THE_AGENT) is None


def test_an_agent_changes_a_dashboard_the_workspace_sees_and_its_own(db, ws):
    its_own = make_dashboard(db, _agent(ws), NewDashboard(title=d.TITLE, document=d.document()))["dashboard"]["id"]
    everyones = _owners(db, ws, AUDIENCE_WORKSPACE)

    for dashboard_id in (its_own, everyones):
        assert change_dashboard(db, _agent(ws), dashboard_id, title="Renamed")["dashboard"]["title"] == "Renamed"
    assert standing.out_of_the_agents_reach(db, ws, standing.UPDATE, {"dashboard_id": its_own}, AS_THE_AGENT) is None


def test_a_version_an_agent_saved_does_not_make_the_dashboard_its_own(db, ws):
    everyones = _owners(db, ws, AUDIENCE_WORKSPACE)
    save_dashboard_version(db, _agent(ws), everyones, d.document(heading="Orders, by Scout"))

    _shown_to(db, everyones, AUDIENCE_MANAGERS)

    with pytest.raises(PageProblem):
        read_dashboard(db, _agent(ws), everyones)
