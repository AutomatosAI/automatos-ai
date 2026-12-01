"""Composio and Tools routes that reach past the caller's workspace.

* ``DELETE /api/composio/triggers/{subscription_id}`` finds the subscription among the caller's
  own workspace entity's rows only: another workspace's answers 404, exactly as one that does not
  exist, stays active, and Composio is not called.
* The four per-agent action-switch routes (``/api/composio/agents/{agent_id}/apps/{app_name}/...``:
  GET and PUT ``features``, POST ``enable-all`` and ``disable-all``) act only on the caller's own
  agents: another workspace's agent answers 404 and nothing is read or written.
* ``POST /api/tools/sync`` (the whole install's catalogue) and ``GET /api/tools/sync/history`` are
  for system admins (``admin`` or ``super_admin``): a workspace owner whose system role is ``user``
  gets 403; a system admin and the local edition's operator (the install's super admin) are let in.

The first two run against the real database with the two-workspace seed of
``test_prd286_w1_connected_means_connected.py``.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tests.test_prd286_w1_connected_means_connected import _Unsubscribing, engine, two_workspaces  # noqa: F401 (fixtures)

NOT_FOUND = 404
FORBIDDEN = 403
OK = 200
MISSING_ID = 2_000_000_000


def _real_modules():
    import tests.conftest as _conftest

    _conftest._restore_real_app_modules()


def _ctx(workspace_id):
    return SimpleNamespace(workspace_id=workspace_id)


# --- Unsubscribing a trigger: the caller's workspace only --------------------------------------


def _subscription(session, entity_id, trigger_name):
    from core.models.composio import TriggerSubscription

    return session.query(TriggerSubscription).filter(
        TriggerSubscription.entity_id == entity_id, TriggerSubscription.trigger_name == trigger_name,
    ).one()


@pytest.fixture
def unsubscribing(two_workspaces, new_session, monkeypatch):  # noqa: F811
    _real_modules()
    from api import composio as composio_api

    client = _Unsubscribing()
    monkeypatch.setattr(composio_api, "get_composio_client", lambda: client)
    return SimpleNamespace(api=composio_api, client=client, seed=two_workspaces)


def test_another_workspaces_trigger_cannot_be_switched_off(unsubscribing, new_session):
    seed, mine_ws = unsubscribing.seed, unsubscribing.seed.workspaces[0]
    theirs = _subscription(new_session(), seed.entities[1], f"{seed.app}_PUSH")

    with pytest.raises(HTTPException) as refused:
        unsubscribing.api.unsubscribe_trigger(subscription_id=theirs.id, ctx=_ctx(mine_ws), db=new_session())
    with pytest.raises(HTTPException) as missing:
        unsubscribing.api.unsubscribe_trigger(subscription_id=MISSING_ID, ctx=_ctx(mine_ws), db=new_session())

    assert (refused.value.status_code, refused.value.detail) == (NOT_FOUND, missing.value.detail), \
        "another workspace's subscription answers as one that does not exist"
    assert missing.value.status_code == NOT_FOUND
    assert _subscription(new_session(), seed.entities[1], f"{seed.app}_PUSH").is_active is True
    assert unsubscribing.client.unsubscribed == [], "Composio is never asked"


def test_a_workspace_still_switches_off_its_own_trigger(unsubscribing, new_session):
    seed = unsubscribing.seed
    mine = _subscription(new_session(), seed.entities[0], f"{seed.app}_PUSH")

    answer = unsubscribing.api.unsubscribe_trigger(subscription_id=mine.id, ctx=_ctx(seed.workspaces[0]),
                                                   db=new_session())

    assert answer == {"status": "unsubscribed", "subscription_id": mine.id}
    assert _subscription(new_session(), seed.entities[0], f"{seed.app}_PUSH").is_active is False
    assert unsubscribing.client.unsubscribed == [f"ti_0_{seed.app.lower()}_push"]


# --- An agent's action switches: the caller's own agents only ----------------------------------


class _Catalogue:
    """The Composio client's ``get_app_actions``: two actions for the seeded app."""

    def __init__(self, app):
        self.actions = [{"name": f"{app}_LIST_REPOS"}, {"name": f"{app}_CREATE_ISSUE"}]
        self.asked = []

    def get_app_actions(self, app_name, **_):
        self.asked.append(app_name)
        return self.actions


def _switches(session, agent_id):
    from core.models.composio import AgentAppFeature

    rows = session.query(AgentAppFeature).filter(AgentAppFeature.agent_id == agent_id).all()
    return sorted((r.action_name, r.enabled) for r in rows)


@pytest.fixture
def switches(two_workspaces, monkeypatch):  # noqa: F811
    _real_modules()
    from api import composio_agent_features as features_api

    catalogue = _Catalogue(two_workspaces.app)
    monkeypatch.setattr(features_api, "get_composio_client", lambda: catalogue)
    return SimpleNamespace(api=features_api, catalogue=catalogue, seed=two_workspaces)


def _each_route(api, app):
    """The four routes, each as a call taking (agent_id, ctx, db)."""
    body = api.BatchFeatureToggleRequest(features=[{"action_name": f"{app}_LIST_REPOS", "enabled": False}])
    return {
        "GET features": lambda a, c, d: api.get_agent_app_features(agent_id=a, app_name=app.lower(), ctx=c, db=d),
        "PUT features": lambda a, c, d: api.update_agent_app_features(agent_id=a, app_name=app.lower(),
                                                                       request=body, ctx=c, db=d),
        "POST enable-all": lambda a, c, d: api.enable_all_features(agent_id=a, app_name=app.lower(), ctx=c, db=d),
        "POST disable-all": lambda a, c, d: api.disable_all_features(agent_id=a, app_name=app.lower(), ctx=c, db=d),
    }


@pytest.mark.parametrize("route", ["GET features", "PUT features", "POST enable-all", "POST disable-all"])
def test_another_workspaces_agent_switches_cannot_be_read_or_changed(switches, new_session, route):
    seed = switches.seed
    call = _each_route(switches.api, seed.app)[route]
    theirs, before = seed.agents[1], _switches(new_session(), seed.agents[1])

    with pytest.raises(HTTPException) as refused:
        call(theirs, _ctx(seed.workspaces[0]), new_session())
    with pytest.raises(HTTPException) as missing:
        call(MISSING_ID, _ctx(seed.workspaces[0]), new_session())

    assert (refused.value.status_code, refused.value.detail) == (NOT_FOUND, missing.value.detail), \
        "another workspace's agent answers as one that does not exist"
    assert _switches(new_session(), theirs) == before == [(f"{seed.app}_LIST_REPOS", True)], "nothing written"
    assert switches.catalogue.asked == [], "nothing read before the check"


def test_a_workspace_still_reads_and_changes_its_own_agents_switches(switches, new_session):
    seed = switches.seed
    mine, ctx, app = seed.agents[0], _ctx(seed.workspaces[0]), seed.app
    routes = _each_route(switches.api, app)

    listed = routes["GET features"](mine, ctx, new_session())
    assert [(a.name, a.enabled) for a in listed] == [(f"{app}_LIST_REPOS", True), (f"{app}_CREATE_ISSUE", False)]

    assert routes["PUT features"](mine, ctx, new_session()) == {"updated": 1, "app_name": app}
    assert _switches(new_session(), mine) == [(f"{app}_LIST_REPOS", False)]
    assert routes["POST enable-all"](mine, ctx, new_session()) == {"enabled": 2, "app_name": app}
    assert _switches(new_session(), mine) == [(f"{app}_CREATE_ISSUE", True), (f"{app}_LIST_REPOS", True)]
    assert routes["POST disable-all"](mine, ctx, new_session()) == {"disabled": 2, "app_name": app}
    assert _switches(new_session(), mine) == [(f"{app}_CREATE_ISSUE", False), (f"{app}_LIST_REPOS", False)]
    assert _switches(new_session(), seed.agents[1]) == [(f"{app}_LIST_REPOS", True)], "the other agent untouched"


def test_the_switch_routes_keep_their_paths_and_take_the_callers_context():
    _real_modules()
    from api import composio_agent_features as features_api
    from core.auth.hybrid import get_request_context_hybrid
    from router_manifest import MANIFEST_ROUTERS, RouterSpec

    base = "/api/composio/agents/{agent_id}/apps/{app_name}"
    served = {(m, r.path): r for r in features_api.router.routes for m in r.methods}
    assert set(served) == {("GET", f"{base}/features"), ("PUT", f"{base}/features"),
                           ("POST", f"{base}/enable-all"), ("POST", f"{base}/disable-all")}
    for route in served.values():
        assert any(d.call is get_request_context_hybrid for d in route.dependant.dependencies), route.path
    composio_at = MANIFEST_ROUTERS.index(RouterSpec("api.composio", optional=True))
    assert MANIFEST_ROUTERS[composio_at + 1] == RouterSpec("api.composio_agent_features", optional=True)


# --- The install-wide catalogue sync: system admins only ---------------------------------------


class _SyncService:
    """``MetadataSyncService``: records the sync it was asked for."""

    ran: list = []

    def __init__(self, db):
        self.db = db

    def run_full_sync(self):
        _SyncService.ran.append("full")
        return {"status": "completed", "apps_synced": 1}

    def run_incremental_sync(self):
        _SyncService.ran.append("incremental")
        return {"status": "completed", "apps_synced": 1}

    def get_sync_history(self, limit):
        return [{"id": 1, "status": "completed"}]


def _caller(system_role, auth_type="clerk"):
    from core.auth.dependencies import RequestContext, UserContext

    if auth_type == "anonymous":  # the local edition's operator, as hybrid._anonymous_context binds it
        user = UserContext(id="operator@local", email="operator@local", system_role="super_admin",
                           raw_claims={"source": "local_operator"})
    else:
        user = UserContext(id="clerk-7", clerk_user_id="clerk-7", system_role=system_role)
    return RequestContext(workspace_id=uuid.uuid4(), user=user, auth_type=auth_type)


@pytest.fixture
def tools_app(monkeypatch):
    """The Tools router with the caller swapped per test; the caller owns its workspace."""
    _real_modules()
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import core.auth.workspace_permission as permission_mod
    from api import tools as tools_api
    from core.auth.hybrid import get_request_context_hybrid
    from core.database.database import get_db

    monkeypatch.setattr(permission_mod, "resolve_workspace_role", lambda db, ctx: "owner")
    monkeypatch.setattr(tools_api, "composio_available", lambda: True)
    monkeypatch.setattr(tools_api, "in_flight_sync_job", lambda db: None)
    monkeypatch.setattr(tools_api, "MetadataSyncService", _SyncService)
    monkeypatch.setattr(_SyncService, "ran", [])
    state = SimpleNamespace(ctx=None)
    app = FastAPI()
    app.include_router(tools_api.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: state.ctx
    app.dependency_overrides[get_db] = lambda: None
    state.client = TestClient(app)
    return state


def test_a_workspace_owner_who_is_not_a_system_admin_cannot_sync_the_install(tools_app):
    tools_app.ctx = _caller("user")

    synced = tools_app.client.post("/api/tools/sync")
    history = tools_app.client.get("/api/tools/sync/history")

    assert (synced.status_code, history.status_code) == (FORBIDDEN, FORBIDDEN)
    assert _SyncService.ran == [], "no sync started"


@pytest.mark.parametrize(("system_role", "auth_type"), [
    ("admin", "clerk"), ("super_admin", "clerk"), ("super_admin", "anonymous"),
])
def test_a_system_admin_and_the_local_operator_sync_the_install(tools_app, system_role, auth_type):
    tools_app.ctx = _caller(system_role, auth_type)

    synced = tools_app.client.post("/api/tools/sync")
    history = tools_app.client.get("/api/tools/sync/history")

    assert synced.status_code == OK and synced.json()["status"] == "completed"
    assert history.status_code == OK and history.json()["jobs"] == [{"id": 1, "status": "completed"}]
    assert _SyncService.ran == ["full"]
