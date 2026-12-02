"""PRD-286 Wave 2 — a workspace's apps: connected, used by its agents, or needing connecting.

R7: every listing lists ``active`` apps only (the Tools page's ``/api/tools/connected``, the
``GET /api/tools`` index, Auto's ``platform_list_connected_apps``); the two HTTP listings still
settle a pending row from Composio first. §4.2: ``needs_connecting`` is worked out from the agents,
never stored: an app an agent of this workspace has assigned and switched on that the workspace has
not connected, named with those agents. Each connected app carries its agents. An agent save may
assign a connected app or one the agent already has; a new agent connected apps only, and the agent
read marks each app ``connected``. ``GET /api/tools/marketplace?exclude_connected=true`` leaves the
connected apps out before the count and the page. All on the real database, on Wave 1's seed.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace

import pytest

from tests.test_prd286_w1_connected_means_connected import (  # noqa: F401 (engine, routes, two_workspaces: fixtures)
    _Client, _account, engine, routes, two_workspaces,
)


@pytest.fixture
def w2(two_workspaces, new_session):  # noqa: F811
    """Wave 1's two workspaces, and in the first: a second agent ('Writer'), an ephemeral clone, an
    agent switched off ('Idle', ``inactive``: it has the connected app, the app both others need and
    one only it needs), an app both agents need (cached, not connected: its row is
    ``disconnected``), one switched off for Writer, a legacy ``added`` row; in the second, an app
    its agent needs that has no cache entry. Only Builder and Writer are agents in use."""
    from sqlalchemy import text

    from core.models.composio import ComposioConnection
    from core.models.composio_cache import ComposioAppCache

    seed = two_workspaces
    tag = seed.app[3:]
    seed.need, seed.free, seed.off, seed.theirs, seed.legacy, seed.idle_app = (f"W2{k}{tag}" for k in "NFOTLI")
    s = new_session()
    s.add(ComposioAppCache(app_name=seed.need, app_slug=seed.need.lower(), display_name="Need", status="ACTIVE",
                           logo_url="https://logos.example/need.svg", categories=["crm"], auth_schemes=["OAUTH2"],
                           action_count=4, trigger_count=1, description="Need, for teams.",
                           app_metadata={"triggers": [{"name": f"{seed.need}_NEW", "display_name": "New"}]}))
    s.add(ComposioAppCache(app_name=seed.free, app_slug=seed.free.lower(), display_name="Free", status="ACTIVE",
                           categories=[], auth_schemes=["NO_AUTH"]))

    def agent(ws, name, kind="custom", status="active"):
        return s.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status) "
                              "VALUES (:n, :k, CAST(:w AS uuid), :s) RETURNING id"),
                         {"n": name, "k": kind, "w": str(ws), "s": status}).scalar()

    def assign(agent_id, app, active=True):
        s.execute(text("INSERT INTO agent_app_assignments (agent_id, app_name, app_type, is_active) "
                       "VALUES (:a, :app, 'EXTERNAL', :on)"), {"a": agent_id, "app": app, "on": active})

    mine, theirs = seed.workspaces
    seed.writer, seed.ghost = agent(mine, "Writer"), agent(mine, "Ghost", "ephemeral")
    seed.idle = agent(mine, "Idle", status="inactive")
    for agent_id in (seed.agents[0], seed.writer, seed.ghost, seed.idle):
        assign(agent_id, seed.need)
    for app in (seed.app, seed.idle_app):
        assign(seed.idle, app)
    assign(seed.writer, seed.off, active=False)
    assign(seed.ghost, seed.legacy)
    assign(seed.agents[1], seed.theirs.lower())  # assignments are not always upper-case
    s.add(ComposioConnection(entity_id=seed.entities[0], app_name=seed.need, status="disconnected"))
    s.add(ComposioConnection(entity_id=seed.entities[0], app_name=seed.legacy, status="added"))
    s.commit()
    s.close()
    yield seed
    t = new_session.sweep()
    t.execute(text("DELETE FROM composio_apps_cache WHERE app_name IN (:a, :b)"), {"a": seed.need, "b": seed.free})
    t.execute(text("DELETE FROM agent_app_assignments WHERE agent_id IN (:a, :b, :c)"),
              {"a": seed.writer, "b": seed.ghost, "c": seed.idle})
    t.commit()
    t.close()


def _ctx(seed, n=0):
    return SimpleNamespace(workspace_id=seed.workspaces[n])


def _need_entry(seed):
    return {"app_name": seed.need, "display_name": "Need", "description": "Need, for teams.",
            "logo_url": "https://logos.example/need.svg", "categories": ["crm"], "action_count": 4,
            "trigger_count": 1, "auth_schemes": ["OAUTH2"],
            "triggers": [{"name": f"{seed.need}_NEW", "display_name": "New"}],
            "agents": [{"id": seed.agents[0], "name": "Builder"}, {"id": seed.writer, "name": "Writer"}],
            "reason": "agents"}  # PRD-286 W5: why it needs connecting


# --- needs_connecting: one rule, worked out from the agents ---------------------------------


def test_an_app_this_workspaces_agents_need_that_is_not_connected_needs_connecting(w2, new_session):
    from core.composio.workspace_apps import needs_connecting

    waiting = needs_connecting(new_session(), w2.workspaces[0])

    assert waiting == [_need_entry(w2)], (
        "the connected app, the switched-off one, the ephemeral clone's, the inactive agent's and the other "
        "workspace's are left out")


def test_an_agent_not_in_use_puts_no_app_on_the_list_and_is_named_on_none(w2, new_session):
    """An inactive agent is not in use (the agent factory refuses to run it): an app only it needs
    does not need connecting, and it is not named on an app it shares, connected or not."""
    from core.agent_statuses import INACTIVE_AGENT_STATUSES
    from core.composio.workspace_apps import agents_by_app, needs_connecting

    s = new_session()
    by_app = agents_by_app(s, w2.workspaces[0])

    assert "inactive" in INACTIVE_AGENT_STATUSES
    assert w2.idle_app not in by_app and w2.idle_app not in [e["app_name"] for e in needs_connecting(s, w2.workspaces[0])]
    assert by_app[w2.app] == [{"id": w2.agents[0], "name": "Builder"}], "the connected app names Builder only"
    assert w2.idle not in [agent["id"] for agent in by_app[w2.need]]


def test_an_app_the_catalogue_does_not_hold_shows_its_name(w2, new_session):
    from core.composio.workspace_apps import needs_connecting

    (entry,) = needs_connecting(new_session(), w2.workspaces[1])

    assert entry == {"app_name": w2.theirs, "display_name": w2.theirs, "description": None, "logo_url": None,
                     "categories": [], "action_count": 0, "trigger_count": 0, "auth_schemes": [], "triggers": [],
                     "agents": [{"id": w2.agents[1], "name": "Builder"}], "reason": "agents"}


def test_connecting_the_app_takes_it_off_the_list(w2, new_session):
    from sqlalchemy import text

    from core.composio.workspace_apps import needs_connecting

    s = new_session()
    s.execute(text("UPDATE composio_connections SET status = 'active', connection_id = 'ca_need' "
                   "WHERE entity_id = :e AND app_name = :app"), {"e": w2.entities[0], "app": w2.need})
    s.commit()

    assert needs_connecting(new_session(), w2.workspaces[0]) == []


# --- the listings: active only, each app with its agents -------------------------------------


def test_the_tools_page_lists_connected_apps_with_their_agents_and_what_needs_connecting(w2, routes, new_session):  # noqa: F811
    routes.monkeypatch.setattr(routes.tools, "get_composio_client", lambda: pytest.fail("nothing is pending"))

    answer = routes.tools.connected(ctx=_ctx(w2), db=new_session())

    assert set(answer) == {"apps", "total", "needs_connecting"}
    assert [(a["app_name"], a["status"], a["agents"]) for a in answer["apps"]] == [
        (w2.app, "active", [{"id": w2.agents[0], "name": "Builder"}])]
    assert answer["total"] == 1
    assert answer["needs_connecting"] == [_need_entry(w2)]


def test_the_tools_page_still_settles_a_pending_row_first_and_lists_it_once_active(w2, routes, new_session):  # noqa: F811
    from core.models.composio import ComposioConnection

    s = new_session()
    s.add(ComposioConnection(entity_id=w2.entities[0], app_name=w2.free, status="pending"))
    s.commit()
    routes.monkeypatch.setattr(routes.tools, "get_composio_client",
                               lambda: _Client(_account("ca_free", "ACTIVE", slug=w2.free.lower())))

    answer = routes.tools.connected(ctx=_ctx(w2), db=new_session())

    assert sorted(a["app_name"] for a in answer["apps"]) == sorted([w2.app, w2.free])
    assert routes.fired.first_integration == [w2.workspaces[0]]


def test_a_pending_row_composio_has_not_finished_is_not_listed(w2, routes, new_session):  # noqa: F811
    from core.models.composio import ComposioConnection

    s = new_session()
    s.add(ComposioConnection(entity_id=w2.entities[0], app_name=w2.free, status="pending"))
    s.commit()
    routes.monkeypatch.setattr(routes.tools, "get_composio_client",
                               lambda: _Client(_account("ca_new", "INITIATED", slug=w2.free.lower())))

    answer = routes.tools.connected(ctx=_ctx(w2), db=new_session())

    assert [a["app_name"] for a in answer["apps"]] == [w2.app]


def test_the_tools_index_answers_the_same_from_the_database_alone(w2, routes, new_session):  # noqa: F811
    from core.models.composio import ComposioConnection

    s = new_session()
    s.add(ComposioConnection(entity_id=w2.entities[0], app_name=w2.free, status="pending", connection_id="ca_free"))
    s.commit()
    routes.monkeypatch.setattr(routes.tools, "get_composio_client", lambda: pytest.fail("the index asks no one"))

    answer = routes.tools.tools_index(ctx=_ctx(w2), db=new_session())

    assert [a["app_name"] for a in answer["apps"]] == [w2.app], "a pending row is not connected, even with an id"
    assert answer["total"] == 1 and answer["needs_connecting"] == [_need_entry(w2)]
    assert answer["routes"]["connected"] == "/api/tools/connected"


def test_auto_lists_connected_apps_and_names_the_agents_that_need_the_rest(w2, new_session):
    from modules.tools.discovery.handlers_workspace import list_connected_apps

    answer = asyncio.run(list_connected_apps(new_session(), w2.workspaces[0], {}))

    assert [(a["app_name"], a["status"], a["assigned_to_agents"]) for a in answer["connected_apps"]] == [
        (w2.app, "active", 1)]
    assert answer["needs_connecting"] == [{"app_name": w2.need, "display_name": "Need", "agents": ["Builder", "Writer"],
                                          "reason": "agents"}]


# --- the catalogue filter --------------------------------------------------------------------


def test_the_catalogue_leaves_connected_apps_out_before_the_count_and_the_page(w2, new_session):
    import tests.conftest as _conftest

    _conftest._restore_real_app_modules()
    from api import tools as tools_api

    from sqlalchemy import text

    tag = w2.app[3:]
    s = new_session()  # Wave 1's seed lists a trigger as a bare name; the catalogue's answer takes objects only
    s.execute(text("UPDATE composio_apps_cache SET metadata = CAST('{}' AS jsonb) WHERE app_name = :app"), {"app": w2.app})
    s.commit()

    def page(exclude, limit=100):
        return tools_api.marketplace(category=None, search=tag, limit=limit, offset=0, exclude_connected=exclude,
                                     ctx=_ctx(w2), db=new_session())

    everything, left = page(False), page(True)
    first = page(True, limit=1)

    assert sorted(a.app_name for a in everything.apps) == sorted([w2.app, w2.need, w2.free])
    assert everything.total_apps == 3
    assert sorted(a.app_name for a in left.apps) == sorted([w2.need, w2.free]) and left.total_apps == 2
    assert [a.is_connected for a in everything.apps if a.app_name == w2.app] == [True]
    assert len(first.apps) == 1 and first.total_apps == 2, "the count is the filtered catalogue's, not the page's"


# --- the agent save and the agent read -------------------------------------------------------


def _agents_api():
    import tests.conftest as _conftest

    _conftest._restore_real_app_modules()
    from api import agents as agents_api

    return agents_api


def test_a_save_keeps_the_agents_own_apps_and_refuses_a_new_unconnected_one(w2, new_session):
    api = _agents_api()
    ids = [api._stable_tool_id(app) for app in (w2.app, w2.need, w2.theirs, w2.off)]

    builder = api._resolve_tool_ids_to_app_names(new_session(), _ctx(w2), ids, w2.agents[0])
    writer = api._resolve_tool_ids_to_app_names(new_session(), _ctx(w2), ids, w2.writer)

    assert sorted(builder) == sorted([w2.app, w2.need]), "connected, or already this agent's"
    assert sorted(writer) == sorted([w2.app, w2.need]), "a switched-off assignment is not the agent's"


def test_a_new_agent_may_be_given_connected_apps_only(w2, new_session):
    api = _agents_api()
    ids = [api._stable_tool_id(app) for app in (w2.app, w2.need)]

    assert api._resolve_tool_ids_to_app_names(new_session(), _ctx(w2), ids) == [w2.app]


def test_the_agent_read_marks_each_assigned_app_connected_or_not(w2, new_session):
    from core.models import Agent

    api = _agents_api()
    s = new_session()
    builder = s.query(Agent).filter(Agent.id == w2.agents[0]).one()
    s.expunge(builder)
    builder.workspace_id = None  # as a global agent: the caller's workspace decides, never the agent's

    tools = api._build_agent_tools_list(builder, s, api.active_app_names(s, w2.workspaces[0]))

    assert sorted((t["name"], t["connected"]) for t in tools) == sorted([(w2.app, True), (w2.need, False)])


def test_the_single_agent_read_and_update_mark_connected_from_the_callers_workspace(w2, new_session, monkeypatch):
    from core.models import AgentUpdate

    api = _agents_api()
    reads, built = [], []
    real_read = api.active_app_names
    monkeypatch.setattr(api, "active_app_names", lambda db, ws: reads.append(ws) or real_read(db, ws))
    monkeypatch.setattr(api, "_build_agent_response",
                        lambda agent, db, *, connected, tasks_completed=None: built.append(connected) or agent)
    monkeypatch.setattr(api, "_reindex_agent_embedding", lambda agent, db: None)

    async def detail(response, *_args):
        return response

    monkeypatch.setattr(api, "agent_detail", detail)
    ctx = SimpleNamespace(workspace_id=w2.workspaces[0], user=None)

    asyncio.run(api.get_agent(w2.agents[0], groups=None, ctx=ctx, db=new_session()))
    api.update_agent(w2.agents[0], AgentUpdate(), ctx=ctx, db=new_session())

    assert reads == [w2.workspaces[0], w2.workspaces[0]]
    assert built == [{w2.app}, {w2.app}]


def test_the_agent_list_reads_the_connected_apps_once_not_once_per_agent(w2, new_session, monkeypatch):
    """The Agents page lists every agent: the ``connected`` flags cost one read for the list."""
    api = _agents_api()
    reads, built = [], []
    real_read = api.active_app_names
    monkeypatch.setattr(api, "active_app_names", lambda db, ws: reads.append(ws) or real_read(db, ws))
    monkeypatch.setattr(api, "_build_agent_response",
                        lambda agent, db, tasks_completed=None, connected=None:
                        built.append((agent.id, connected)) or SimpleNamespace(id=agent.id))

    api.list_agents.__wrapped__(  # the list itself, without its availability wrapper
        skip=0, limit=100, status=None, agent_type=None, priority_level=None, search=None,
        include_workspace_system=False, ctx=SimpleNamespace(workspace_id=w2.workspaces[0], user=None),
        db=new_session())

    assert reads == [w2.workspaces[0]]
    assert sorted(agent_id for agent_id, _ in built) == sorted([w2.agents[0], w2.writer, w2.idle]), (
        "the ephemeral clone is not listed; an inactive agent is")
    assert {frozenset(connected) for _, connected in built} == {frozenset({w2.app})}, "every agent gets the one set"


def test_an_agent_given_the_connected_apps_never_reads_them_again(w2, new_session, monkeypatch):
    from core.models import Agent

    api = _agents_api()
    monkeypatch.setattr(api, "active_app_names", lambda db, ws: pytest.fail("read once by the list, not per agent"))
    s = new_session()
    builder = s.query(Agent).filter(Agent.id == w2.agents[0]).one()

    tools = api._build_agent_tools_list(builder, s, {w2.app})

    assert sorted((t["name"], t["connected"]) for t in tools) == sorted([(w2.app, True), (w2.need, False)])


def test_the_connected_apps_are_read_per_workspace_and_none_without_one(w2, new_session):
    from core.composio.workspace_apps import active_app_names

    assert w2.app in active_app_names(new_session(), w2.workspaces[1])
    assert active_app_names(new_session(), uuid.uuid4()) == set()
    assert active_app_names(new_session(), None) == set()


# --- an install writes no connection row; an app that needs no sign-in is connected (D2) ------


def _rows_of(session, entity_pk):
    from core.models.composio import ComposioConnection

    rows = session.query(ComposioConnection).filter(ComposioConnection.entity_id == entity_pk).all()
    return {row.app_name: row.status for row in rows}


def test_an_install_connects_an_app_that_needs_no_sign_in_and_writes_nothing_for_the_rest(w2, new_session, monkeypatch):
    import core.composio.client as cc
    from modules.tools.discovery.cascade_installer import _connect_no_sign_in_apps

    monkeypatch.setattr(cc, "composio_available", lambda: True)
    s = new_session()

    connected = _connect_no_sign_in_apps(s, w2.workspaces[1], [w2.free.lower(), w2.need, w2.theirs])

    assert connected == [w2.free]
    rows = _rows_of(s, w2.entities[1])
    assert rows.get(w2.free) == "active" and w2.need not in rows and w2.theirs not in rows
    s.rollback()  # flushed in the install's transaction, never committed by the cascade
    assert w2.free not in _rows_of(new_session(), w2.entities[1])


def test_an_install_without_composio_configured_connects_nothing(w2, new_session, monkeypatch):
    import core.composio.client as cc
    from modules.tools.discovery.cascade_installer import _connect_no_sign_in_apps

    monkeypatch.setattr(cc, "composio_available", lambda: False)
    s = new_session()

    assert _connect_no_sign_in_apps(s, w2.workspaces[1], [w2.free]) == []
    assert w2.free not in _rows_of(s, w2.entities[1])


def test_copying_an_agents_apps_writes_no_connection_row(w2, new_session):
    from sqlalchemy import text

    from modules.tools.discovery.cascade_installer import _copy_tool_assignments

    s = new_session()
    if not s.execute(text("SELECT to_regclass('agent_tool_assignments') IS NOT NULL")).scalar():
        pytest.skip("agent_tool_assignments is an alembic-only table")
    source = s.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status) "
                            "VALUES ('Source', 'custom', CAST(:w AS uuid), 'active') RETURNING id"),
                       {"w": str(w2.workspaces[1])}).scalar()
    s.execute(text("INSERT INTO agent_tool_assignments (agent_id, tool_id, enabled, created_at, updated_at) "
                   "VALUES (:a, :t, true, NOW(), NOW())"), {"a": source, "t": w2.need.lower()})
    try:
        copied = _copy_tool_assignments(s, source, w2.agents[1], w2.workspaces[1])

        assert copied == [w2.need]
        assigned = s.execute(text("SELECT app_name FROM agent_app_assignments WHERE agent_id = :a AND is_active"),
                             {"a": w2.agents[1]}).scalars().all()
        assert w2.need in assigned, "the agent gets the app"
        assert w2.need not in _rows_of(s, w2.entities[1]), "and the workspace no connection row for it"
    finally:
        s.rollback()
