"""PRD-318 US-302 (Who can use it, D1 & D12) backend tests:
- 302.1: agents_who_can_use_apps includes both explicitly ticked and inheriting (0-row) agents,
         while agents_by_app keeps its explicit-only meaning so needs_connecting is unchanged.
- 302.4: All 4 states of an agent (no rows, all off, some on, back to every app) tested end-to-end
         through _sync_agent_tool_assignments + _build_agent_response + may_use_app.
- 302.5: GET /api/agents/{agent_id}/integrations returns only connector/MCP names & reachability
         (no URLs/addresses, no credential IDs), accessible to an editor while /api/partner-packs
         and /api/mcp-connectors remain gated on workspace:manage.
- 302.6: assign_tool_to_agent refuses an app not in the catalogue with closest catalogue names
         and writes zero assignment rows (preserving the agent's every-app inheritance).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi import HTTPException

from api.agents import _build_agent_response, _sync_agent_tool_assignments, get_agent_integrations
from core.auth.dependencies import RequestContext
from core.composio.agent_apps import agents_using_apps, app_access_mode, inherits_workspace_apps, may_use_app
from core.composio.workspace_apps import agents_by_app, agents_who_can_use_apps, needs_connecting
from core.models import Agent, Workspace
from core.models.composio_cache import AgentAppAssignment, ComposioAppCache
from modules.tools.discovery.handlers_assignments import assign_tool_to_agent


def _make_workspace(db) -> object:
    ws_id = uuid4()
    db.add(Workspace(id=ws_id, name=f"us302-{ws_id.hex[:8]}", slug=f"us302-{ws_id.hex[:8]}"))
    db.flush()
    return ws_id


def _make_agent(db, ws_id, name: str, *, configuration=None, is_system_agent: bool = False, status: str = "active") -> Agent:
    agent = Agent(
        name=name,
        agent_type="custom",
        status=status,
        workspace_id=ws_id,
        configuration=configuration or {},
        is_system_agent=is_system_agent,
    )
    db.add(agent)
    db.flush()
    return agent


def _seed_app(db, app_name: str, display_name: str) -> ComposioAppCache:
    existing = db.query(ComposioAppCache).filter(ComposioAppCache.app_name == app_name).first()
    if existing:
        return existing
    row = ComposioAppCache(
        app_name=app_name,
        app_slug=app_name.lower(),
        display_name=display_name,
        categories=["productivity"],
        auth_schemes=["OAUTH2"],
        action_count=5,
        trigger_count=0,
    )
    db.add(row)
    db.flush()
    return row


def _ctx(ws_id, role: str = "owner") -> RequestContext:
    return RequestContext(
        auth_type="local",
        workspace_id=ws_id,
        user=SimpleNamespace(id=1, email="u@example.com", role=role),
    )


def test_302_1_who_can_use_includes_inheriting_agents_while_needs_connecting_unchanged(db_session):
    db = db_session
    ws_id = _make_workspace(db)
    _seed_app(db, "GMAIL", "Gmail")
    _seed_app(db, "SLACK", "Slack")
    _seed_app(db, "NOTION", "Notion")

    _make_agent(db, ws_id, "Alpha Inheriting")
    ticked_gmail = _make_agent(db, ws_id, "Beta Gmail Only")
    all_off = _make_agent(db, ws_id, "Gamma All Off")

    db.add_all([
        AgentAppAssignment(agent_id=ticked_gmail.id, app_name="GMAIL", app_type="EXTERNAL", is_active=True, config={}),
        AgentAppAssignment(agent_id=ticked_gmail.id, app_name="NOTION", app_type="EXTERNAL", is_active=True, config={}),
        AgentAppAssignment(agent_id=all_off.id, app_name="GMAIL", app_type="EXTERNAL", is_active=False, config={}),
    ])
    db.flush()

    who = agents_who_can_use_apps(db, ws_id, ["GMAIL", "SLACK"])
    assert [a["name"] for a in who["GMAIL"]] == ["Alpha Inheriting", "Beta Gmail Only"]
    assert {a["name"]: a["via"] for a in who["GMAIL"]} == {
        "Alpha Inheriting": "all_apps",
        "Beta Gmail Only": "assigned",
    }
    assert [a["name"] for a in who["SLACK"]] == ["Alpha Inheriting"]

    # agents_by_app keeps explicit-only meaning for Needs connecting (NOTION needed only by Beta, not Alpha).
    explicit = agents_by_app(db, ws_id)
    assert [a["name"] for a in explicit.get("GMAIL", [])] == ["Beta Gmail Only"]
    assert "SLACK" not in explicit
    with patch("core.composio.gate.composio_disabled_reason", return_value=None):
        waiting = needs_connecting(db, ws_id, connected={"GMAIL", "SLACK"}, agents=explicit, expired=set())
    assert [w["app_name"] for w in waiting] == ["NOTION"]
    assert [a["name"] for a in waiting[0]["agents"]] == ["Beta Gmail Only"]


def test_302_4_four_states_of_agent_app_access(db_session):
    db = db_session
    ws_id = _make_workspace(db)
    gmail = _seed_app(db, "GMAIL", "Gmail")
    _seed_app(db, "SLACK", "Slack")
    agent = _make_agent(db, ws_id, "Four-State Agent")
    ctx = _ctx(ws_id)

    # State 1: No rows -> every connected app ('all')
    assert inherits_workspace_apps(db, agent.id) is True
    assert app_access_mode(db, agent.id) == "all"
    assert may_use_app(db, agent.id, "GMAIL") is True
    assert may_use_app(db, agent.id, "SLACK") is True
    resp1 = _build_agent_response(agent, db, connected={"GMAIL", "SLACK"})
    assert resp1.app_access_mode == "all"

    # State 2: All off ('selected' with empty tool_ids from 0-row start)
    with patch("api.agents.active_app_names", return_value={"GMAIL", "SLACK"}):
        _sync_agent_tool_assignments(db, ctx, agent, [], app_access_mode="selected")
        db.flush()
    assert inherits_workspace_apps(db, agent.id) is False
    assert app_access_mode(db, agent.id) == "selected"
    assert may_use_app(db, agent.id, "GMAIL") is False
    assert may_use_app(db, agent.id, "SLACK") is False
    resp2 = _build_agent_response(agent, db, connected={"GMAIL", "SLACK"})
    assert resp2.app_access_mode == "selected"

    # State 3: Some on ('selected' with Gmail only)
    with patch("api.agents.active_app_names", return_value={"GMAIL", "SLACK"}):
        _sync_agent_tool_assignments(db, ctx, agent, [gmail.id], app_access_mode="selected")
        db.flush()
    assert app_access_mode(db, agent.id) == "selected"
    assert may_use_app(db, agent.id, "GMAIL") is True
    assert may_use_app(db, agent.id, "SLACK") is False

    # State 4: Back to every app ('all')
    _sync_agent_tool_assignments(db, ctx, agent, [], app_access_mode="all")
    db.flush()
    assert inherits_workspace_apps(db, agent.id) is True
    assert app_access_mode(db, agent.id) == "all"
    assert may_use_app(db, agent.id, "GMAIL") is True
    assert may_use_app(db, agent.id, "SLACK") is True

    # Invalid mode is rejected with 422
    with pytest.raises(HTTPException) as exc:
        _sync_agent_tool_assignments(db, ctx, agent, [], app_access_mode="invalid")
    assert exc.value.status_code == 422


def test_302_5_agent_integrations_read_only_seam_for_editor_no_secrets_or_urls(db_session):
    db = db_session
    ws_id = _make_workspace(db)
    agent = _make_agent(
        db, ws_id, "Editor Visible Agent",
        configuration={"partner_packs": ["acmeapi"], "mcp_servers": ["githubmcp"]},
    )

    fake_pack_reaching = SimpleNamespace(
        pack=SimpleNamespace(name="acmeapi", title="Acme API"),
        agents=(agent.id,),
        credential_id=99,
        module_id=None,
    )
    fake_pack_other = SimpleNamespace(
        pack=SimpleNamespace(name="billingapi", title="Billing API"),
        agents=(agent.id + 50,),
        credential_id=100,
        module_id=None,
    )
    fake_mcp_reaching = SimpleNamespace(
        name="githubmcp",
        display_name="GitHub MCP",
        endpoint_url="https://secret-internal.corp/mcp",
        credential_id=101,
        agents=(agent.id,),
    )
    fake_mcp_other = SimpleNamespace(
        name="jiramcp",
        display_name="Jira MCP",
        endpoint_url="https://jira-internal.corp/mcp",
        credential_id=102,
        agents=(agent.id + 50,),
    )

    with patch("modules.tools.partner.offer.partner_tools_enabled", return_value=True), \
         patch("modules.tools.partner.store.installed_packs", return_value=[fake_pack_reaching, fake_pack_other]), \
         patch("modules.tools.mcp_out.registry.installed_mcp_servers", return_value=[fake_mcp_reaching, fake_mcp_other]):
        # Editor can read the agent-scoped integrations summary
        summary = get_agent_integrations(agent.id, ctx=_ctx(ws_id, role="editor"), db=db)

    assert summary == {
        "connectors": [
            {"name": "acmeapi", "title": "Acme API", "reaching": True},
            {"name": "billingapi", "title": "Billing API", "reaching": False},
        ],
        "mcp_servers": [
            {"name": "githubmcp", "display_name": "GitHub MCP", "reaching": True},
            {"name": "jiramcp", "display_name": "Jira MCP", "reaching": False},
        ],
    }
    # Strictly no addresses, URLs, or credential IDs leaked
    serialized = str(summary)
    assert "secret-internal" not in serialized
    assert "endpoint_url" not in serialized
    assert "credential_id" not in serialized

    # Verify /api/partner-packs and /api/mcp-connectors remain gated on workspace:manage
    from api.mcp_connectors import router as mcp_router
    from api.partner_packs import router as packs_router

    for r in (*packs_router.routes, *mcp_router.routes):
        cells = [
            c.cell_contents
            for d in getattr(r, "dependencies", [])
            for c in (getattr(d.dependency, "__closure__", None) or ())
        ]
        assert "workspace:manage" in cells, f"Route {r.path} lost workspace:manage gate"


def test_302_6_assign_unknown_app_refused_with_closest_names_and_keeps_inheritance(db_session):
    db = db_session
    ws_id = _make_workspace(db)
    _seed_app(db, "GMAIL", "Gmail")
    _seed_app(db, "GOOGLEDRIVE", "Google Drive")
    _seed_app(db, "GITHUB", "GitHub")
    agent = _make_agent(db, ws_id, "Auto Target")

    assert inherits_workspace_apps(db, agent.id) is True
    result = asyncio.run(assign_tool_to_agent(db, ws_id, {"agent_id": agent.id, "app_name": "GMAILL"}))
    assert result["success"] is False
    assert "not in the app catalogue" in result["error"]
    assert any("GMAIL" in m for m in result["closest_matches"])
    # Agent still has 0 rows and keeps every-app inheritance!
    assert inherits_workspace_apps(db, agent.id) is True
    assert db.query(AgentAppAssignment).filter(AgentAppAssignment.agent_id == agent.id).count() == 0


def test_302_review_edge_cases_paused_status_selected_without_tool_ids_and_module_state(db_session):
    """Regression coverage for adversarial review findings:
    - paused/disabled/suspended agents excluded from agents_using_apps
    - app_access_mode='selected' with tool_ids=None preserves existing rows & cleans up __NONE__
    - module-owned connectors use module_state_for_pack (module OFF -> reaching=False)
    """
    from api.agents import _sync_agent_tool_assignments, get_agent_integrations

    db = db_session
    ws_id = _make_workspace(db)
    _seed_app(db, "SLACK", "Slack")
    active = _make_agent(db, ws_id, "Active Bot", status="active")
    paused = _make_agent(db, ws_id, "Paused Bot", status="paused")
    disabled = _make_agent(db, ws_id, "Disabled Bot", status="disabled")

    who = agents_using_apps(db, ws_id, ["SLACK"])["SLACK"]
    assert [a["id"] for a in who] == [active.id]
    assert paused.id not in [a["id"] for a in who]
    assert disabled.id not in [a["id"] for a in who]

    # Selected mode with tool_ids=None on an agent with no rows seeds exactly 1 inactive sentinel row
    with patch("api.agents.active_app_names", return_value=set()):
        _sync_agent_tool_assignments(db, _ctx(ws_id), active, tool_ids=None, app_access_mode="selected")
        db.flush()
    assert app_access_mode(db, active.id) == "selected"
    rows = db.query(AgentAppAssignment).filter(AgentAppAssignment.agent_id == active.id).all()
    assert len(rows) == 1 and rows[0].app_name == "__NONE__" and rows[0].is_active is False

    # Assigning a real app deletes the __NONE__ sentinel row; subsequent mode='selected' with tool_ids=None preserves it
    with patch("api.agents._resolve_tool_ids_to_app_names", return_value=["SLACK"]):
        _sync_agent_tool_assignments(db, _ctx(ws_id), active, tool_ids=[1], app_access_mode="selected")
        db.flush()
    _sync_agent_tool_assignments(db, _ctx(ws_id), active, tool_ids=None, app_access_mode="selected")
    db.flush()
    rows = db.query(AgentAppAssignment).filter(AgentAppAssignment.agent_id == active.id).all()
    assert [(r.app_name, r.is_active) for r in rows] == [("SLACK", True)]

    # Module-owned connector respects module_state_for_pack (module off -> reaching=False)
    mod_pack = SimpleNamespace(
        pack=SimpleNamespace(name="warroom", title="War Room"),
        agents=(),
        credential_id=None,
        module_id="war_room",
    )
    with patch("modules.tools.partner.offer.partner_tools_enabled", return_value=True), \
         patch("modules.tools.partner.store.installed_packs", return_value=[mod_pack]), \
         patch("modules.tools.partner.offer.module_state_for_pack", return_value=None), \
         patch("modules.tools.mcp_out.registry.installed_mcp_servers", return_value=[]):
        summary = get_agent_integrations(active.id, ctx=_ctx(ws_id, role="editor"), db=db)
    assert summary["connectors"] == [{"name": "warroom", "title": "War Room", "reaching": False}]
