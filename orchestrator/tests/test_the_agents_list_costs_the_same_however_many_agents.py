"""GET /api/agents/ takes a fixed number of statements, loads no large column it does not send, and answers each
agent's skills, plugins and apps as before; the tools a skill names that a session lacks are on the single read.

On the real database: every agent has its own plugin and app, so a read per agent, per plugin or per app shows up
as more statements.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event

from api import agents as agents_api
from core.models.composio_cache import AgentAppAssignment, ComposioAppCache
from core.models.core import Agent, Skill
from core.models.marketplace_plugins import AgentAssignedPlugin, MarketplacePlugin
from tests import helpers_prd288_w1_modules as h

NEVER_SENT = ("semantic_embedding", "custom_persona_prompt", "prompt_template", "implementation", "tools_schema",
              "long_description", "composio_apps_cache.metadata")
SKILL_TEXT = "Call platform_submit_report, then platform_made_up_action."


@pytest.fixture
def db(test_engine):
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def client(db, ws):
    app = FastAPI()
    app.include_router(agents_api.router)
    app.dependency_overrides[agents_api.get_db] = lambda: db
    app.dependency_overrides[agents_api.get_request_context_hybrid] = lambda: SimpleNamespace(
        workspace_id=ws, user=None)
    return TestClient(app)


def _agent(db, ws, **fields) -> Agent:
    agent = Agent(**{"name": f"Agent {uuid.uuid4().hex[:8]}", "agent_type": "custom", "status": "active",
                     "owner_type": "workspace", "owner_id": str(ws), "workspace_id": ws, "configuration": {},
                     "semantic_embedding": [0.25, 0.5], "custom_persona_prompt": "Plain and brief.", **fields})
    db.add(agent)
    db.flush()
    return agent


def _skill(db, ws) -> Skill:
    skill = Skill(name=f"skill-{uuid.uuid4().hex[:8]}", description="Writes the report.", skill_type="technical",
                  workspace_id=ws, is_active=True, prompt_template=SKILL_TEXT)
    db.add(skill)
    db.flush()
    return skill


def _give_plugin(db, agent) -> MarketplacePlugin:
    plugin = MarketplacePlugin(slug=f"plugin-{uuid.uuid4().hex[:8]}", name="Reports", version="1.2.0",
                               description="Makes reports.", long_description="Long.", skills_count=3,
                               commands_count=2)
    db.add(plugin)
    db.flush()
    db.add(AgentAssignedPlugin(agent_id=agent.id, plugin_id=plugin.id, priority=0))
    db.flush()
    return plugin


def _give_app(db, agent, *, active=True, assigned_as=str.upper) -> ComposioAppCache:
    name = f"APP{uuid.uuid4().hex[:8]}".upper()
    entry = ComposioAppCache(app_name=name, app_slug=name.lower(), display_name="App", description="An app.",
                             logo_url="https://logos.example/app.svg", categories=["crm", "sales"],
                             app_metadata={"triggers": [{"name": "NEW"}]})
    db.add(entry)
    db.flush()
    db.add(AgentAppAssignment(agent_id=agent.id, app_name=assigned_as(name), app_type="EXTERNAL",
                              is_active=active, config={"folder": "in"}))
    db.flush()
    return entry


def _staffed(db, ws) -> Agent:
    agent = _agent(db, ws, skills=[_skill(db, ws), _skill(db, ws)])
    _give_plugin(db, agent)
    _give_app(db, agent)
    return agent


def _listed(db, client, query=""):
    """The list's rows, and the SELECTs it ran, with nothing left over in the session from the setup."""
    db.commit()
    db.expunge_all()
    ran, bind = [], db.get_bind()

    def record(_conn, _cursor, statement, *_args):
        if statement.lstrip().upper().startswith("SELECT"):
            ran.append(statement)

    event.listen(bind, "before_cursor_execute", record)
    try:
        answer = client.get(f"/api/agents/{query}")
    finally:
        event.remove(bind, "before_cursor_execute", record)
    assert answer.status_code == 200, answer.text
    return answer.json(), ran


def test_six_agents_take_as_many_statements_as_one(db, ws, client):
    _staffed(db, ws)
    one, for_one = _listed(db, client)
    for _ in range(5):
        _staffed(db, ws)
    six, for_six = _listed(db, client)

    assert (len(one), len(six)) == (1, 6)
    assert all(len(row["skills"]) == 2 and len(row["plugins"]) == 1 and len(row["tools"]) == 1 for row in six)
    assert len(for_six) == len(for_one), "\n".join(for_six)


def test_the_list_loads_none_of_the_large_columns_it_does_not_send(db, ws, client):
    _staffed(db, ws)

    _rows, ran = _listed(db, client)

    assert ran and not [(column, sql) for sql in ran for column in NEVER_SENT if column in sql]


def test_each_agent_is_listed_with_its_own_skills_plugins_and_apps(db, ws, client):
    skill = _skill(db, ws)
    staffed = _agent(db, ws, skills=[skill])
    plugin = _give_plugin(db, staffed)
    app = _give_app(db, staffed, assigned_as=str.lower)  # assignments are not always upper-case
    all_off, plain = _agent(db, ws), _agent(db, ws)
    _give_app(db, all_off, active=False)
    ids = (staffed.id, all_off.id, plain.id)
    skill_id, plugin_id, app_id, app_name = skill.id, str(plugin.id), app.id, app.app_name

    rows, _ran = _listed(db, client)
    first, second, third = (next(row for row in rows if row["id"] == agent_id) for agent_id in ids)

    (listed_skill,) = first["skills"]
    assert (listed_skill["id"], listed_skill["description"], listed_skill["skill_type"], listed_skill["is_active"]) == (
        skill_id, "Writes the report.", "technical", True)
    (listed_plugin,) = first["plugins"]
    assert (listed_plugin["plugin_id"], listed_plugin["name"], listed_plugin["version"], listed_plugin["description"],
            listed_plugin["skills_count"], listed_plugin["commands_count"]) == (
        plugin_id, "Reports", "1.2.0", "Makes reports.", 3, 2)
    (tool,) = first["tools"]
    assert (tool["id"], tool["name"], tool["description"], tool["provider"], tool["category"], tool["icon"],
            tool["configuration"], tool["connected"]) == (
        app_id, app_name, "An app.", "Composio", "crm", "https://logos.example/app.svg", {"folder": "in"}, False)
    assert first["performance_metrics"] == {"tasks_completed": 0}
    assert [row["app_access_mode"] for row in (first, second, third)] == ["selected", "selected", "all"]
    assert [(row["skills"], row["plugins"], row["tools"]) for row in (second, third)] == [([], [], [])] * 2


def test_the_list_and_its_pages_are_in_the_order_the_agents_were_made(db, ws, client):
    made = [_agent(db, ws, skills=[_skill(db, ws)]).id, _agent(db, ws).id, _agent(db, ws, skills=[_skill(db, ws)]).id]

    everyone, _ran = _listed(db, client)
    first_page, _ran = _listed(db, client, "?limit=2")
    second_page, _ran = _listed(db, client, "?skip=2&limit=2")

    assert [row["id"] for row in everyone] == made
    assert [row["id"] for row in first_page + second_page] == made


def test_the_tools_a_session_lacks_are_worked_out_for_one_agent_and_never_for_the_list(db, ws, client, monkeypatch):
    skill = _skill(db, ws)
    agent_id, skill_name = _agent(db, ws, skills=[skill]).id, skill.name
    worked_out, real = [], agents_api._session_tool_gaps

    async def no_workspace_gaps(*_args):
        return []

    monkeypatch.setattr("api.agent_session_tools.workspace_gaps", no_workspace_gaps)
    monkeypatch.setattr(agents_api, "_session_tool_gaps",
                        lambda agent, groups=None: worked_out.append(agent.id) or real(agent, groups))

    (row,), _ran = _listed(db, client)
    assert row["session_tool_gaps"] is None and worked_out == []

    detail = client.get(f"/api/agents/{agent_id}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["session_tool_gaps"] == [{
        "skill": skill_name, "tools": ["platform_made_up_action"],
        "instead": {"platform_submit_report": "submit_report"}, "kind": "skill"}]
    assert worked_out == [agent_id], "once, not twice"
