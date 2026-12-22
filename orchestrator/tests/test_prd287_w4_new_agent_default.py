"""PRD-287 US-404 (D23): a new agent starts on the workspace's default model, the model Auto runs on there.

Every create path reads one source, ``services.workspace_default_model.workspace_new_agent_model_config``:
Auto's ``platform_create_agent`` and the create routes (``POST /api/agents``, ``POST /api/agents/bulk``). The
workspace's default is the route on its Auto row; while that row still follows the install's default it holds
that default, and a workspace whose Auto row is not seeded yet gets the install's default
(``core.llm.new_agent_model.default_route``).

The tool runs over the in-memory SQLite world of ``helpers_prd287_w4_limit`` (Auto on OpenRouter's ``IN``); the
two routes run over the suite's Postgres session, as ``test_f230_the_local_edition_has_no_plan_limit`` runs them.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from core.llm import new_agent_model
from core.llm.auto_model_sync import inheriting_model_config
from core.llm.defaults import get_default_model_config
from core.models import Agent
from services.workspace_default_model import workspace_new_agent_model_config
from tests.helpers_prd287_w3_read import add_workspace
from tests.helpers_prd287_w4_limit import ANTHROPIC, IN, OPENROUTER, add_auto, limit_world

INSTALL_DEFAULT = (ANTHROPIC, "claude-x")
CHOSEN = ("openrouter", "vendor/chosen")


@pytest.fixture
def world(monkeypatch):
    made = limit_world(monkeypatch)
    monkeypatch.setattr(new_agent_model, "default_route", lambda: INSTALL_DEFAULT)
    return made


def _route(model_config):
    return model_config["provider"], model_config["model_id"]


def _create(db, workspace_id, name="Writer"):
    from modules.tools.discovery import handlers_agents

    reply = asyncio.run(handlers_agents.create_agent(db, workspace_id, {"name": name}))
    assert reply["success"] is True, reply
    db.commit()
    return db.get(Agent, reply["agent"]["id"])


def test_autos_create_tool_starts_a_new_agent_on_the_model_auto_runs_on(world):
    made = _create(world.db, world.workspace)

    assert _route(made.model_config) == (OPENROUTER, IN)  # not the install's default: Auto runs on IN here
    assert made.model_config["temperature"] == get_default_model_config()["temperature"]


def test_while_auto_follows_the_installs_default_a_new_agent_starts_on_that_default(world):
    following = add_workspace(world.db, name="Following")
    auto = add_auto(world.db, following, *INSTALL_DEFAULT)
    auto.model_config = inheriting_model_config({**auto.model_config})
    world.db.commit()

    assert _route(_create(world.db, following).model_config) == INSTALL_DEFAULT


def test_a_workspace_with_no_auto_row_yet_starts_a_new_agent_on_the_installs_default(world):
    fresh = add_workspace(world.db, name="Fresh")

    assert _route(workspace_new_agent_model_config(world.db, fresh)) == INSTALL_DEFAULT
    assert _route(_create(world.db, fresh).model_config) == INSTALL_DEFAULT


def test_the_config_is_a_new_dict_with_the_defaults_sampling_settings(world):
    first = workspace_new_agent_model_config(world.db, world.workspace)
    second = workspace_new_agent_model_config(world.db, world.workspace)

    assert first == second and first is not second
    assert {k: v for k, v in first.items() if k not in ("provider", "model_id")} == {
        k: v for k, v in get_default_model_config().items() if k not in ("provider", "model_id")}


# ── the create routes (Postgres) ─────────────────────────────────────────────


@pytest.fixture
def cafe(db_session, seed_workspace, monkeypatch):
    from config import config

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws = UUID(seed_workspace())
    db_session.add(Agent(name="Auto", slug=f"auto-{ws}", agent_type="system", workspace_id=ws, status="active",
                         is_system_agent=True, configuration={},
                         model_config={"provider": CHOSEN[0], "model_id": CHOSEN[1]}))
    db_session.flush()
    return NS(db=db_session, ws=ws, ctx=NS(workspace_id=ws, user=NS(id=None, email="owner@cafe.test")))


def _made(cafe, name):
    cafe.db.expire_all()
    return cafe.db.query(Agent).filter(Agent.workspace_id == cafe.ws, Agent.name == name).one()


def test_the_create_route_starts_a_new_agent_on_the_model_auto_runs_on(cafe):
    import api.agents as agents_api
    from core.models.core import AgentCreate

    agents_api.create_agent(AgentCreate(name="Roaster", agent_type="custom"), ctx=cafe.ctx, db=cafe.db)

    assert _route(_made(cafe, "Roaster").model_config) == CHOSEN


def test_the_bulk_create_route_starts_each_new_agent_on_the_model_auto_runs_on(cafe):
    import api.agents as agents_api
    from core.models.core import AgentCreate

    agents_api.create_agents_bulk([AgentCreate(name="A", agent_type="custom"),
                                   AgentCreate(name="B", agent_type="custom")], ctx=cafe.ctx, db=cafe.db)

    assert _route(_made(cafe, "A").model_config) == CHOSEN and _route(_made(cafe, "B").model_config) == CHOSEN


def _limit_on(cafe):
    from core.models.workspaces import Workspace
    from services import model_limit

    workspace = cafe.db.get(Workspace, cafe.ws)
    workspace.settings = model_limit.with_limit(workspace.settings, True)
    cafe.db.flush()


def _refusal(cafe):
    from services import model_limit

    return model_limit.outside_limit_sentence(*CHOSEN)


def test_with_the_limit_on_a_create_whose_default_is_off_the_list_is_refused_with_the_sentence(cafe):
    import api.agents as agents_api
    from core.models.core import AgentCreate
    from fastapi import HTTPException

    _limit_on(cafe)  # no model is listed: the default Auto runs on is off the list

    with pytest.raises(HTTPException) as one:
        agents_api.create_agent(AgentCreate(name="Roaster", agent_type="custom"), ctx=cafe.ctx, db=cafe.db)
    with pytest.raises(HTTPException) as many:
        agents_api.create_agents_bulk([AgentCreate(name="A", agent_type="custom")], ctx=cafe.ctx, db=cafe.db)

    assert (one.value.status_code, one.value.detail) == (422, _refusal(cafe))
    assert (many.value.status_code, many.value.detail) == (422, _refusal(cafe))
    cafe.db.expire_all()
    assert cafe.db.query(Agent).filter(Agent.workspace_id == cafe.ws, Agent.name.in_(["Roaster", "A"])).count() == 0


def test_with_the_limit_off_a_create_is_unchanged(cafe):
    import api.agents as agents_api
    from core.models.core import AgentCreate

    agents_api.create_agent(AgentCreate(name="Roaster", agent_type="custom"), ctx=cafe.ctx, db=cafe.db)

    assert _route(_made(cafe, "Roaster").model_config) == CHOSEN
