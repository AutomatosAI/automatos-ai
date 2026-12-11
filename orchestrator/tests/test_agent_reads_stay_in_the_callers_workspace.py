"""An agent's persona, plugin list and assembled context are read for the caller's own agents only.

``GET /api/agents/{agent_id}/persona``, ``GET /api/agents/{agent_id}/plugins`` and
``GET /api/agents/{agent_id}/assembled-context`` answer a 404 for a marketplace or
global agent (a row with no workspace), as the PUT routes beside them do. The persona
and the assembled context answer a 404 for another workspace's agent too; the plugin
list keeps its 403 there. The caller's own agent reads as before.

@integration (the orchestrator-tests job's Postgres, one rolled-back transaction each).
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

import pytest

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

import sqlalchemy as sa  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import api.agent_plugins as agent_plugins_api  # noqa: E402
import api.personas as personas_api  # noqa: E402
from core.auth.dependencies import RequestContext, UserContext  # noqa: E402
from core.auth.hybrid import get_request_context_hybrid  # noqa: E402
from core.database.database import get_db  # noqa: E402
from core.models.core import Agent  # noqa: E402
from tests.test_prd251w1_socials_package import _rolled_back, _workspace  # noqa: E402

MARKETPLACE_PROMPT = "Marketplace agent's own instructions."
OWN_PROMPT = "Plain and brief."
MODEL = {"model_id": "example-model", "temperature": 0.5}
READS = ("persona", "plugins", "assembled-context")


@pytest.fixture(scope="module")
def pg_engine():
    from core.database.database import get_database_url

    try:
        engine = sa.create_engine(get_database_url(), pool_pre_ping=True)
        with engine.connect() as conn:
            for table in ("agents", "personas", "workspaces", "marketplace_plugins",
                          "agent_assigned_plugins", "agent_app_assignments"):
                conn.execute(sa.text(f"SELECT 1 FROM {table} LIMIT 1"))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"the agent read tests need the test database: {exc}")
    yield engine
    engine.dispose()


def _agent(session, workspace_id, prompt) -> Agent:
    """An agent with a custom persona and a model; a marketplace row when ``workspace_id`` is None."""
    owner = ("workspace", str(workspace_id)) if workspace_id else ("marketplace", "marketplace")
    agent = Agent(name=f"Reader {uuid.uuid4().hex[:8]}", agent_type="custom", status="active",
                  owner_type=owner[0], owner_id=owner[1], workspace_id=workspace_id,
                  is_approved=workspace_id is None, custom_persona_prompt=prompt,
                  use_custom_persona=True, model_config=MODEL)
    session.add(agent)
    session.flush()
    return agent


def _member_client(session, ws) -> TestClient:
    """The persona and plugin routes, as a member of ``ws``."""
    app = FastAPI()
    app.include_router(personas_api.router)
    app.include_router(agent_plugins_api.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=ws,
        user=UserContext(id="member-1", clerk_user_id="clerk-member-1", system_role="user"),
        auth_type="clerk",
    )
    app.dependency_overrides[get_db] = lambda: session
    return TestClient(app)


def _codes(client, agent_id):
    answers = {read: client.get(f"/api/agents/{agent_id}/{read}") for read in READS}
    return {read: r.status_code for read, r in answers.items()}, " ".join(r.text for r in answers.values())


@pytest.mark.integration
def test_a_marketplace_agents_persona_plugins_and_assembled_context_are_a_404(pg_engine):
    with _rolled_back(pg_engine) as (conn, session):
        marketplace = _agent(session, None, MARKETPLACE_PROMPT)
        codes, text = _codes(_member_client(session, _workspace(conn)), marketplace.id)
        assert codes == {"persona": 404, "plugins": 404, "assembled-context": 404}, text
        assert MARKETPLACE_PROMPT not in text


@pytest.mark.integration
def test_another_workspaces_agent_is_a_404_for_its_persona_and_assembled_context(pg_engine):
    with _rolled_back(pg_engine) as (conn, session):
        others = _agent(session, _workspace(conn), MARKETPLACE_PROMPT)
        codes, text = _codes(_member_client(session, _workspace(conn)), others.id)
        assert codes == {"persona": 404, "plugins": 403, "assembled-context": 404}, text
        assert MARKETPLACE_PROMPT not in text


@pytest.mark.integration
def test_the_callers_own_agent_still_reads_all_three(pg_engine):
    with _rolled_back(pg_engine) as (conn, session):
        ws = _workspace(conn)
        own = _agent(session, ws, OWN_PROMPT)
        client = _member_client(session, ws)
        persona = client.get(f"/api/agents/{own.id}/persona")
        assert persona.status_code == 200 and persona.json()["custom_persona_prompt"] == OWN_PROMPT, persona.text
        plugins = client.get(f"/api/agents/{own.id}/plugins")
        assert plugins.status_code == 200 and plugins.json()["items"] == [], plugins.text
        context = client.get(f"/api/agents/{own.id}/assembled-context")
        assert context.status_code == 200, context.text
        assert (context.json()["system_prompt"], context.json()["model"]) == (OWN_PROMPT, MODEL["model_id"])
