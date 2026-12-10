"""PRD-274 (§5.1, §8-8): a product runs the agent its workspace answer names, by the id the answer gives.

A product makes a customer's workspace (``POST /api/products/{id}/workspaces``) and takes ``agents[0].id``, the
agent's public id, from the answer; with that workspace's server key, ``POST /api/agents/{id}/execute`` starts a
run on it (202). A public id no agent of the key's workspace carries, an unknown one or another workspace's, gets
the answer an unknown integer id gets. A retry by public id under the same ``Idempotency-Key`` replays the first
run. The integer id still names the agent. Real database, real keys, over HTTP.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from api.agent_execute import REPLAYED_HEADER
from api.agent_execute import router as execute_router
from api.products import router as products_router
from config import config
from core.database.database import get_db
from core.models.products import Product
from services.products import mint_key

ASKED = "Draft Acme's renewal reminder."
UNKNOWN_AGENT = {"detail": "Agent not found"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url
    from core.models.run_callbacks import RunCallback

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    Product.__table__.create(eng, checkfirst=True)  # a test database built before these
    RunCallback.__table__.create(eng, checkfirst=True)
    with eng.begin() as conn:
        conn.execute(text("ALTER TABLE products ADD COLUMN IF NOT EXISTS reuse_existing_key BOOLEAN NOT NULL "
                          "DEFAULT true"))
        conn.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS uq_workspaces_product_external_id ON workspaces "
                          "((settings->>'product_id'), (settings->>'source_external_id')) "
                          "WHERE settings->>'product_id' IS NOT NULL"))
    yield eng
    eng.dispose()


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setattr(config, "PRODUCTS_ENABLED", True)


@pytest.fixture
def world(new_session):
    """An owner workspace, an active marketplace agent, and a product whose keys may start runs; swept after."""
    owner, agent = str(uuid.uuid4()), f"runs-agent-{uuid.uuid4().hex[:8]}"
    key = mint_key()
    s = new_session()
    s.execute(text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), 'product-runs-owner')"), {"id": owner})
    s.execute(text("INSERT INTO agents (name, agent_type, owner_type, is_approved, status, slug) "
                   "VALUES ('Front desk', 'custom', 'marketplace', true, 'active', :slug)"), {"slug": agent})
    row = Product(slug=f"runs-{uuid.uuid4().hex[:8]}", name="Support desk", owner_workspace_id=uuid.UUID(owner),
                  key_hash=key.key_hash, key_prefix=key.key_prefix, agent_slugs=[agent], ops_manager_slug=agent,
                  key_type="server", key_scopes=["agents:execute"])
    s.add(row)
    s.commit()
    product = SimpleNamespace(id=str(row.id), key=key.plaintext)
    s.close()
    yield product
    _sweep(new_session, owner, agent, product.id)


def _sweep(new_session, owner, agent, product_id):
    s = new_session.sweep()
    theirs = "SELECT id FROM workspaces WHERE settings->>'product_id' = :p"
    for table in ("run_callbacks", "approval_grants", "board_tasks", "sdk_api_keys", "agents"):
        s.execute(text(f"DELETE FROM {table} WHERE workspace_id IN ({theirs})"), {"p": product_id})  # noqa: S608
    s.execute(text(f"DELETE FROM workspaces WHERE id IN ({theirs})"), {"p": product_id})  # noqa: S608
    s.execute(text("DELETE FROM products WHERE owner_workspace_id = CAST(:o AS uuid)"), {"o": owner})
    s.execute(text("DELETE FROM workspaces WHERE id = CAST(:o AS uuid)"), {"o": owner})
    s.execute(text("DELETE FROM agents WHERE slug = :a AND workspace_id IS NULL"), {"a": agent})
    s.commit()
    s.close()


def _client(new_session):
    app = FastAPI()
    app.include_router(products_router)
    app.include_router(execute_router)

    def db():
        s = new_session()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = db
    return TestClient(app)


def _workspace(client, product, external_id="acme-store"):
    made = client.post(f"/api/products/{product.id}/workspaces", json={"external_id": external_id, "name": "Acme"},
                       headers={"Authorization": f"Bearer {product.key}"})
    assert made.status_code == 201
    return made.json()


def _run(client, workspace, agent_ref, key=None):
    headers = {"Authorization": f"Bearer {workspace['api_key']}", **({"Idempotency-Key": key} if key else {})}
    return client.post(f"/api/agents/{agent_ref}/execute", json={"input": ASKED}, headers=headers)


def _scalar(new_session, sql, **params):
    s = new_session()
    try:
        return s.execute(text(sql), params).scalar()
    finally:
        s.close()


def test_a_product_runs_the_agent_its_workspace_answer_names(new_session, world):
    client = _client(new_session)
    workspace = _workspace(client, world)
    agent = workspace["agents"][0]
    run = _run(client, workspace, agent["id"])
    assert run.status_code == 202
    answer = run.json()
    assert answer["agent_name"] == agent["name"]
    ran_on = _scalar(new_session, "SELECT a.public_id FROM board_tasks t JOIN agents a ON a.id = t.assigned_agent_id "
                                  "WHERE t.id = :t AND t.workspace_id = CAST(:w AS uuid)",
                     t=answer["task_id"], w=workspace["workspace_id"])
    assert str(ran_on) == agent["id"]
    assert _run(client, workspace, answer["agent_id"]).status_code == 202  # the integer id still names it


def test_a_public_id_not_of_the_keys_workspace_is_answered_as_an_unknown_integer(new_session, world):
    client = _client(new_session)
    workspace, other = _workspace(client, world), _workspace(client, world, external_id="globex")
    unknown_integer = _run(client, workspace, _scalar(new_session, "SELECT COALESCE(MAX(id), 0) + 1 FROM agents"))
    assert (unknown_integer.status_code, unknown_integer.json()) == (404, UNKNOWN_AGENT)
    for agent_ref in (uuid.uuid4(), other["agents"][0]["id"]):
        refused = _run(client, workspace, agent_ref)
        assert (refused.status_code, refused.json()) == (404, UNKNOWN_AGENT)
    assert _scalar(new_session, "SELECT count(*) FROM board_tasks WHERE workspace_id IN (CAST(:a AS uuid), "
                                "CAST(:b AS uuid))", a=workspace["workspace_id"], b=other["workspace_id"]) == 0


def test_a_retry_by_public_id_replays_the_run_it_started(new_session, world):
    client = _client(new_session)
    workspace = _workspace(client, world)
    agent_id = workspace["agents"][0]["id"]
    first = _run(client, workspace, agent_id, key="renewal-acme-0042")
    again = _run(client, workspace, agent_id, key="renewal-acme-0042")
    assert first.status_code == 202 and again.status_code == 200 and again.headers[REPLAYED_HEADER] == "true"
    assert again.json()["task_id"] == first.json()["task_id"] and again.json()["replayed"] is True
    assert _scalar(new_session, "SELECT count(*) FROM board_tasks WHERE workspace_id = CAST(:w AS uuid)",
                   w=workspace["workspace_id"]) == 1
