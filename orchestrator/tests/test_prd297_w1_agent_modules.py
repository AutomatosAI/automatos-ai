"""PRD-297 Wave 1 (US-101): an agent works with a module.

* Pure shape validation: ``configuration.modules`` must be a list of valid module ids, at most ``AGENT_MAX_MODULES`` (10).
* Workspace validation on agent save (``POST /api/agents/``, ``PUT /api/agents/{id}``): only a module currently
  ``on`` in the workspace may be chosen; switching a module off later never traps unrelated edits or removing it.
* Record writes (``module_record_writers``): a workspace agent listed in ``configuration.modules`` creates and
  changes the module's records (applying the asker's role, still refusing ``written_by: module`` fields, still
  refused while the module is off); an agent without the grant is refused in one sentence naming the module and
  where a manager changes it; Auto and the module's own agents need nothing set.

Real Postgres tests roll back via savepoint; pure unit tests run with no database.
"""
from __future__ import annotations

import asyncio
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.agents import router as agents_router
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import Agent
from modules.tools.discovery import handlers_module_records as tools
from modules.tools.discovery.module_record_writers import NOT_A_WRITER
from services.module_host import entitlement
from services.module_host.agent_modules import (
    CONFIG_KEY,
    module_list_errors,
    modules_named,
    without_workspace_modules,
)
from services.module_host.entitlement import ProviderRegistry
from services.module_host.packages import Actor
from services.module_host.records.written import MODULE_WRITES
from services.module_host.switching import switch_off
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_records_http as r
from tests import helpers_prd290_w2_makers as m

INCIDENT = "incident"


# ── pure validation ───────────────────────────────────────────────────────────


def test_module_list_errors_accepts_absent_empty_and_valid_ids() -> None:
    """Absent, null, empty, and valid module id lists pass shape validation."""
    assert module_list_errors(None) == []
    assert module_list_errors({}) == []
    assert module_list_errors({CONFIG_KEY: None}) == []
    assert module_list_errors({CONFIG_KEY: []}) == []
    assert module_list_errors({CONFIG_KEY: ["automatos.war-room", "acme.billing"]}) == []
    assert modules_named({CONFIG_KEY: ["automatos.war-room", "automatos.war-room", "bad"]}) == ("automatos.war-room",)


def test_module_list_errors_rejects_bad_shapes_invalid_ids_and_over_limit(monkeypatch) -> None:
    """Non-lists, malformed module ids, and lists exceeding AGENT_MAX_MODULES are rejected."""
    monkeypatch.setattr(config, "AGENT_MAX_MODULES", 2)
    assert module_list_errors({CONFIG_KEY: "automatos.war-room"})
    assert module_list_errors({CONFIG_KEY: ["not-a-module-id"]})
    assert module_list_errors({CONFIG_KEY: ["acme.one", "acme.two", "acme.three"]})
    assert module_list_errors({CONFIG_KEY: ["acme.one", "acme.two"]}) == []


# ── DB + API + record writer tests ────────────────────────────────────────────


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
def mod(db, ws):
    return r.module_on(db, ws)


def _agents_client(db, ctx) -> TestClient:
    app = FastAPI()
    app.include_router(agents_router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    return TestClient(app)


def _workspace_agent(db, ws, name: str, configuration=None) -> Agent:
    row = Agent(
        name=name,
        agent_type="custom",
        owner_type="workspace",
        owner_id=str(ws),
        status="active",
        workspace_id=ws,
        configuration=configuration or {},
    )
    db.add(row)
    db.commit()
    return row


def _said(pk: int, agent_id: int) -> dict:
    return {"_driving_user_id": pk, "_turn_id": f"turn-{uuid.uuid4().hex}", "_agent_id": agent_id}


def test_workspace_agent_granted_module_creates_and_changes_records_and_refuses_when_removed(db, ws, mod) -> None:
    """US-101: a workspace agent set to work with an active module writes records; removing the grant stops it."""
    ctx, pk = h.member(db, ws, "owner")
    api = _agents_client(db, ctx)
    agent = _workspace_agent(db, ws, "Ops Helper")

    # Without the grant, write is refused in one sentence naming the module and where a manager changes it.
    refused = asyncio.run(
        tools.create_module_record(db, ws, {**_said(pk, agent.id), "module_id": mod.id, "type": INCIDENT, "data": r.INCIDENT})
    )
    assert refused == {"success": False, "error": NOT_A_WRITER.format(module=mod.id)}
    assert mod.id in refused["error"] and "Tools" in refused["error"]

    # Granting the active module via PUT /api/agents/{id} succeeds and lets the agent create and change records.
    res = api.put(f"/api/agents/{agent.id}", json={"configuration": {CONFIG_KEY: [mod.id]}})
    assert res.status_code == 200, res.text
    assert res.json()["configuration"][CONFIG_KEY] == [mod.id]

    made = asyncio.run(
        tools.create_module_record(db, ws, {**_said(pk, agent.id), "module_id": mod.id, "type": INCIDENT, "data": r.INCIDENT})
    )
    assert made["success"] is True, made
    record_id = made[tools.RECORD_DATA_KEY]["id"]

    changed = asyncio.run(
        tools.change_module_record(
            db, ws, {**_said(pk, agent.id), "module_id": mod.id, "type": INCIDENT, "record_id": record_id, "data": {"severity": "low"}}
        )
    )
    assert changed["success"] is True and changed[tools.RECORD_DATA_KEY]["data"]["severity"] == "low"

    # Taking the grant away refuses writes again.
    res = api.put(f"/api/agents/{agent.id}", json={"configuration": {CONFIG_KEY: []}})
    assert res.status_code == 200, res.text
    refused_again = asyncio.run(
        tools.change_module_record(
            db, ws, {**_said(pk, agent.id), "module_id": mod.id, "type": INCIDENT, "record_id": record_id, "data": {"severity": "high"}}
        )
    )
    assert refused_again == {"success": False, "error": NOT_A_WRITER.format(module=mod.id)}


def test_off_module_cannot_be_chosen_and_stops_granted_agent_writes(db, ws, mod) -> None:
    """US-101: a module that is off cannot be chosen on an agent, and once switched off accepts no agent writes."""
    ctx, pk = h.member(db, ws, "owner")
    api = _agents_client(db, ctx)
    agent = _workspace_agent(db, ws, "Specialist")

    # Cannot choose an unknown/off module on create or update.
    bad_create = api.post(
        "/api/agents/",
        json={"name": "New Agent", "agent_type": "custom", "configuration": {CONFIG_KEY: ["acme.missing"]}},
    )
    assert bad_create.status_code == 400 and "acme.missing" in str(bad_create.json())

    # Grant while on, then switch module off.
    ok = api.put(f"/api/agents/{agent.id}", json={"configuration": {CONFIG_KEY: [mod.id]}})
    assert ok.status_code == 200, ok.text
    switch_off(db, Actor(workspace_id=ws, user_id=pk), mod.package)
    db.commit()

    # Granted agent is refused while the module is off.
    blocked = asyncio.run(
        tools.create_module_record(db, ws, {**_said(pk, agent.id), "module_id": mod.id, "type": INCIDENT, "data": r.INCIDENT})
    )
    assert blocked["success"] is False and mod.id in blocked["error"]

    # Unrelated edits still succeed, removing the off module succeeds, and re-adding it while off is refused.
    rename = api.put(f"/api/agents/{agent.id}", json={"description": "Updated bio"})
    assert rename.status_code == 200, rename.text
    remove = api.put(f"/api/agents/{agent.id}", json={"configuration": {CONFIG_KEY: []}})
    assert remove.status_code == 200, remove.text
    readd = api.put(f"/api/agents/{agent.id}", json={"configuration": {CONFIG_KEY: [mod.id]}})
    assert readd.status_code == 400 and mod.id in str(readd.json())


def test_granted_agent_is_still_refused_module_written_fields(db, ws) -> None:
    """US-101: a field written_by: module is still refused to an agent that works with the module."""
    mod = r.module_on(db, ws, doc=m.ASKS_DOC)
    _ctx, pk = h.member(db, ws, "owner")
    agent = _workspace_agent(db, ws, "Specialist", configuration={CONFIG_KEY: [mod.id]})

    res = asyncio.run(
        tools.create_module_record(
            db, ws, {**_said(pk, agent.id), "module_id": mod.id, "type": "ask", "data": {**m.QUESTION, "answer": "forged"}}
        )
    )
    assert res == {"success": False, "error": MODULE_WRITES.format(name='"answer"')}


def test_without_workspace_modules_strips_grants_and_lowered_limit_does_not_trap_edits(monkeypatch) -> None:
    """Marketplace cloning strips workspace-specific module grants; lowering AGENT_MAX_MODULES never traps edits."""
    cfg = {"runtime": "api", CONFIG_KEY: ["acme.a", "acme.b", "acme.c"]}
    assert without_workspace_modules(cfg) == {"runtime": "api"}
    assert cfg[CONFIG_KEY] == ["acme.a", "acme.b", "acme.c"]

    monkeypatch.setattr(config, "AGENT_MAX_MODULES", 2)
    assert module_list_errors(cfg) != []
    assert module_list_errors(cfg, previous=cfg) == []
    assert module_list_errors({CONFIG_KEY: ["acme.a", "acme.b"]}, previous=cfg) == []
    assert module_list_errors({CONFIG_KEY: ["acme.a", "acme.b", "acme.d"]}, previous=cfg) != []
