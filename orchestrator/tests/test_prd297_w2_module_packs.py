"""PRD-297 Wave 2 (US-202): a module's tool pack.

Covers every US-202 acceptance criterion:
* A tool pack brought by a module (``partner-pack`` data part) is offered to every agent that works with the
  module (granted via ``configuration.modules`` or Auto) with NO per-pack ``agents`` list and NO per-agent
  ``configuration.partner_packs``.
* An agent that does not work with the module is neither offered the pack nor able to resolve it.
* Until a manager sets a credential on the pack, ``module_row`` reports it in ``packs_waiting_credential`` and a
  call is refused with ``NO_CREDENTIAL`` (the existing sentence).
* Once a manager sets the credential once (``PATCH /api/partner-packs/{name}/credential`` / ``set_pack_credential``),
  ``packs_waiting_credential`` clears, ``module_id`` ownership is preserved, and every agent working with the module
  resolves the pack with that credential.
* Switching the module off stops offering and resolving its pack.
* A person-installed pack (``module_id is None``) keeps its existing two-list rule unchanged.
"""
from __future__ import annotations

import asyncio
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.partner_packs import router as partner_packs_router
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.credentials.service import CredentialStore
from core.database.database import get_db
from core.models.core import Agent
from core.models.credentials import CredentialCreate, CredentialType
from modules.tools.partner import offer, runner, store
from modules.tools.partner.pack import parse_pack
from services.module_host import entitlement
from services.module_host.entitlement import ProviderRegistry
from services.module_host.packages import Actor, PackageRequest, add_package
from services.module_host.rows import module_row
from services.module_host.states import state_of
from services.module_host.switching import switch_off, switch_on
from tests import helpers_prd288_w1_modules as h

PACK_NAME = "modhub"
PACK_TITLE = "Module Hub"
TOOL_FULL = f"{PACK_NAME}_lookup"
PACK_DOC = {
    "schema": "automatos-partner-pack/v1",
    "name": PACK_NAME,
    "title": PACK_TITLE,
    "version": "0.1.0",
    "tools": [
        {
            "name": "lookup",
            "description": "Look up an external item.",
            "scope": "items:read",
            "operations": [
                {
                    "name": "get",
                    "description": "Get one item.",
                    "path": "/api/v1/items/{item_id}",
                    "parameters": {
                        "type": "object",
                        "properties": {"item_id": {"type": "string"}},
                        "required": ["item_id"],
                    },
                    "response": {"root": "data", "keep": ["id", "status"]},
                }
            ],
        }
    ],
}

PERSONAL_PACK_NAME = "personalhub"
PERSONAL_TOOL = f"{PERSONAL_PACK_NAME}_ping"
PERSONAL_PACK_DOC = {
    "schema": "automatos-partner-pack/v1",
    "name": PERSONAL_PACK_NAME,
    "title": "Personal Hub",
    "version": "0.1.0",
    "tools": [
        {
            "name": "ping",
            "description": "Ping personal API.",
            "scope": "ping:read",
            "operations": [
                {
                    "name": "get",
                    "description": "Ping.",
                    "path": "/api/v1/ping",
                    "parameters": {"type": "object", "properties": {}},
                    "response": {"root": "data", "keep": ["ok"]},
                }
            ],
        }
    ],
}


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(config, "PARTNER_TOOLS_ENABLED", True, raising=False)
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


def _agent(db, ws, name: str, *, configuration=None, is_auto: bool = False) -> Agent:
    row = Agent(
        name=name,
        slug=f"auto-{ws}" if is_auto else None,
        agent_type="orchestrator" if is_auto else "custom",
        owner_type="workspace",
        owner_id=str(ws),
        status="active",
        workspace_id=ws,
        is_system_agent=is_auto,
        configuration=configuration or {},
    )
    db.add(row)
    db.commit()
    return row


def _generic_api_credential(db, ws, name: str = "hub-cred") -> int:
    ctype = db.query(CredentialType).filter(CredentialType.name == store.CREDENTIAL_TYPE).first()
    if ctype is None:
        ctype = CredentialType(
            name=store.CREDENTIAL_TYPE,
            display_name=store.CREDENTIAL_TYPE,
            category="api",
            schema_definition=[],
            is_system=False,
            is_active=True,
        )
        db.add(ctype)
        db.commit()
    made = CredentialStore(db).create_credential(
        CredentialCreate(
            name=name,
            credential_type_id=ctype.id,
            credential_data={
                "api_key": "secret-key-value-1234567890",
                "base_url": "https://hub.example.com",
                "auth_method": "bearer",
            },
        ),
        workspace_id=ws,
    )
    return made.id


def _module_with_pack_on(db, ws):
    pack_text = json.dumps(PACK_DOC)
    module_id = h.module_id()
    parts = [
        {"socket": "partner-pack", "form": "data", "files": [{"path": "packs/modhub.json", "sha256": h.sha256(pack_text)}]}
    ]
    raw = h.manifest(module_id, parts=parts, scopes=())
    pkg = add_package(
        db,
        PackageRequest(module_id=module_id, manifest=raw, files={"packs/modhub.json": pack_text}),
        Actor(workspace_id=ws, user_id=None),
    )
    switch_on(db, Actor(workspace_id=ws, user_id=None), pkg, ())
    return pkg


def _partner_packs_client(db, ctx) -> TestClient:
    app = FastAPI()
    app.include_router(partner_packs_router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    return TestClient(app)


def _names(schemas) -> list[str]:
    return [offer.schema_name(s) for s in schemas]


def test_module_pack_offered_to_agents_working_with_module_and_waits_for_credential(db, ws, monkeypatch) -> None:
    """US-202: module pack offered without per-pack lists, refuses until credential set, then works for all."""
    pkg = _module_with_pack_on(db, ws)
    mod_id = pkg.module_id
    ctx, _ = h.member(db, ws, "owner")

    # Module row reports the pack as waiting for a credential.
    row_before = module_row(db, ctx, state_of(db, ws, pkg))
    assert row_before["packs_waiting_credential"] == [{"name": PACK_NAME, "title": PACK_TITLE}]

    worker_a = _agent(db, ws, "Worker A", configuration={"modules": [mod_id]})
    worker_b = _agent(db, ws, "Worker B", configuration={"modules": [mod_id]})
    auto = _agent(db, ws, "Auto", is_auto=True)
    outsider = _agent(db, ws, "Outsider")
    base = [{"type": "function", "function": {"name": "search_knowledge", "parameters": {}}}]

    # Offered to Worker A, Worker B, and Auto with NO configuration.partner_packs and NO installed.agents.
    assert _names(offer.with_partner_tools(base, db, worker_a.id, ws)) == ["search_knowledge", TOOL_FULL]
    assert _names(offer.with_partner_tools(base, db, worker_b.id, ws)) == ["search_knowledge", TOOL_FULL]
    assert _names(offer.with_partner_tools(base, db, auto.id, ws)) == ["search_knowledge", TOOL_FULL]
    assert _names(offer.with_partner_tools(base, db, outsider.id, ws)) == ["search_knowledge"]
    assert offer.partner_tool_names(db, worker_a) == [TOOL_FULL]
    assert offer.partner_tool_names(db, outsider) == []

    # Resolves for agents working with module, None for outsider.
    resolved_a = runner.resolve(db, ws, worker_a.id, TOOL_FULL)
    assert resolved_a is not None and resolved_a.credential_id is None
    assert runner.resolve(db, ws, outsider.id, TOOL_FULL) is None

    # Before a credential is attached, running refuses with NO_CREDENTIAL (exact existing sentence).
    monkeypatch.setattr(runner, "on_own_session", lambda fn, *a, **kw: fn(db, *a, **kw))
    refused = asyncio.run(runner.run(resolved_a, {"item_id": "1"}, workspace_id=ws, agent_id=worker_a.id))
    assert refused["success"] is False and refused["error_code"] == store.NO_CREDENTIAL

    # Manager sets the credential ONCE via PATCH /api/partner-packs/{name}/credential.
    cred_id = _generic_api_credential(db, ws)
    api = _partner_packs_client(db, ctx)
    patched = api.patch(f"/api/partner-packs/{PACK_NAME}/credential", json={"credential_id": cred_id})
    assert patched.status_code == 200, patched.text
    assert patched.json()["credential_id"] == cred_id
    assert patched.json()["module_id"] == mod_id

    # Modules screen no longer reports the pack as waiting for a credential.
    row_after = module_row(db, ctx, state_of(db, ws, pkg))
    assert row_after["packs_waiting_credential"] == []

    # Every agent working with the module now resolves the pack with that credential.
    for agent in (worker_a, worker_b, auto):
        resolved = runner.resolve(db, ws, agent.id, TOOL_FULL)
        assert resolved is not None and resolved.credential_id == cred_id

    # PUT must NOT overwrite a module-owned pack (must use PATCH /credential instead).
    with pytest.raises(store.PackError, match=mod_id):
        store.install_pack(db, ws, parse_pack(PACK_DOC), cred_id, agent_ids=[])

    # Switching the module off stops offering & resolving the pack.
    switch_off(db, Actor(workspace_id=ws, user_id=None), pkg)
    assert _names(offer.with_partner_tools(base, db, worker_a.id, ws)) == ["search_knowledge"]
    assert runner.resolve(db, ws, worker_a.id, TOOL_FULL) is None


def test_person_installed_pack_keeps_dual_grant_rule_unchanged(db, ws) -> None:
    """A pack installed directly by a person (no module_id) still requires both agent list and partner_packs."""
    cred_id = _generic_api_credential(db, ws, name="personal-cred")
    allowed = _agent(db, ws, "Allowed", configuration={"partner_packs": [PERSONAL_PACK_NAME]})
    unlisted_on_agent = _agent(db, ws, "No Config")
    unlisted_on_pack = _agent(db, ws, "Not In Pack", configuration={"partner_packs": [PERSONAL_PACK_NAME]})

    store.install_pack(db, ws, parse_pack(PERSONAL_PACK_DOC), cred_id, agent_ids=[allowed.id, unlisted_on_agent.id])
    # PRD-318 US-102 makes install_pack grant partner_packs; strip it on unlisted_on_agent to assert the
    # runtime dual-grant check still refuses an agent whose configuration omits the pack.
    unlisted_on_agent.configuration = {}
    db.commit()
    base = [{"type": "function", "function": {"name": "search_knowledge", "parameters": {}}}]

    assert _names(offer.with_partner_tools(base, db, allowed.id, ws)) == ["search_knowledge", PERSONAL_TOOL]
    assert _names(offer.with_partner_tools(base, db, unlisted_on_agent.id, ws)) == ["search_knowledge"]
    assert _names(offer.with_partner_tools(base, db, unlisted_on_pack.id, ws)) == ["search_knowledge"]
    assert runner.resolve(db, ws, allowed.id, PERSONAL_TOOL) is not None
    assert runner.resolve(db, ws, unlisted_on_agent.id, PERSONAL_TOOL) is None
    assert runner.resolve(db, ws, unlisted_on_pack.id, PERSONAL_TOOL) is None
