"""Tests for PRD-318 US-102 (D11): Custom connectors reach the agents you name."""
from __future__ import annotations

import uuid
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import partner_packs as partner_packs_api
from core.credentials.encryption import get_encryption_service
from core.models.core import Agent
from core.models.credentials import Credential, CredentialType
from core.models.tool_assignments import WorkspaceToolConfig
from core.models.workspaces import Workspace
from modules.tools.partner.offer import CONFIG_KEY as PARTNER_CONFIG_KEY, MAX_PACKS_PER_AGENT, _schemas_for
from modules.tools.partner.pack import PackError, parse_pack
from modules.tools.partner.store import (
    AGENTS_KEY,
    MODULE_ID_KEY,
    PACK_KEY,
    install_pack,
    remove_pack,
    tool_id_for,
)

SAMPLE_PACK = {
    "schema": "automatos-partner-pack/v2",
    "name": "acmeapi",
    "title": "Acme API",
    "version": "1.0.0",
    "auth_driver": "generic_api",
    "description": "Acme internal API",
    "tools": [
        {
            "name": "orders",
            "description": "Read Acme orders",
            "operations": [
                {
                    "name": "list_orders",
                    "description": "List orders",
                    "method": "GET",
                    "path": "/orders",
                    "risk": "read",
                    "response": {"keep": ["id"]},
                }
            ],
        }
    ],
}


@pytest.fixture()
def isolated_db():
    """Real PostgreSQL session rolled back after each test."""
    from core.database.database import SessionLocal, engine

    conn = engine.connect()
    txn = conn.begin()
    db = SessionLocal(bind=conn, join_transaction_mode="create_savepoint")
    try:
        yield db
    finally:
        db.close()
        txn.rollback()
        conn.close()


def _make_workspace(db) -> uuid.UUID:
    ws_id = uuid.uuid4()
    db.add(Workspace(id=ws_id, name=f"ws-{ws_id.hex[:8]}", slug=f"ws-{ws_id.hex[:8]}"))
    db.flush()
    return ws_id


def _make_agent(db, ws_id: uuid.UUID, name: str, *, partner_packs: list[str] | None = None) -> Agent:
    cfg = {PARTNER_CONFIG_KEY: list(partner_packs)} if partner_packs is not None else {}
    agent = Agent(name=name, agent_type="custom", workspace_id=ws_id, configuration=cfg)
    db.add(agent)
    db.flush()
    return agent


def _make_cred(db, ws_id: uuid.UUID, name: str = "Acme Key", type_name: str = "generic_api") -> Credential:
    ct = db.query(CredentialType).filter(CredentialType.name == type_name).first()
    if ct is None:
        ct = CredentialType(name=type_name, display_name=type_name, category="other", schema_definition=[], is_active=True)
        db.add(ct)
        db.flush()
    enc = get_encryption_service()
    cred = Credential(
        name=name,
        credential_type_id=ct.id,
        workspace_id=ws_id,
        encrypted_data=enc.encrypt_dict({"base_url": "https://api.acme.example", "api_key": "k"}),
        environment="production",
        is_active=True,
    )
    db.add(cred)
    db.flush()
    return cred


def _client(db, ws_id: uuid.UUID) -> TestClient:
    app = FastAPI()
    app.include_router(partner_packs_api.router)
    app.dependency_overrides[partner_packs_api.get_db] = lambda: db
    app.dependency_overrides[partner_packs_api.get_request_context_hybrid] = lambda: SimpleNamespace(
        workspace_id=ws_id, auth_type="anonymous", user=SimpleNamespace(id=1, system_role="admin")
    )
    for route in app.routes:
        for dep in getattr(route, "dependencies", ()):
            app.dependency_overrides[dep.dependency] = lambda: None
    return TestClient(app)


def test_install_edit_remove_syncs_agent_tools_atomically_via_route(isolated_db):
    """US-102 Acceptance #1: install via route -> Writer gets tools; edit drops Writer; remove revokes."""
    db = isolated_db
    ws_id = _make_workspace(db)
    writer = _make_agent(db, ws_id, "Writer")
    ops = _make_agent(db, ws_id, "Ops")
    cred = _make_cred(db, ws_id, "Acme Key")
    client = _client(db, ws_id)

    with patch.object(partner_packs_api, "partner_tools_enabled", return_value=True):
        # Install for Writer
        res = client.put(
            "/api/partner-packs/acmeapi",
            json={"pack": SAMPLE_PACK, "credential_id": cred.id, "agents": [writer.id]},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["credential_name"] == "Acme Key"
        assert body["credential_missing"] is False
        assert body["pack"]["name"] == "acmeapi"
        assert body["not_reaching_agents"] == []
        assert body["agent_details"] == [{"id": writer.id, "name": "Writer", "reaching": True}]

        # Writer's tools now include acmeapi_orders!
        db.refresh(writer)
        assert "acmeapi" in (writer.configuration or {}).get(PARTNER_CONFIG_KEY, [])
        writer_tools = _schemas_for(db, ws_id, writer.configuration[PARTNER_CONFIG_KEY], writer.id)
        assert [t["function"]["name"] for t in writer_tools] == ["acmeapi_orders"]

        # Edit: move from Writer to Ops
        res_edit = client.put(
            "/api/partner-packs/acmeapi",
            json={"pack": SAMPLE_PACK, "credential_id": cred.id, "agents": [ops.id]},
        )
        assert res_edit.status_code == 200
        db.refresh(writer)
        db.refresh(ops)
        assert "acmeapi" not in (writer.configuration or {}).get(PARTNER_CONFIG_KEY, [])
        assert "acmeapi" in (ops.configuration or {}).get(PARTNER_CONFIG_KEY, [])

        # Remove: takes it off Ops too
        res_del = client.delete("/api/partner-packs/acmeapi")
        assert res_del.status_code == 200
        db.refresh(ops)
        assert "acmeapi" not in (ops.configuration or {}).get(PARTNER_CONFIG_KEY, [])
        assert _schemas_for(db, ws_id, ops.configuration.get(PARTNER_CONFIG_KEY, []), ops.id) == []


def test_unknown_agent_or_agent_at_max_10_connectors_refused_by_name_saving_nothing(isolated_db):
    """US-102 Acceptance #2: unknown agent or agent with 10 connectors refused by name; nothing written."""
    db = isolated_db
    ws_id = _make_workspace(db)
    full_agent = _make_agent(
        db, ws_id, "Overloaded Writer",
        partner_packs=[f"pack{i}" for i in range(MAX_PACKS_PER_AGENT)],
    )
    ok_agent = _make_agent(db, ws_id, "Spare Agent")
    cred = _make_cred(db, ws_id)
    pack = parse_pack(SAMPLE_PACK)

    # Unknown agent refused before writing anything.
    with pytest.raises(PackError, match="999999"):
        install_pack(db, ws_id, pack, cred.id, [ok_agent.id, 999999])
    db.refresh(ok_agent)
    assert (ok_agent.configuration or {}).get(PARTNER_CONFIG_KEY, []) == []
    assert db.query(WorkspaceToolConfig).filter_by(workspace_id=ws_id, tool_id=tool_id_for("acmeapi")).first() is None

    # Agent already at 10 connectors refused BY NAME; neither pack nor ok_agent is modified.
    with pytest.raises(PackError, match="Overloaded Writer"):
        install_pack(db, ws_id, pack, cred.id, [ok_agent.id, full_agent.id])
    db.refresh(ok_agent)
    db.refresh(full_agent)
    assert (ok_agent.configuration or {}).get(PARTNER_CONFIG_KEY, []) == []
    assert "acmeapi" not in full_agent.configuration[PARTNER_CONFIG_KEY]
    assert db.query(WorkspaceToolConfig).filter_by(workspace_id=ws_id, tool_id=tool_id_for("acmeapi")).first() is None


def test_legacy_unreached_agent_deleted_credential_and_module_pack_refusal(isolated_db):
    """US-102.3, 102.5, 102.6: legacy 'Not reaching', deleted credential, and module pack cannot be deleted."""
    db = isolated_db
    ws_id = _make_workspace(db)
    writer = _make_agent(db, ws_id, "Writer")  # Does NOT list acmeapi in configuration.partner_packs!
    client = _client(db, ws_id)

    # 1. Legacy pack row referencing Writer + deleted agent 888888, and inactive credential.
    inactive_cred = _make_cred(db, ws_id, name="Disabled Cred")
    inactive_cred.is_active = False
    db.flush()
    db.add(WorkspaceToolConfig(
        workspace_id=ws_id,
        tool_id=tool_id_for("acmeapi"),
        display_name="Acme API",
        enabled=True,
        credential_id=inactive_cred.id,
        configuration={PACK_KEY: parse_pack(SAMPLE_PACK).as_stored(), AGENTS_KEY: [writer.id, 888888]},
    ))
    # 2. Module-owned pack row backed by a real ModulePackage manifest with human display name.
    from core.models.module_host import ModulePackage

    db.add(ModulePackage(
        module_id="war_room",
        version="0.3.0",
        manifest={"id": "war_room", "name": "War Room Console", "version": "0.3.0"},
    ))
    mod_pack = {**SAMPLE_PACK, "name": "warroomapi", "title": "War Room API"}
    db.add(WorkspaceToolConfig(
        workspace_id=ws_id,
        tool_id=tool_id_for("warroomapi"),
        display_name="War Room API",
        enabled=True,
        credential_id=None,
        configuration={PACK_KEY: parse_pack(mod_pack).as_stored(), AGENTS_KEY: [], MODULE_ID_KEY: "war_room"},
    ))
    db.flush()

    with patch.object(partner_packs_api, "partner_tools_enabled", return_value=True):
        listing = client.get("/api/partner-packs")
        assert listing.status_code == 200
        by_name = {p["name"]: p for p in listing.json()["packs"]}

        # Legacy pack surfaces "Not reaching: Writer" (omitting deleted agent 888888) and credential_missing=True for inactive cred!
        acme = by_name["acmeapi"]
        assert acme["agent_details"] == [{"id": writer.id, "name": "Writer", "reaching": False}]
        assert acme["not_reaching_agents"] == [{"id": writer.id, "name": "Writer"}]
        assert acme["credential_missing"] is True
        db.refresh(writer)
        assert (writer.configuration or {}).get(PARTNER_CONFIG_KEY, []) == []

        # Re-saving legacy pack with a fresh active credential drops deleted agent 888888 cleanly.
        active_cred = _make_cred(db, ws_id, name="Active Cred")
        res_save = client.put(
            "/api/partner-packs/acmeapi",
            json={"pack": SAMPLE_PACK, "credential_id": active_cred.id, "agents": [writer.id, 888888]},
        )
        assert res_save.status_code == 200
        assert res_save.json()["agents"] == [writer.id]
        assert res_save.json()["not_reaching_agents"] == []

        # Module pack resolves real ModulePackage manifest["name"], and both PUT and DELETE refuse with 422!
        mod = by_name["warroomapi"]
        assert mod["module_id"] == "war_room"
        assert mod["module_name"] == "War Room Console"
        assert mod["credential_missing"] is True
        res_put = client.put(
            "/api/partner-packs/warroomapi",
            json={"pack": mod_pack, "credential_id": active_cred.id, "agents": [writer.id]},
        )
        assert res_put.status_code == 422
        assert "war_room" in res_put.json()["detail"]
        res_del = client.delete("/api/partner-packs/warroomapi")
        assert res_del.status_code == 422
        assert "war_room" in res_del.json()["detail"]

    with pytest.raises(PackError, match="war_room"):
        remove_pack(db, ws_id, "warroomapi")
