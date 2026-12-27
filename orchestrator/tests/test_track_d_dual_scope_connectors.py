"""Track D (IDEA-069): Multi-Account & Scope-Separated Composio Connector Bindings."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import composio as composio_api
from api import composio_connect
from api.composio_connection_state import connected_at_composio
from config import config
from core import editions
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.composio.entity_manager import EntityManager
from core.composio.expired_connections import mark_expired
from core.composio.pending_connections import PENDING, settle_pending
from core.composio.scope_tiers import (
    DUAL_SCOPE_PRESETS,
    ERROR_READ_ONLY_WRITE_BLOCKED,
    ERROR_WRITE_APPROVAL_REQUIRED,
    ERROR_WRITE_NOT_INHERITABLE,
    SCOPE_TIER_READ_ONLY,
    SCOPE_TIER_WRITE_APPROVED,
    ScopedAuthConfigError,
    ensure_scoped_auth_config,
    is_write_action,
    normalize_alias,
    scoped_auth_config_name,
)
from core.composio.tool_executor import ComposioToolExecutor
from core.database.database import get_db
from core.models.approval_grants import ApprovalGrant, GrantStatus, KIND_APPROVAL, KIND_QUESTION, SUBJECT_WORKFLOW_STEP
from core.models.core import User
from core.models.workspaces import Workspace
from core.workspaces.models import WorkspaceMember


@pytest.fixture()
def db_session():
    from core.database.database import engine
    from sqlalchemy.orm import sessionmaker

    conn = engine.connect()
    outer = conn.begin()
    Session = sessionmaker(bind=conn, expire_on_commit=False, join_transaction_mode="create_savepoint")
    db = Session()
    try:
        yield db
    finally:
        db.close()
        outer.rollback()
        conn.close()


def _seed_ws(db, *, settings=None):
    ws = Workspace(id=uuid4(), name="Track D WS", slug=f"trackd-{uuid4().hex[:8]}", settings=settings or {})
    db.add(ws)
    db.flush()
    owner = User(
        clerk_user_id=f"user_td_owner_{uuid4().hex[:8]}",
        email=f"owner_{uuid4().hex[:6]}@example.test",
        username=f"owner_{uuid4().hex[:6]}",
        is_active=True,
    )
    db.add(owner)
    db.flush()
    db.add(WorkspaceMember(workspace_id=ws.id, user_id=owner.id, role="owner", is_active=True))
    db.commit()
    return ws, owner


def _composio_client_app(db, ws_id, user) -> TestClient:
    app = FastAPI()
    app.include_router(composio_api.router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        auth_type="jwt",
        workspace_id=ws_id,
        user=SimpleNamespace(id=user.id, clerk_user_id=user.clerk_user_id, email=user.email),
    )
    return TestClient(app)


class _FakeComposioSdkClient:
    """In-memory stub for ComposioClient covering auth_configs, initiate_connection, execute_action, and disconnect."""

    def __init__(self, *, fail_create_config: bool = False, live_accounts: List[Any] | None = None) -> None:
        self.created_configs: List[Dict[str, Any]] = []
        self.existing_configs: List[Any] = []
        self.initiated: List[Dict[str, Any]] = []
        self.executed: List[Dict[str, Any]] = []
        self.deleted_accounts: List[str] = []
        self.live_accounts: List[Any] = list(live_accounts or [])
        self.fail_create_config = fail_create_config

        outer = self

        class _AuthConfigs:
            def list(self, **kwargs):
                return SimpleNamespace(items=list(outer.existing_configs), next_cursor=None)

            def create(self, *, toolkit, options):
                if outer.fail_create_config:
                    raise RuntimeError("composio 503")
                cfg_id = f"ac_{toolkit}_{len(outer.created_configs) + 1}"
                outer.created_configs.append({"id": cfg_id, "toolkit": toolkit, "options": options})
                obj = SimpleNamespace(
                    id=cfg_id, name=options.get("name"), status="ENABLED", toolkit=SimpleNamespace(slug=toolkit),
                )
                outer.existing_configs.append(obj)
                return obj

        class _ConnectedAccounts:
            def list(self, **kwargs):
                return SimpleNamespace(items=list(outer.live_accounts), next_cursor=None)

            def delete(self, *, nanoid):
                outer.deleted_accounts.append(nanoid)

        self.composio = SimpleNamespace(auth_configs=_AuthConfigs(), connected_accounts=_ConnectedAccounts())

    def is_no_auth_app(self, _app: str) -> bool:
        return False

    def initiate_connection(self, *, entity_id, app, callback_url=None, auth_config_id=None, auth_scheme=None):
        self.initiated.append({
            "entity_id": entity_id, "app": app, "callback_url": callback_url,
            "auth_config_id": auth_config_id, "auth_scheme": auth_scheme,
        })
        return {
            "redirect_url": f"https://connect.composio.dev/link/{app.lower()}/{auth_config_id or 'default'}",
            "auth_config_id": auth_config_id or "ac_default",
            "auth_scheme": auth_scheme or "OAUTH2",
        }

    def disconnect_account(self, entity_id: str, app: str, connected_account_id: str) -> int:
        _ = (entity_id, app)
        self.deleted_accounts.append(connected_account_id)
        return 1

    def disconnect_app(self, entity_id: str, app: str) -> int:
        _ = entity_id
        self.deleted_accounts.append(f"ALL:{app}")
        return 2

    def execute_action(self, *, action, params, entity_id, connected_account_id=None):
        self.executed.append({
            "action": action, "params": dict(params), "entity_id": entity_id,
            "connected_account_id": connected_account_id,
        })
        return {"success": True, "data": {"account_used": connected_account_id, "action": action}}


# ---------------------------------------------------------------------------
# 1. Dual-scope presets, fail-closed action classification & v3 Auth Configs
# ---------------------------------------------------------------------------


def test_five_dual_scope_presets_action_classifier_and_v3_auth_config_provisioning():
    assert set(DUAL_SCOPE_PRESETS.keys()) == {"GMAIL", "JIRA", "GITHUB", "SLACK", "SHOPIFY"}
    assert "repo:status" not in DUAL_SCOPE_PRESETS["GITHUB"][SCOPE_TIER_READ_ONLY].scopes
    for _app, tiers in DUAL_SCOPE_PRESETS.items():
        assert tiers[SCOPE_TIER_READ_ONLY].inheritable is True
        assert tiers[SCOPE_TIER_WRITE_APPROVED].inheritable is False
        assert tiers[SCOPE_TIER_READ_ONLY].scopes and tiers[SCOPE_TIER_WRITE_APPROVED].scopes

    # Fail-closed read vs write action classifier
    assert is_write_action("GMAIL", "GMAIL_FETCH_EMAILS") is False
    assert is_write_action("GMAIL", "GMAIL_LIST_THREADS") is False
    assert is_write_action("GMAIL", "GMAIL_SEND_EMAIL") is True
    assert is_write_action("GMAIL", "GMAIL_GET-AND-DELETE") is True
    assert is_write_action("JIRA", "JIRA_GET_ISSUE") is False
    assert is_write_action("JIRA", "JIRA_CREATE_ISSUE") is True
    assert is_write_action("SHOPIFY", "SHOPIFY_QUERY_GRAPHQL") is True
    assert is_write_action("SLACK", "SLACK_VERIFY_TOKEN") is True
    assert is_write_action("SHOPIFY", "SHOPIFY_UNKNOWN_MUTATION") is True

    # Alias validation
    assert normalize_alias("Read_Only") == "read_only"
    with pytest.raises(ValueError):
        normalize_alias("../bad alias!")

    # Programmatic Composio v3 Auth Config provisioning creates once, then reuses
    fake = _FakeComposioSdkClient()
    ac_ro, ro_scopes = ensure_scoped_auth_config(fake, "GMAIL", SCOPE_TIER_READ_ONLY)
    ac_wa, wa_scopes = ensure_scoped_auth_config(fake, "GMAIL", SCOPE_TIER_WRITE_APPROVED)
    assert ac_ro and ac_wa and ac_ro != ac_wa
    assert "gmail.readonly" in ro_scopes[0] and "gmail.send" in wa_scopes[0]
    assert fake.created_configs[0]["options"]["name"] == scoped_auth_config_name("GMAIL", SCOPE_TIER_READ_ONLY)
    ac_ro_again, _ = ensure_scoped_auth_config(fake, "GMAIL", SCOPE_TIER_READ_ONLY)
    assert ac_ro_again == ac_ro and len(fake.created_configs) == 2

    # Custom scopes get a SHA-256 suffixed Auth Config name so tenants cannot poison curated presets
    ac_custom, _ = ensure_scoped_auth_config(
        fake, "GMAIL", SCOPE_TIER_READ_ONLY, custom_scopes=["https://mail.google.com/"],
    )
    assert ac_custom != ac_ro
    assert fake.created_configs[-1]["options"]["name"].startswith("automatos-gmail-read_only-c")
    assert scoped_auth_config_name("GMAIL", SCOPE_TIER_READ_ONLY, custom_scopes=["https://mail.google.com/"]) != scoped_auth_config_name("GMAIL", SCOPE_TIER_READ_ONLY)

    # Fail closed on non-preset without custom_scopes (422) and on Composio error (503)
    with pytest.raises(ScopedAuthConfigError) as missing_err:
        ensure_scoped_auth_config(fake, "HUBSPOT", SCOPE_TIER_READ_ONLY)
    assert missing_err.value.status_code == 422

    failing = _FakeComposioSdkClient(fail_create_config=True)
    with pytest.raises(ScopedAuthConfigError) as sdk_err:
        ensure_scoped_auth_config(failing, "GMAIL", SCOPE_TIER_READ_ONLY)
    assert sdk_err.value.status_code == 503


# ---------------------------------------------------------------------------
# 2. Real-DB multi-account bindings, immutable scope_tier & single-alias disconnect
# ---------------------------------------------------------------------------


def test_multi_account_connect_policy_patch_and_single_alias_disconnect(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    fake = _FakeComposioSdkClient()
    monkeypatch.setattr(composio_connect, "composio_available", lambda: True)
    monkeypatch.setattr(composio_connect, "get_composio_client", lambda: fake)
    monkeypatch.setattr(composio_api, "get_composio_client", lambda: fake)

    ws, owner = _seed_ws(db_session)
    client = _composio_client_app(db_session, ws.id, owner)

    # 1. Scope presets endpoint lists all 5 curated connectors
    r_presets = client.get("/api/composio/scope-presets")
    assert r_presets.status_code == 200
    assert {p["app_name"] for p in r_presets.json()["presets"]} == {"GMAIL", "JIRA", "GITHUB", "SLACK", "SHOPIFY"}

    # 1b. Fail-fast 422 on invalid write_approved options or combining auth_scheme with scope_tier
    assert client.post("/api/composio/connect/GMAIL", json={"scope_tier": "write_approved", "inheritable": True}).status_code == 422
    assert client.post("/api/composio/connect/GMAIL", json={"scope_tier": "write_approved", "is_default": True}).status_code == 422
    assert client.post("/api/composio/connect/GMAIL", json={"scope_tier": "read_only", "auth_scheme": "OAUTH2"}).status_code == 422

    # 2. Connect Gmail read_only AND Gmail write_approved side by side under distinct Auth Configs
    r_ro = client.post("/api/composio/connect/GMAIL", json={"scope_tier": "read_only"})
    r_wa = client.post("/api/composio/connect/GMAIL", json={"scope_tier": "write_approved"})
    assert r_ro.status_code == 200 and r_ro.json()["alias"] == "read_only" and r_ro.json()["scope_tier"] == "read_only"
    assert r_wa.status_code == 200 and r_wa.json()["alias"] == "write_approved" and r_wa.json()["scope_tier"] == "write_approved"
    assert r_ro.json()["auth_config_id"] != r_wa.json()["auth_config_id"]
    assert "alias=write_approved" in fake.initiated[1]["callback_url"]

    # Activate both bindings with distinct Composio connected_account_ids
    em = EntityManager(db_session)
    entity = em.get_entity_by_workspace(ws.id)
    assert em.mark_connected(entity["id"], "GMAIL", "ca_gmail_ro_01", alias="read_only") is True
    assert em.mark_connected(entity["id"], "GMAIL", "ca_gmail_wa_02", alias="write_approved") is True

    conns = client.get("/api/composio/connections").json()
    by_alias = {c["alias"]: c for c in conns if c["app_name"] == "GMAIL"}
    assert set(by_alias.keys()) == {"read_only", "write_approved"}
    assert by_alias["read_only"]["inheritable"] is True and by_alias["read_only"]["is_default"] is True
    assert by_alias["write_approved"]["inheritable"] is False and by_alias["write_approved"]["is_default"] is False

    # 3. PATCH rejects scope_tier downgrade (extra="forbid"), inheritable=True, and is_default=True on write_approved
    assert client.patch("/api/composio/connections/GMAIL/write_approved", json={"scope_tier": "standard"}).status_code == 422
    assert client.patch("/api/composio/connections/GMAIL/write_approved", json={"inheritable": True}).status_code == 422
    assert client.patch("/api/composio/connections/GMAIL/write_approved", json={"is_default": True}).status_code == 422
    r_patch = client.patch("/api/composio/connections/GMAIL/write_approved", json={"is_default": False, "inheritable": False})
    assert r_patch.status_code == 200 and r_patch.json()["alias"] == "write_approved"

    # 3b. Blank alias query param is rejected (422) rather than disconnecting all accounts,
    # and reconnecting write_approved as standard is rejected (422)
    assert client.delete("/api/composio/connections/GMAIL?alias=%20").status_code == 422
    assert client.post("/api/composio/connect/GMAIL", json={"alias": "write_approved", "inheritable": True}).status_code == 422

    # 4. Single-alias DELETE removes ONLY ca_gmail_wa_02 and preserves ca_gmail_ro_01!
    r_del = client.delete("/api/composio/connections/GMAIL?alias=write_approved")
    assert r_del.status_code == 200 and r_del.json()["alias"] == "write_approved"
    assert fake.deleted_accounts == ["ca_gmail_wa_02"]
    remaining = client.get("/api/composio/connections").json()
    assert [c["alias"] for c in remaining if c["app_name"] == "GMAIL"] == ["read_only"]


# ---------------------------------------------------------------------------
# 3. Cross-alias settlement isolation & per-alias expiry
# ---------------------------------------------------------------------------


def test_cross_alias_settlement_and_per_alias_expiry_isolation(db_session):
    ws, _owner = _seed_ws(db_session)
    em = EntityManager(db_session)
    entity = em.get_or_create_entity(ws.id)
    em.add_connection(
        str(entity["id"]), "GMAIL", status="active", connection_id="ca_ro_10",
        alias="read_only", scope_tier=SCOPE_TIER_READ_ONLY, inheritable=True, is_default=True,
    )
    em.add_connection(
        str(entity["id"]), "GMAIL", status=PENDING, connection_id=None,
        alias="support_read", scope_tier=SCOPE_TIER_READ_ONLY, inheritable=True, is_default=False,
    )

    # Pending sibling cannot hijack ca_ro_10 already claimed by read_only
    acc_ro = SimpleNamespace(id="ca_ro_10", status="ACTIVE", created_at="2026-12-27T10:00:00Z", toolkit=SimpleNamespace(slug="gmail"))
    fake = _FakeComposioSdkClient(live_accounts=[acc_ro])
    settled = settle_pending(em, fake, entity, "GMAIL", None, alias="support_read")
    assert settled.status == PENDING and settled.connection_id is None

    # connected_at_composio for default refuses to steal read_only's account or a pending write_approved account
    assert connected_at_composio(em, fake, entity, "GMAIL", ws.id) is False
    ws2, _owner2 = _seed_ws(db_session)
    entity2 = em.get_or_create_entity(ws2.id)
    em.start_sign_in(
        entity2["id"], "GMAIL", {"auth_config_id": "ac_gmail_wa", "auth_scheme": "OAUTH2"},
        alias="write_approved", scope_tier=SCOPE_TIER_WRITE_APPROVED,
    )
    acc_wa = SimpleNamespace(id="ca_wa_unsettled", status="ACTIVE", created_at="2026-12-27T11:00:00Z", toolkit=SimpleNamespace(slug="gmail"))
    fake_wa = _FakeComposioSdkClient(live_accounts=[acc_wa])
    assert connected_at_composio(em, fake_wa, entity2, "GMAIL", ws2.id) is False
    assert em.get_connection_metadata(entity2["id"], "GMAIL") is None

    # Per-alias expiry: dead write_approved expires EVEN WHILE sibling read_only is still ACTIVE
    em.add_connection(
        str(entity["id"]), "GMAIL", status="active", connection_id="ca_wa_dead",
        alias="write_approved", scope_tier=SCOPE_TIER_WRITE_APPROVED, inheritable=False, is_default=False,
    )
    notified: List[str] = []
    assert mark_expired(
        db_session, fake, {**entity, "workspace_id": ws.id}, "GMAIL",
        notify=lambda _ws, app: notified.append(app),
        alias="write_approved", connection_id="ca_wa_dead",
    ) is True
    assert notified == ["GMAIL"]
    assert em.get_connection_by_alias(entity["id"], "GMAIL", alias="write_approved")["status"] == "expired"
    assert em.get_connection_by_alias(entity["id"], "GMAIL", alias="read_only")["status"] == "active"


# ---------------------------------------------------------------------------
# 4. Execution routing, safe non-inheritance & DB-verified approval gates
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_execution_routing_non_inheritance_and_approval_gates(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    ws, owner = _seed_ws(db_session, settings={"connector_policy": {"enforce_write_account_approval": True}})
    em = EntityManager(db_session)
    entity = em.get_or_create_entity(ws.id)
    em.add_connection(
        str(entity["id"]), "GMAIL", status="active", connection_id="ca_ro_100",
        alias="read_only", scope_tier=SCOPE_TIER_READ_ONLY, inheritable=True, is_default=True,
    )
    em.add_connection(
        str(entity["id"]), "GMAIL", status="active", connection_id="ca_wa_200",
        alias="write_approved", scope_tier=SCOPE_TIER_WRITE_APPROVED, inheritable=False, is_default=False,
    )

    fake = _FakeComposioSdkClient()
    executor = ComposioToolExecutor(db_session, client=fake)

    # 1. Read action with no alias routes safely to read_only account (ca_ro_100)
    res_read = await executor.execute(
        action="GMAIL_FETCH_EMAILS", params={"max_results": 5}, agent_id=1, workspace_id=ws.id,
        app_name="GMAIL", skip_validation=True,
    )
    assert res_read["success"] is True and res_read["data"]["account_used"] == "ca_ro_100"

    # 2. Write action explicitly targeting read_only alias is hard-refused
    res_ro_write = await executor.execute(
        action="GMAIL_SEND_EMAIL", params={"to": "a@b.test"}, agent_id=1, workspace_id=ws.id,
        app_name="GMAIL", skip_validation=True, connection_alias="read_only",
    )
    assert res_ro_write["success"] is False and res_ro_write["error_type"] == ERROR_READ_ONLY_WRITE_BLOCKED

    # 3. Write action with no alias NEVER silently uses non-inheritable write_approved
    res_implicit_write = await executor.execute(
        action="GMAIL_SEND_EMAIL", params={"to": "a@b.test"}, agent_id=1, workspace_id=ws.id,
        app_name="GMAIL", skip_validation=True,
    )
    assert res_implicit_write["success"] is False and res_implicit_write["error_type"] == ERROR_WRITE_NOT_INHERITABLE

    # 3b. Untrusted LLM params["_connection_alias"] CANNOT unlock non-inheritable write_approved
    res_llm_alias = await executor.execute(
        action="GMAIL_SEND_EMAIL", params={"to": "a@b.test", "_connection_alias": "write_approved"},
        agent_id=1, workspace_id=ws.id, app_name="GMAIL", skip_validation=True,
    )
    assert res_llm_alias["success"] is False and res_llm_alias["error_type"] == ERROR_WRITE_NOT_INHERITABLE

    # 4. Delegated sub-agent CANNOT inherit write_approved even with explicit server kwarg
    res_subagent = await executor.execute(
        action="GMAIL_SEND_EMAIL", params={"to": "a@b.test"}, agent_id=1, workspace_id=ws.id,
        app_name="GMAIL", skip_validation=True, connection_alias="write_approved",
        agent_context={"is_subagent": True},
    )
    assert res_subagent["success"] is False and res_subagent["error_type"] == ERROR_WRITE_NOT_INHERITABLE

    # 5. Unapproved write_approved, spoofed params, fake way_through, and unbacked workflow_run_id ALL fail closed
    for kwargs in (
        {"params": {"to": "a@b.test"}},
        {"params": {"to": "a@b.test", "_approval_context": {"approved_workflow_step": True, "workflow_run_id": "fake"}}},
        {"params": {"to": "a@b.test"}, "way_through": "not-the-sentinel"},
        {"params": {"to": "a@b.test"}, "approval_context": {"approved_workflow_step": True, "workflow_run_id": "nonexistent-run"}},
    ):
        res_bad = await executor.execute(
            action="GMAIL_SEND_EMAIL", agent_id=1, workspace_id=ws.id,
            app_name="GMAIL", skip_validation=True, connection_alias="write_approved", **kwargs,
        )
        assert res_bad["success"] is False and res_bad["error_type"] == ERROR_WRITE_APPROVAL_REQUIRED

    # 5b. Question grant (kind="question") CANNOT satisfy write_approved gate
    q_grant = ApprovalGrant(
        workspace_id=ws.id, subject_type="tool_call", subject_id="GMAIL:write_approved",
        tool_name="GMAIL_SEND_EMAIL", kind=KIND_QUESTION, status=GrantStatus.GRANTED.value,
        granted_by=f"user:{owner.id}",
    )
    db_session.add(q_grant)
    db_session.commit()
    res_q = await executor.execute(
        action="GMAIL_SEND_EMAIL", params={"to": "a@b.test"}, agent_id=1, workspace_id=ws.id,
        app_name="GMAIL", skip_validation=True, connection_alias="write_approved",
        approval_context={"approved_via_grant_id": q_grant.id},
    )
    assert res_q["success"] is False and res_q["error_type"] == ERROR_WRITE_APPROVAL_REQUIRED

    # 6. DB-verified workflow_step ApprovalGrant clears gate and executes on ca_wa_200!
    wf_grant = ApprovalGrant(
        workspace_id=ws.id, subject_type=SUBJECT_WORKFLOW_STEP, subject_id="run-123",
        tool_name="GMAIL_SEND_EMAIL", kind=KIND_APPROVAL, status=GrantStatus.GRANTED.value,
        granted_by=f"user:{owner.id}",
    )
    db_session.add(wf_grant)
    db_session.commit()
    res_wf = await executor.execute(
        action="GMAIL_SEND_EMAIL", params={"to": "a@b.test"}, agent_id=1, workspace_id=ws.id,
        app_name="GMAIL", skip_validation=True, connection_alias="write_approved",
        approval_context={"approved_workflow_step": True, "workflow_run_id": "run-123"},
    )
    assert res_wf["success"] is True and res_wf["data"]["account_used"] == "ca_wa_200"

    # 7. Enterprise hard-blocks write_approved EVEN when workspace opt-in is off, and passes with verified ApprovalGrant
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CALLS_COMPOSIO", True)
    assert editions.current().enforces_write_account_approval is True
    ws.settings = {}
    db_session.commit()

    res_ent_blocked = await executor.execute(
        action="GMAIL_SEND_EMAIL", params={"to": "a@b.test"}, agent_id=1, workspace_id=ws.id,
        app_name="GMAIL", skip_validation=True, connection_alias="write_approved",
    )
    assert res_ent_blocked["success"] is False and res_ent_blocked["error_type"] == ERROR_WRITE_APPROVAL_REQUIRED

    grant = ApprovalGrant(
        workspace_id=ws.id, subject_type="tool_call", subject_id="GMAIL:write_approved",
        tool_name="GMAIL_SEND_EMAIL", kind=KIND_APPROVAL, status=GrantStatus.GRANTED.value,
        granted_by=f"user:{owner.id}",
    )
    db_session.add(grant)
    db_session.commit()
    res_ent_ok = await executor.execute(
        action="GMAIL_SEND_EMAIL", params={"to": "a@b.test"}, agent_id=1, workspace_id=ws.id,
        app_name="GMAIL", skip_validation=True, connection_alias="write_approved",
        approval_context={"approved_via_grant_id": grant.id},
    )
    assert res_ent_ok["success"] is True and res_ent_ok["data"]["account_used"] == "ca_wa_200"
