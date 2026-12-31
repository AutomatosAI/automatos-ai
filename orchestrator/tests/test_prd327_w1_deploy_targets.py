"""PRD-327 Wave 1 (US-101..US-104) — Unified Deploy Targets protocol, registry, API & Auto tool tests."""
from __future__ import annotations

import asyncio
import base64
import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.pdlc_deploy_targets import router as deploy_targets_router
from config import config
from consumers.chatbot.auto import _PLATFORM_KEYWORDS
from consumers.chatbot.intent_classifier import SmartIntentClassifier
from core import editions
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.credentials.encryption import get_encryption_service
from core.database.database import SessionLocal, get_db
from core.models.approval_grants import SUBJECT_WORKFLOW_STEP, ApprovalGrant, GrantStatus
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.core import User, UserApiKey
from core.models.credentials import Credential, CredentialType
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_clusters import CLUSTER_STATUS_ONLINE, PdlcClusterAgent
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowVersion
from core.models.workspaces import Workspace
from core.security.server_key_excluded import A_PERSON_ONLY, EXCLUDED
from core.workspaces.audit import AuditLog
from core.workspaces.models import WorkspaceMember
from modules.tools.discovery.action_registry import get_action_registry
from modules.tools.discovery.card_question_site import _credential_label
from modules.tools.discovery.driver_aware_actions import DRIVER_AWARE_ACTIONS
from modules.tools.discovery.handlers_pdlc_concierge import PDLC_CONCIERGE_HANDLERS
from modules.tools.discovery.room_reads import ALLOWED_IN_A_ROOM
from services.deploy_targets import (
    CLUSTER_AGENT_PROVIDER_ID,
    KIND_CLOUD_HOSTING,
    KIND_CLUSTER_AGENT,
    DeployTargetProvider,
    DeployTargetSummary,
    FirebaseHostingProvider,
    LivePromoteOutput,
    PreviewDeployOutput,
    ProbeResult,
    PromotionApproval,
    get_hosting_provider,
    is_hosting_provider,
    list_hosting_provider_ids,
    list_provider_descriptors,
    register_hosting_provider,
    unregister_hosting_provider,
)
from services.onboarding.goal_prerequisites import check_goal_prerequisites
from services.pdlc import deploy_checks
from services.pdlc.zero_to_site import ZeroToSiteError, bootstrap_zero_to_site_pdlc
from services.workflow_engine.checks.base import Call, CheckFailed

MOCK_PROVIDER_ID = "mock_cloud_hosting"
TARGET_KEYS = {
    "id", "provider", "kind", "name", "status", "region_or_location",
    "url_or_endpoint", "capabilities", "metadata", "created_at", "updated_at",
}
PROVIDER_KEYS = {"provider_id", "display_name", "kind", "supports_static_bundle", "connect_href"}
PROBE_KEYS = {"target_id", "provider", "kind", "ok", "status", "message", "details"}


class _MockHostingProvider:
    """In-memory pluggable hosting provider proving zero Firebase hardcoding."""

    provider_id = MOCK_PROVIDER_ID
    display_name = "Mock Cloud Hosting"
    kind = KIND_CLOUD_HOSTING
    supports_static_bundle = True
    connect_href = f"/tools?capability=deploy_target&connect={MOCK_PROVIDER_ID}"

    def __init__(self) -> None:
        self.probe_calls: list[Dict[str, Any]] = []
        self.preview_calls: list[Dict[str, Any]] = []
        self.promote_calls: list[Dict[str, Any]] = []

    async def validate_credential(
        self, cred_data: Mapping[str, Any], *, db: Any = None, credential: Any = None, workspace_id: Any = None
    ) -> ProbeResult:
        self.probe_calls.append({"cred_id": getattr(credential, "id", None), "app_id": cred_data.get("app_id")})
        return ProbeResult(
            target_id=str(getattr(credential, "id", "")), provider=self.provider_id, kind=self.kind,
            ok=True, status="active", message=f"Mock Cloud app '{cred_data.get('app_id', 'app')}' reachable.",
            details={"app_id": cred_data.get("app_id"), "region": cred_data.get("region", "eu-north-1")},
        )

    async def deploy_preview(
        self, cred_data: Mapping[str, Any], files: Mapping[str, bytes], *, channel_or_branch: str,
        expire_ttl: str = "7d", release_message: Optional[str] = None,
        db: Any = None, credential: Any = None, workspace_id: Any = None,
    ) -> PreviewDeployOutput:
        app_id = str(cred_data.get("app_id") or "mock-app-01")
        self.preview_calls.append({"app_id": app_id, "branch": channel_or_branch, "files": sorted(files)})
        return PreviewDeployOutput(
            provider=self.provider_id, target_ref=app_id, channel_or_branch=channel_or_branch,
            version_ref="job-mock-101", preview_url=f"https://{channel_or_branch}.{app_id}.mockcloud.test/",
            release_ref="rel-preview-101", file_count=len(files), uploaded_count=len(files),
            content_manifest_sha256="sha256-mock-manifest",
        )

    async def promote_live(
        self, cred_data: Mapping[str, Any], preview: PreviewDeployOutput, *, requested_version_ref: str,
        approval_grant: Optional[PromotionApproval], db: Any = None, credential: Any = None, workspace_id: Any = None,
    ) -> LivePromoteOutput:
        assert approval_grant is not None and approval_grant.approved and approval_grant.grant_id
        self.promote_calls.append({"target_ref": preview.target_ref, "version_ref": requested_version_ref})
        return LivePromoteOutput(
            provider=self.provider_id, target_ref=preview.target_ref, version_ref=requested_version_ref,
            live_url=f"https://main.{preview.target_ref}.mockcloud.test/", release_ref="rel-live-101",
        )

    def summarize_credential(
        self, credential: Any, cred_data: Optional[Mapping[str, Any]] = None
    ) -> DeployTargetSummary:
        app_id = str((cred_data or {}).get("app_id") or "mock-app")
        region = str((cred_data or {}).get("region") or "eu-north-1")
        return DeployTargetSummary(
            id=str(credential.id), provider=self.provider_id, kind=self.kind, name=str(credential.name),
            status="active", region_or_location=region, url_or_endpoint=f"https://main.{app_id}.mockcloud.test/",
            capabilities=("static_bundle", "preview_branch", "live_promote"),
            metadata={"credential_id": int(credential.id), "app_id": app_id, "region": region},
            created_at=credential.created_at.isoformat() if credential.created_at else None,
            updated_at=credential.updated_at.isoformat() if credential.updated_at else None,
        )


@pytest.fixture()
def mock_provider():
    prov = _MockHostingProvider()
    register_hosting_provider(prov)
    try:
        yield prov
    finally:
        unregister_hosting_provider(MOCK_PROVIDER_ID)


def _seed_ws_and_users(db, *, pdlc_enabled: bool = True):
    sfx = uuid.uuid4().hex[:8]
    ws = Workspace(id=uuid.uuid4(), name=f"PRD327 WS {sfx}", slug=f"prd327-{sfx}", settings={"pdlc_enabled": pdlc_enabled})
    owner = User(username=f"own-{sfx}", clerk_user_id=f"clk_own_{sfx}", email=f"own-{sfx}@example.test", name="Owner", is_active=True)
    viewer = User(username=f"vwr-{sfx}", clerk_user_id=f"clk_vwr_{sfx}", email=f"vwr-{sfx}@example.test", name="Viewer", is_active=True)
    db.add_all([ws, owner, viewer])
    db.flush()
    db.add_all([
        WorkspaceMember(workspace_id=ws.id, user_id=owner.id, role="owner", is_active=True),
        WorkspaceMember(workspace_id=ws.id, user_id=viewer.id, role="viewer", is_active=True),
    ])
    db.flush()
    return ws, {
        "owner": SimpleNamespace(id=owner.id, clerk_user_id=owner.clerk_user_id, email=owner.email),
        "viewer": SimpleNamespace(id=viewer.id, clerk_user_id=viewer.clerk_user_id, email=viewer.email),
    }


def _seed_hosting_cred(db, ws_id: uuid.UUID, type_name: str, name: str, payload: Dict[str, Any]) -> Credential:
    ct = db.query(CredentialType).filter(CredentialType.name == type_name).first()
    if ct is None:
        ct = CredentialType(
            name=type_name, display_name=type_name.replace("_", " ").title(),
            category="deploy_target", schema_definition=[], is_active=True,
        )
        db.add(ct)
        db.flush()
    cred = Credential(
        workspace_id=ws_id, credential_type_id=ct.id, name=name, environment="production",
        encrypted_data=get_encryption_service().encrypt_dict(payload), source_kind="internal_encrypted", is_active=True,
    )
    db.add(cred)
    db.flush()
    return cred


def _seed_cluster_agent(db, ws_id: uuid.UUID, *, slug: str, status: str = CLUSTER_STATUS_ONLINE) -> PdlcClusterAgent:
    agent = PdlcClusterAgent(
        workspace_id=ws_id, name=f"Cluster {slug}", cluster_slug=slug,
        allowed_namespaces=["app-dev", "app-prod"], sandbox_namespace="app-dev",
        managed_secret_names=["db-url"], capabilities=["deploy_k8s", "sync_secret"],
        bootstrap_token_hash=f"secret-hash-must-never-leak-{uuid.uuid4().hex}",
        status=status, key_id="k1-abcd", agent_version="0.4.0", last_heartbeat_at=datetime.now(timezone.utc),
    )
    db.add(agent)
    db.flush()
    return agent


def _make_client(ws_id: uuid.UUID, user: Optional[SimpleNamespace], *, auth_type: str = "clerk") -> TestClient:
    app = FastAPI()
    app.include_router(deploy_targets_router)

    def _override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    def _override_ctx() -> RequestContext:
        if user is not None:
            u = UserContext(
                id=str(user.id),
                clerk_user_id=getattr(user, "clerk_user_id", None),
                email=user.email,
                system_role=getattr(user, "system_role", "user"),
            )
        else:
            u = None
        return RequestContext(workspace_id=ws_id, user=u, auth_type=auth_type)

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_request_context_hybrid] = _override_ctx
    return TestClient(app)


def _seed_mock_deploy_run(ws_id: uuid.UUID, owner_id: int, mock_cred_id: int) -> uuid.UUID:
    with SessionLocal() as db:
        db.add(PdlcApp(
            workspace_id=ws_id, name="mock-site", repository="acme/mock-site", folder=".", default_branch="main",
            detected_config={"sandbox_mode": "none", "deploy_credential_id": mock_cred_id, "deploy_provider": MOCK_PROVIDER_ID},
            created_by=owner_id, updated_by=owner_id,
        ))
        defn = WorkflowDefinition(workspace_id=ws_id, name=f"wf-{ws_id.hex[:6]}", title="Mock Site", latest_version=1)
        db.add(defn)
        db.flush()
        wf_yaml = (
            "name: mock-site\nsteps:\n"
            "  - id: deploy-preview\n    check: pdlc.deploy-preview\n"
            "  - id: approve-live\n    approval:\n      - from: ['role:owner']\n"
            "  - id: merge-pr\n    check: pdlc.merge-site-pr\n"
            "  - id: promote-live\n    check: pdlc.promote-preview\n"
        )
        ver = WorkflowVersion(definition_id=defn.id, version=1, source=wf_yaml, digest="sha256:mock")
        run = WorkflowRun(
            workspace_id=ws_id, definition_id=defn.id, version=1, title="Run", about="Mock deploy",
            facts={}, agents={}, state="running", started_by=owner_id, record={"steps": {}},
        )
        db.add_all([ver, run])
        db.commit()
        return run.id


def test_us101_registry_auto_registers_firebase_and_pluggable_provider(mock_provider):
    fb = get_hosting_provider("google_firebase_hosting")
    assert isinstance(fb, FirebaseHostingProvider)
    assert isinstance(fb, DeployTargetProvider)
    assert isinstance(mock_provider, DeployTargetProvider)
    assert is_hosting_provider("google_firebase_hosting") and is_hosting_provider(MOCK_PROVIDER_ID)
    assert not is_hosting_provider("jira_api_token")
    assert set(list_hosting_provider_ids()) >= {"google_firebase_hosting", MOCK_PROVIDER_ID}

    descriptors = {d.provider_id: d.to_dict() for d in list_provider_descriptors()}
    assert {"google_firebase_hosting", MOCK_PROVIDER_ID, CLUSTER_AGENT_PROVIDER_ID} <= set(descriptors)
    for desc in descriptors.values():
        assert set(desc.keys()) == PROVIDER_KEYS

    fake_cred = SimpleNamespace(
        id=99, name="Prod Firebase", environment="production", source_kind="internal_encrypted",
        test_status="passed", is_active=True, created_at=None, updated_at=None,
    )
    summary = fb.summarize_credential(
        fake_cred, {"project_id": "demo-proj", "site_id": "demo-site", "service_account_json": "PRIVATE-KEY-SECRET"},
    )
    assert "PRIVATE-KEY-SECRET" not in json.dumps(summary.to_dict())
    assert summary.url_or_endpoint == "https://demo-site.web.app"


def test_us102_goal_prerequisites_and_zero_to_site_accept_mock_provider(mock_provider, monkeypatch):
    monkeypatch.setattr(editions, "current", lambda: SimpleNamespace(
        calls_composio=True, independent_approval_lock=editions.LOCK_OFF,
        pdlc_default_approval_policy="flexible", anonymous_operator=False,
    ))

    class _FakeGh:
        async def execute(self, *, action, params, **_kw):
            name = params["name"]
            return {"success": True, "data": {"full_name": f"acme/{name}", "default_branch": "main", "html_url": f"https://github.com/acme/{name}"}}

    @asynccontextmanager
    async def _fake_exec(_ws):
        yield _FakeGh()

    monkeypatch.setattr("services.pdlc.zero_to_site.gh_checks._executor", _fake_exec)

    with SessionLocal() as db:
        ws, users = _seed_ws_and_users(db)
        db.add(UserApiKey(workspace_id=ws.id, provider="openrouter", encrypted_key="enc", is_active=True))
        ent = ComposioEntity(workspace_id=ws.id, composio_entity_id=f"ws-{ws.id}")
        db.add(ent)
        db.flush()
        db.add(ComposioConnection(entity_id=ent.id, app_name="GITHUB", status="ACTIVE", alias="default"))
        db.flush()

        before = check_goal_prerequisites(db, ws.id)
        assert before["next_step"] == "deploy_target"
        assert before["next_card"]["credential_type"] == "google_firebase_hosting"

        mock_cred = _seed_hosting_cred(db, ws.id, MOCK_PROVIDER_ID, "My Mock Cloud", {"app_id": "d1234567890", "region": "eu-north-1"})
        jira_cred = _seed_hosting_cred(db, ws.id, "jira_api_token", "Jira", {"api_token": "tok"})
        db.commit()

        after = check_goal_prerequisites(db, ws.id)
        deploy_step = next(s for s in after["steps"] if s["id"] == "deploy_target")
        assert deploy_step["status"] == "done" and deploy_step["details"]["provider"] == MOCK_PROVIDER_ID
        assert after["next_step"] == "pdlc_app"

        assert MOCK_PROVIDER_ID in _credential_label(db, ws.id, mock_cred.id)
        assert "not an active hosting deploy target" in _credential_label(db, ws.id, jira_cred.id)

        with pytest.raises(ZeroToSiteError, match="google_firebase_hosting"):
            asyncio.run(bootstrap_zero_to_site_pdlc(
                db, ws.id, actor_id=users["owner"].id, deploy_credential_id=jira_cred.id, create_repo_name="site-bad",
            ))

        boot = asyncio.run(bootstrap_zero_to_site_pdlc(
            db, ws.id, actor_id=users["owner"].id, deploy_credential_id=mock_cred.id, create_repo_name="site-mock",
        ))
        assert boot["deploy_provider"] == MOCK_PROVIDER_ID
        app_row = db.query(PdlcApp).filter(PdlcApp.id == uuid.UUID(boot["app_id"])).one()
        assert app_row.detected_config["deploy_provider"] == MOCK_PROVIDER_ID


@asynccontextmanager
async def _fake_static_reading(_ws):
    async def _ask(action, _params):
        if action == "GITHUB_GET_A_TREE":
            return {"truncated": False, "tree": [{"path": "index.html", "type": "blob", "mode": "100644", "sha": "1" * 40, "size": 10}]}
        return {"encoding": "base64", "content": base64.b64encode(b"<h1>Hi</h1>").decode("ascii")}

    yield _ask


def test_us102_deploy_checks_dispatch_mock_provider_and_fail_closed_without_grant(mock_provider, monkeypatch):
    commit_sha = "d" * 40
    with SessionLocal() as db:
        ws, users = _seed_ws_and_users(db)
        mock_cred = _seed_hosting_cred(db, ws.id, MOCK_PROVIDER_ID, "Mock Hosting", {"app_id": "d9876543210", "region": "eu-north-1"})
        db.commit()
        ws_id, owner_id, viewer_id, cred_id = ws.id, users["owner"].id, users["viewer"].id, mock_cred.id
    run_id = _seed_mock_deploy_run(ws_id, owner_id, cred_id)

    monkeypatch.setattr(deploy_checks.gh_checks, "reading", _fake_static_reading)
    prev = asyncio.run(deploy_checks.do_deploy_preview(Call(
        workspace_id=ws_id, run_id=run_id, step="deploy-preview",
        inputs={"repo": "acme/mock-site", "commit": commit_sha, "credential_id": cred_id, "channel_id": "preview", "public_dir": "", "expire_ttl": "7d"},
    )))
    assert prev["version_name"] == "job-mock-101" and prev["site_id"] == "d9876543210"
    assert len(mock_provider.preview_calls) == 1

    with SessionLocal() as db:
        r = db.query(WorkflowRun).filter(WorkflowRun.id == run_id).one()
        r.record = {"steps": {
            "deploy-preview": {"state": "done", "answer": prev},
            "approve-live": {"state": "done"},
            "merge-pr": {"state": "done", "answer": {"commit_sha": commit_sha, "merged_as": commit_sha}},
        }}
        db.commit()

    promote_call = Call(
        workspace_id=ws_id, run_id=run_id, step="promote-live",
        inputs={
            "site_id": "d9876543210", "version_name": "job-mock-101", "commit_sha": commit_sha,
            "credential_id": cred_id, "preview_step_id": "deploy-preview",
            "merge_step_id": "merge-pr", "approval_step_id": "approve-live",
        },
    )
    with pytest.raises(CheckFailed, match="ApprovalGrant"):
        asyncio.run(deploy_checks.do_promote_preview(promote_call))
    assert mock_provider.promote_calls == []

    with SessionLocal() as db:
        grant = ApprovalGrant(
            workspace_id=ws_id, subject_type=SUBJECT_WORKFLOW_STEP, subject_id=f"{run_id}:approve-live",
            status=GrantStatus.GRANTED.value, granted_by=f"user:{viewer_id}",
            granted_at=datetime.now(timezone.utc), expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
            details={"sort": "approval", "covers": [{"step": "promote-live"}], "askers": [owner_id]},
        )
        db.add(grant)
        db.commit()
        grant_id = grant.id

    live = asyncio.run(deploy_checks.do_promote_preview(promote_call))
    assert live["live_url"] == "https://main.d9876543210.mockcloud.test/" and live["approval_grant_id"] == grant_id
    assert len(mock_provider.promote_calls) == 1
    with SessionLocal() as db:
        audit = db.query(AuditLog).filter(AuditLog.workspace_id == ws_id, AuditLog.action == "pdlc:deploy_promoted_live").first()
        assert audit is not None and audit.details["approval_grant_id"] == grant_id


def test_us103_unified_api_filters_isolation_rbac_and_probe(mock_provider, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    with SessionLocal() as db:
        ws_a, users_a = _seed_ws_and_users(db, pdlc_enabled=True)
        ws_b, _ = _seed_ws_and_users(db, pdlc_enabled=True)
        ws_off, users_off = _seed_ws_and_users(db, pdlc_enabled=False)

        fb_a = _seed_hosting_cred(db, ws_a.id, "google_firebase_hosting", "Firebase A", {"project_id": "proj-a1", "site_id": "site-a1", "service_account_json": "SUPER-SECRET"})
        mock_a = _seed_hosting_cred(db, ws_a.id, MOCK_PROVIDER_ID, "Mock A", {"app_id": "app-a1", "region": "eu-north-1"})
        cl_a = _seed_cluster_agent(db, ws_a.id, slug="k3s-a", status=CLUSTER_STATUS_ONLINE)
        mock_b = _seed_hosting_cred(db, ws_b.id, MOCK_PROVIDER_ID, "Mock B", {"app_id": "app-b1", "region": "us-east-1"})
        cl_b = _seed_cluster_agent(db, ws_b.id, slug="k3s-b", status="offline")
        db.commit()
        fb_a_id, mock_a_id, cl_a_id = str(fb_a.id), str(mock_a.id), str(cl_a.id)
        mock_b_id, cl_b_id = str(mock_b.id), str(cl_b.id)
        ws_a_id, ws_off_id = ws_a.id, ws_off.id

    owner_a, viewer_a = _make_client(ws_a_id, users_a["owner"]), _make_client(ws_a_id, users_a["viewer"])
    server_key_a, owner_off = _make_client(ws_a_id, None, auth_type="api_key"), _make_client(ws_off_id, users_off["owner"])
    sdk_key_a = _make_client(ws_a_id, None, auth_type="sdk_key")

    assert server_key_a.get("/api/v1/pdlc/deploy-targets").status_code == 403
    assert sdk_key_a.get("/api/v1/pdlc/deploy-targets").status_code == 403
    assert server_key_a.post(f"/api/v1/pdlc/deploy-targets/{mock_a_id}/probe").status_code == 403
    assert owner_off.get("/api/v1/pdlc/deploy-targets").status_code == 403
    assert owner_off.post(f"/api/v1/pdlc/deploy-targets/{mock_a_id}/probe").status_code == 403

    resp = viewer_a.get("/api/v1/pdlc/deploy-targets")
    assert resp.status_code == 200
    assert "SUPER-SECRET" not in resp.text and "secret-hash-must-never-leak" not in resp.text
    body = resp.json()
    assert {t["id"] for t in body["targets"]} == {fb_a_id, mock_a_id, cl_a_id}
    assert all(set(t.keys()) == TARGET_KEYS for t in body["targets"])
    assert all(set(p.keys()) == PROVIDER_KEYS for p in body["providers"])

    assert {t["id"] for t in owner_a.get("/api/v1/pdlc/deploy-targets?kind=cloud_hosting").json()["targets"]} == {fb_a_id, mock_a_id}
    assert {t["id"] for t in owner_a.get("/api/v1/pdlc/deploy-targets?kind=cluster_agent").json()["targets"]} == {cl_a_id}
    assert {t["id"] for t in owner_a.get(f"/api/v1/pdlc/deploy-targets?provider={MOCK_PROVIDER_ID}").json()["targets"]} == {mock_a_id}
    assert owner_a.get("/api/v1/pdlc/deploy-targets?kind=bogus").status_code == 400

    assert viewer_a.post(f"/api/v1/pdlc/deploy-targets/{mock_a_id}/probe").status_code == 403
    p_mock = owner_a.post(f"/api/v1/pdlc/deploy-targets/{mock_a_id}/probe").json()
    assert set(p_mock.keys()) == PROBE_KEYS and p_mock["ok"] is True and p_mock["kind"] == KIND_CLOUD_HOSTING
    p_cl = owner_a.post(f"/api/v1/pdlc/deploy-targets/{cl_a_id}/probe").json()
    assert set(p_cl.keys()) == PROBE_KEYS and p_cl["ok"] is True and p_cl["provider"] == CLUSTER_AGENT_PROVIDER_ID
    assert owner_a.post(f"/api/v1/pdlc/deploy-targets/{mock_b_id}/probe").status_code == 404
    assert owner_a.post(f"/api/v1/pdlc/deploy-targets/{cl_b_id}/probe").status_code == 404
    assert owner_a.post("/api/v1/pdlc/deploy-targets/not-a-valid-id/probe").status_code == 404


def test_us103_auto_tool_platform_pdlc_list_deploy_targets_wired_and_executes(mock_provider, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    defn = get_action_registry().get("platform_pdlc_list_deploy_targets")
    assert defn is not None and defn.permission_level == "read" and not defn.admin_only
    assert EXCLUDED["platform_pdlc_list_deploy_targets"] == A_PERSON_ONLY
    assert "platform_pdlc_list_deploy_targets" in ALLOWED_IN_A_ROOM
    assert "platform_pdlc_list_deploy_targets" in DRIVER_AWARE_ACTIONS
    assert "platform_pdlc_list_deploy_targets" in _PLATFORM_KEYWORDS
    assert "platform_pdlc_list_deploy_targets" in SmartIntentClassifier()._get_platform_tool_hints("list connected deploy targets for pdlc")

    with SessionLocal() as db:
        ws, users = _seed_ws_and_users(db)
        _seed_hosting_cred(db, ws.id, MOCK_PROVIDER_ID, "Concierge Mock", {"app_id": "app-auto-1", "region": "eu-north-1"})
        _seed_cluster_agent(db, ws.id, slug="k3s-concierge", status=CLUSTER_STATUS_ONLINE)
        db.commit()

        anon = asyncio.run(PDLC_CONCIERGE_HANDLERS["platform_pdlc_list_deploy_targets"](db, ws.id, {}))
        assert anon["success"] is False and anon["error_code"] == "not_allowed"

        res = asyncio.run(PDLC_CONCIERGE_HANDLERS["platform_pdlc_list_deploy_targets"](
            db, ws.id, {"_driving_user_id": users["viewer"].id},
        ))
        assert res["success"] is True and res["total"] == 2
        assert {t["kind"] for t in res["targets"]} == {KIND_CLOUD_HOSTING, KIND_CLUSTER_AGENT}

        only_k8s = asyncio.run(PDLC_CONCIERGE_HANDLERS["platform_pdlc_list_deploy_targets"](
            db, ws.id, {"_driving_user_id": users["viewer"].id, "kind": KIND_CLUSTER_AGENT},
        ))
        assert only_k8s["success"] is True and only_k8s["total"] == 1
        assert only_k8s["targets"][0]["provider"] == CLUSTER_AGENT_PROVIDER_ID


def test_us103_deploy_targets_allows_local_operator_and_blocks_server_keys(mock_provider, monkeypatch):
    """Issue #2255: default local/open operator works on /api/v1/pdlc/deploy-targets while api_key/sdk_key stay 403."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    with SessionLocal() as db:
        ws, users = _seed_ws_and_users(db, pdlc_enabled=True)
        mock_c = _seed_hosting_cred(db, ws.id, MOCK_PROVIDER_ID, "Local Mock", {"app_id": "app-loc", "region": "eu-north-1"})
        db.commit()
        ws_id, mock_id = ws.id, str(mock_c.id)

    local_op = _make_client(ws_id, SimpleNamespace(id=0, clerk_user_id=None, email="local@automatos.local", system_role="super_admin"), auth_type="anonymous")
    api_key = _make_client(ws_id, None, auth_type="api_key")
    sdk_key = _make_client(ws_id, None, auth_type="sdk_key")

    assert local_op.get("/api/v1/pdlc/deploy-targets").status_code == 200
    assert local_op.post(f"/api/v1/pdlc/deploy-targets/{mock_id}/probe").status_code == 200
    assert api_key.get("/api/v1/pdlc/deploy-targets").status_code == 403
    assert sdk_key.post(f"/api/v1/pdlc/deploy-targets/{mock_id}/probe").status_code == 403
