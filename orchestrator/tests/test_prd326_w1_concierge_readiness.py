"""PRD-326 Wave 1 (US-101, US-104): Auto PDLC Concierge, Multi-Goal Readiness, Shopify Custom App & Timeline tests."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.pdlc_apps import router as pdlc_apps_router
from api.pdlc_changes import router as pdlc_changes_router
from api.pdlc_environments import router as pdlc_envs_router
from api.shopify_custom_app import router as shopify_custom_router
from consumers.chatbot import auto as chatbot_auto
from consumers.chatbot.intent_classifier import SmartIntentClassifier
from consumers.chatbot.turn_parts import turn_parts
from core import editions
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.composio.scope_tiers import SCOPE_TIER_READ_ONLY, SCOPE_TIER_WRITE_APPROVED
from core.credentials.encryption import get_encryption_service
from core.database.database import SessionLocal, get_db
from core.models.approval_grants import (
    ApprovalGrant,
    GrantStatus,
    SUBJECT_PDLC_PROMOTION as MODEL_SUBJECT_PROMO,
)
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.core import BoardTask, User, UserApiKey
from core.models.pdlc_apps import PDLC_LEVEL_CHECKABLE, PDLC_LEVEL_RELEASABLE, PdlcApp
from core.models.pdlc_compound import PdlcCompoundLearning
from core.models.pdlc_environments import PROMOTION_STATUS_LIVE, PdlcEnvironmentPromotion
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowVersion
from core.models.workspaces import Workspace
from core.security.server_key_excluded import A_PERSON_ONLY, EXCLUDED, PLATFORM_ADMIN
from core.workspaces.audit import AuditLog
from core.workspaces.models import WorkspaceMember
from modules.tools.discovery.action_registry import ActionRegistry
from modules.tools.discovery.actions_pdlc_concierge import register_pdlc_concierge_actions
from modules.tools.discovery.driver_aware_actions import DRIVER_AWARE_ACTIONS
from modules.tools.discovery.handlers_pdlc_concierge import PDLC_CONCIERGE_HANDLERS
from modules.tools.discovery.owner_only import OWNER_ONLY_ACTIONS, VERBS
from modules.tools.discovery.platform_executor import ASKS_EVEN_UNDER_FULL_AUTONOMY, PLATFORM_HANDLERS
from modules.tools.discovery.room_reads import ALLOWED_IN_A_ROOM, KEPT_FOR_LATER_RUNS
from modules.tools.execution.change_timeline_card import CHANGE_TIMELINE_PART, sanitize_change_timeline
from services.onboarding.goal_prerequisites import (
    GOAL_ADD_FEATURE,
    GOAL_CONNECT_AUTOMATION,
    GOAL_DEPLOY_SERVICE,
    GOAL_PUBLISH_SITE,
    check_goal_prerequisites,
    normalize_goal,
)
from services.pdlc.env_presets import seed_default_environments_for_app
from services.pdlc.k8s_manifest_renderer import SECRET_SYNC_EXTERNAL_SECRETS

DIGEST_OK = "sha256:" + ("a" * 64)
COMMIT_OK = "b" * 40


def _user_snap(u: User) -> SimpleNamespace:
    return SimpleNamespace(id=u.id, clerk_user_id=u.clerk_user_id, email=u.email, name=u.name)


def _seed_ws_and_users(db, *, ws_settings=None):
    ws = Workspace(
        id=uuid4(),
        name=f"PRD326 WS {uuid4().hex[:6]}",
        slug=f"prd326-{uuid4().hex[:8]}",
        settings=ws_settings or {},
    )
    db.add(ws)
    db.flush()
    users = {}
    for role in ("owner", "admin", "viewer"):
        uid = uuid4().hex[:8]
        u = User(
            username=f"{role}_{uid}",
            clerk_user_id=f"clk_{role}_{uid}",
            email=f"{role}_{uid}@example.test",
            name=f"{role.title()} User",
        )
        db.add(u)
        db.flush()
        db.add(WorkspaceMember(workspace_id=ws.id, user_id=u.id, role=role))
        users[role] = u
    db.flush()
    return ws, users


def _make_client(ws_id, user, *, auth_type="clerk"):
    app = FastAPI()
    app.include_router(pdlc_apps_router)
    app.include_router(pdlc_changes_router)
    app.include_router(pdlc_envs_router)
    app.include_router(shopify_custom_router)

    ctx = RequestContext(
        workspace_id=ws_id,
        user=UserContext(id=user.clerk_user_id, clerk_user_id=user.clerk_user_id, email=user.email),
        auth_type=auth_type,
    )

    def _override_ctx():
        return ctx

    def _override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_request_context_hybrid] = _override_ctx
    app.dependency_overrides[get_db] = _override_db
    return TestClient(app)


def _locked_grill_me_card():
    return {
        "type": "grill_me_card@1",
        "card_id": "gm_a1b2c3d4",
        "title": "Notify ops by email when factory receives a shipment",
        "context": "Cross-island shipment event to Gmail notification",
        "locked": True,
        "locked_at": "2026-12-30T12:00:00+00:00",
        "answered_by": "user:99",
        "questions": [
            {
                "id": "trigger",
                "prompt": "When should the notification fire?",
                "multi_select": False,
                "allow_other": True,
                "options": [
                    {"id": "shipment", "label": "On shipment received", "recommended": True},
                    {"id": "daily", "label": "Daily summary", "recommended": False},
                ],
            },
            {
                "id": "guardrail",
                "prompt": "How should Dev and Staging handle emails?",
                "multi_select": False,
                "allow_other": False,
                "options": [
                    {"id": "three_stage", "label": "Sandbox in Dev, allowlist in Staging, live in Prod", "recommended": True},
                    {"id": "live_all", "label": "Send everywhere", "recommended": False},
                ],
            },
        ],
        "answers": [
            {"question_id": "trigger", "selected_option_ids": ["shipment"], "other_text": "PII note: email ops@acme.test"},
            {"question_id": "guardrail", "selected_option_ids": ["three_stage"], "other_text": None},
        ],
    }


def test_us101_concierge_tool_registration_rbac_and_confirmation_gates():
    reg = ActionRegistry()
    register_pdlc_concierge_actions(reg)
    expected = {
        "platform_pdlc_list_apps": ("read", False, False, A_PERSON_ONLY),
        "platform_pdlc_get_app": ("read", False, False, A_PERSON_ONLY),
        "platform_pdlc_compile_spec": ("write", False, False, A_PERSON_ONLY),
        "platform_pdlc_start_change": ("write", True, False, A_PERSON_ONLY),
        "platform_pdlc_list_changes": ("read", False, False, A_PERSON_ONLY),
        "platform_pdlc_home": ("read", False, False, A_PERSON_ONLY),
        "platform_sync_composio_connections": ("write", False, True, PLATFORM_ADMIN),
    }
    for name, (perm, confirm, admin_only, excluded_cls) in expected.items():
        defn = reg._actions.get(name)
        assert defn is not None, f"missing action {name}"
        assert defn.permission_level == perm
        assert defn.requires_confirmation is confirm
        assert defn.admin_only is admin_only
        assert EXCLUDED.get(name) == excluded_cls
        assert name in PLATFORM_HANDLERS
        assert name in DRIVER_AWARE_ACTIONS
        assert name in chatbot_auto._PLATFORM_KEYWORDS
        assert name in (ALLOWED_IN_A_ROOM if perm == "read" else KEPT_FOR_LATER_RUNS)

    assert "platform_pdlc_start_change" in OWNER_ONLY_ACTIONS
    assert "platform_pdlc_start_change" in VERBS
    assert "platform_pdlc_start_change" in ASKS_EVEN_UNDER_FULL_AUTONOMY

    hints = SmartIntentClassifier()._pr_review_tool_hints("show my pdlc apps and change timeline")
    assert "platform_pdlc_list_apps" in hints
    assert "platform_pdlc_start_change" in hints
    assert "platform_sync_composio_connections" in hints


@pytest.mark.asyncio
async def test_us101_concierge_handlers_fail_closed_and_composio_sync_read_only(monkeypatch):
    with SessionLocal() as db:
        ws, users = _seed_ws_and_users(db)
        other_ws, _ = _seed_ws_and_users(db)
        app = PdlcApp(
            workspace_id=ws.id, name="Acme Factory Sim", repository="acme/factory-sim",
            folder=".", default_branch="main", level=PDLC_LEVEL_CHECKABLE,
            image_repository="ghcr.io/acme/factory-sim",
        )
        db.add(app)
        db.flush()
        seed_default_environments_for_app(db, ws.id, app)
        db.commit()

        # Fail closed when actor_id is missing on non-anonymous editions
        non_anon = SimpleNamespace(**{**editions.current().__dict__, "anonymous_operator": False})
        monkeypatch.setattr(editions, "current", lambda: non_anon)
        anon_refused = await PDLC_CONCIERGE_HANDLERS["platform_pdlc_list_apps"](db, ws.id, {})
        assert anon_refused["success"] is False and anon_refused["error_code"] == "not_allowed"

        # list_apps + get_app with human_checks
        list_res = await PDLC_CONCIERGE_HANDLERS["platform_pdlc_list_apps"](
            db, ws.id, {"_driving_user_id": users["viewer"].id},
        )
        assert list_res["success"] is True and list_res["total"] == 1
        assert [e["env_name"] for e in list_res["items"][0]["environments"]] == ["dev", "stg", "prod"]

        get_res = await PDLC_CONCIERGE_HANDLERS["platform_pdlc_get_app"](
            db, ws.id, {"app_id": str(app.id), "_driving_user_id": users["viewer"].id},
        )
        assert get_res["success"] is True
        assert any(c["code"] == "gitops_bridge_missing" for c in get_res["human_checks"])

        cross = await PDLC_CONCIERGE_HANDLERS["platform_pdlc_get_app"](
            db, other_ws.id, {"app_id": str(app.id), "_driving_user_id": users["viewer"].id},
        )
        assert cross["success"] is False

        # compile_spec: refuses unlocked card and preserves PRD-306 erasure boundary
        unlocked = {**_locked_grill_me_card(), "locked": False}
        assert (await PDLC_CONCIERGE_HANDLERS["platform_pdlc_compile_spec"](
            db, ws.id, {"card": unlocked, "_driving_user_id": users["owner"].id},
        ))["success"] is False

        from services.pdlc.living_spec import WorkspaceWorkerUnavailableError, living_spec_extra, render_living_spec

        captured_spec = {}

        def _fake_register(db_arg, ws_arg, spec_arg, path_arg, **kwargs):
            captured_spec["inline_markdown"] = kwargs.get("inline_markdown") or render_living_spec(spec_arg)
            captured_spec["extra"] = living_spec_extra(spec_arg)
            return str(uuid4())

        with (
            patch(
                "modules.tools.discovery.handlers_pdlc_concierge.write_living_spec_file",
                side_effect=WorkspaceWorkerUnavailableError("offline"),
            ),
            patch(
                "modules.tools.discovery.handlers_pdlc_concierge.register_living_spec_deliverable",
                side_effect=_fake_register,
            ),
        ):
            compiled = await PDLC_CONCIERGE_HANDLERS["platform_pdlc_compile_spec"](
                db, ws.id, {"card": _locked_grill_me_card(), "app_id": str(app.id), "_driving_user_id": users["owner"].id},
            )
        assert compiled["success"] is True and compiled["ceremony_tier"] == "L2"
        assert "PII note: email ops@acme.test" not in captured_spec["inline_markdown"]
        assert "user:99" not in json.dumps(captured_spec["extra"])

        # platform_sync_composio_connections: blocks non-admin, insert-only read_only, audited
        denied = await PDLC_CONCIERGE_HANDLERS["platform_sync_composio_connections"](
            db, ws.id, {"_driving_user_id": users["viewer"].id},
        )
        assert denied["success"] is False and denied["error_code"] == "not_allowed"

        entity = ComposioEntity(workspace_id=ws.id, composio_entity_id=f"ws_{ws.id}")
        db.add(entity)
        db.flush()
        existing_gmail = ComposioConnection(
            entity_id=entity.id, app_name="GMAIL", alias="default",
            scope_tier=SCOPE_TIER_READ_ONLY, status="active", connection_id="acct_gmail_1", is_default=True,
        )
        db.add(existing_gmail)
        db.commit()

        fake_client = MagicMock()
        fake_client.composio.connected_accounts.list.return_value = {
            "items": [
                {"id": "acct_gmail_1", "status": "ACTIVE", "toolkit": {"slug": "gmail"}, "user_id": entity.composio_entity_id},
                {"id": "acct_slack_2", "status": "ACTIVE", "toolkit": {"slug": "slack"}, "user_id": entity.composio_entity_id},
            ],
            "next_cursor": None,
        }
        with (
            patch("core.composio.client.composio_available", return_value=True),
            patch("api.composio.get_composio_client", return_value=fake_client),
        ):
            sync_res = await PDLC_CONCIERGE_HANDLERS["platform_sync_composio_connections"](
                db, ws.id, {"_driving_user_id": users["owner"].id},
            )
        assert sync_res["success"] is True
        assert sync_res["synced"][0]["app_name"] == "SLACK"
        assert sync_res["synced"][0]["scope_tier"] == SCOPE_TIER_READ_ONLY
        db.refresh(existing_gmail)
        assert existing_gmail.scope_tier == SCOPE_TIER_READ_ONLY

        audit = db.query(AuditLog).filter(
            AuditLog.workspace_id == ws.id, AuditLog.action == "composio.connections.synced",
        ).first()
        assert audit is not None and audit.details["synced_count"] == 1


@pytest.mark.asyncio
async def test_us101_start_change_validation_and_list_changes():
    with SessionLocal() as db:
        ws, users = _seed_ws_and_users(db)
        app = PdlcApp(workspace_id=ws.id, name="Concierge App", repository="acme/concierge", folder=".", level=PDLC_LEVEL_CHECKABLE)
        db.add(app)
        db.flush()
        seed_default_environments_for_app(db, ws.id, app)
        ticket = BoardTask(workspace_id=ws.id, title="Add shipment webhook email", status="inbox")
        db.add(ticket)
        wf_def = WorkflowDefinition(workspace_id=ws.id, name="take-ticket-to-merge", title="Take a ticket to merge", latest_version=1)
        db.add(wf_def)
        db.flush()
        db.add(WorkflowVersion(definition_id=wf_def.id, version=1, source="name: take-ticket-to-merge\nsteps: []\n", digest="d" * 64))
        fake_run = WorkflowRun(
            workspace_id=ws.id, definition_id=wf_def.id, version=1,
            title="Add shipment webhook email", about="Ticket run", state="running",
            facts={"repo": "acme/concierge", "pull": 11}, started_by=users["owner"].id,
        )
        db.add(fake_run)
        db.commit()

        # Invalid spec_deliverable_id / blueprint_id rejected
        bad_spec = await PDLC_CONCIERGE_HANDLERS["platform_pdlc_start_change"](
            db, ws.id, {
                "app_id": str(app.id), "ticket_id": ticket.id,
                "spec_deliverable_id": "not-a-uuid", "_driving_user_id": users["owner"].id,
            },
        )
        assert bad_spec["success"] is False

        spec_id = str(uuid4())
        from sqlalchemy import inspect as sa_inspect
        from services.deliverable_service import DeliverableService
        if db.bind is not None and sa_inspect(db.bind).has_table("deliverables"):
            missing_spec = await PDLC_CONCIERGE_HANDLERS["platform_pdlc_start_change"](
                db, ws.id, {
                    "app_id": str(app.id), "ticket_id": ticket.id,
                    "spec_deliverable_id": spec_id, "_driving_user_id": users["owner"].id,
                },
            )
            assert missing_spec["success"] is False
            made = DeliverableService(db, ws.id).register(
                file_path="pdlc/specs/spec_concierge_v1.md",
                title="Living Spec: Concierge Test",
                source_type="living_spec",
                source_id="spec_concierge",
                artifact_type="living_spec",
                file_type="md",
                storage_type="inline",
                file_size_bytes=32,
                created_by_user_id=users["owner"].id,
            )
            assert made.get("success") is True
            spec_id = str(made.get("deliverable_id") or made.get("id"))
            db.commit()

        with patch("modules.tools.discovery.handlers_pdlc_concierge.start_ticket_to_merge_run", return_value=fake_run):
            started = await PDLC_CONCIERGE_HANDLERS["platform_pdlc_start_change"](
                db, ws.id, {
                    "app_id": str(app.id), "ticket_id": ticket.id,
                    "spec_deliverable_id": spec_id, "blueprint_id": str(uuid4()),
                    "title": "Add shipment webhook email", "_driving_user_id": users["owner"].id,
                },
            )
        assert started["success"] is True
        assert started["frontend_data"]["change_timeline"]["schema_version"] == CHANGE_TIMELINE_PART

        listed = await PDLC_CONCIERGE_HANDLERS["platform_pdlc_list_changes"](
            db, ws.id, {"limit": 10, "_driving_user_id": users["viewer"].id},
        )
        assert listed["success"] is True and listed["total"] >= 1
        entry = next(i for i in listed["items"] if i["run_id"] == str(fake_run.id))
        assert entry["pr_number"] == 11 and set(entry["env_badges"].keys()) == {"dev", "stg", "prod"}


def test_us101_multi_goal_prerequisites_all_four_goals():
    assert normalize_goal("publish_site") == GOAL_PUBLISH_SITE
    assert normalize_goal("add_feature") == GOAL_ADD_FEATURE
    assert normalize_goal("connect_automation") == GOAL_CONNECT_AUTOMATION
    assert normalize_goal("deploy_service") == GOAL_DEPLOY_SERVICE

    with SessionLocal() as db:
        ws, _ = _seed_ws_and_users(db)
        db.add(UserApiKey(workspace_id=ws.id, provider="openrouter", encrypted_key="enc_test", is_active=True))
        entity = ComposioEntity(workspace_id=ws.id, composio_entity_id=f"ws_{ws.id}")
        db.add(entity)
        db.flush()
        db.add(ComposioConnection(
            entity_id=entity.id, app_name="GITHUB", alias="default",
            scope_tier=SCOPE_TIER_READ_ONLY, status="active", connection_id="gh_1", is_default=True,
        ))
        db.add(ComposioConnection(
            entity_id=entity.id, app_name="GMAIL", alias="default",
            scope_tier=SCOPE_TIER_READ_ONLY, status="active", connection_id="gm_1", is_default=True,
        ))
        db.commit()

        af = check_goal_prerequisites(db, ws.id, GOAL_ADD_FEATURE)
        assert af["ready"] is False and af["next_step"] == "pdlc_app"

        ca = check_goal_prerequisites(db, ws.id, GOAL_CONNECT_AUTOMATION, target_app="GMAIL", requires_write=True)
        assert ca["ready"] is False and ca["next_card"]["scope_tier"] == SCOPE_TIER_WRITE_APPROVED
        assert ca["next_card"]["forceReauth"] is True

        sh = check_goal_prerequisites(db, ws.id, GOAL_CONNECT_AUTOMATION, target_app="SHOPIFY", requires_write=True)
        assert sh["next_card"]["setup_card_hint"] == "shopify_pcd_guide"

        app = PdlcApp(workspace_id=ws.id, name="Svc", repository="acme/svc", folder=".", image_repository="ghcr.io/acme/svc")
        db.add(app)
        db.flush()
        envs = seed_default_environments_for_app(db, ws.id, app)
        for e in envs:
            e.bridge_config = {"gitops_repository": "acme/gitops", "secret_sync": SECRET_SYNC_EXTERNAL_SECRETS}
        db.commit()
        assert check_goal_prerequisites(db, ws.id, GOAL_DEPLOY_SERVICE)["ready"] is True


def test_us101_shopify_custom_app_connect_human_auth_and_encryption():
    with SessionLocal() as db:
        ws, users = _seed_ws_and_users(db)
        ws_id = ws.id
        owner = _user_snap(users["owner"])
        viewer = _user_snap(users["viewer"])
        db.commit()

    # Non-admin viewer rejected (403)
    c_viewer = _make_client(ws_id, viewer)
    r_deny = c_viewer.post(
        "/api/shopify/custom-app-connect",
        json={"shop_domain": "acme-shop.myshopify.com", "access_token": "shpat_test_token_123456"},
    )
    assert r_deny.status_code == 403

    # Invalid domain or extra workspace_id rejected (400 / 422)
    c_owner = _make_client(ws_id, owner)
    assert c_owner.post(
        "/api/shopify/custom-app-connect",
        json={"shop_domain": "evil.example.com", "access_token": "shpat_test_token_123456"},
    ).status_code == 400
    assert c_owner.post(
        "/api/shopify/custom-app-connect",
        json={"shop_domain": "acme-shop.myshopify.com", "access_token": "shpat_test_token_123456", "workspace_id": str(uuid4())},
    ).status_code == 422

    # Happy path stores encrypted token in caller's workspace & emits audit event
    r_ok = c_owner.post(
        "/api/shopify/custom-app-connect",
        json={"shop_domain": "Acme-Shop.myshopify.com", "access_token": "shpat_test_token_123456"},
    )
    assert r_ok.status_code == 200, r_ok.text
    body_ok = r_ok.json()
    assert body_ok["status"] == "credentials_saved"
    assert body_ok["shop_domain"] == "acme-shop.myshopify.com"
    assert isinstance(body_ok["site_linked"], bool)

    with SessionLocal() as db:
        ws_row = db.query(Workspace).filter(Workspace.id == ws_id).one()
        assert ws_row.settings["shopify_domain"] == "acme-shop.myshopify.com"
        cipher = ws_row.settings["shopify_access_token"]
        assert cipher != "shpat_test_token_123456"
        assert get_encryption_service().decrypt(cipher) == "shpat_test_token_123456"
        audit = db.query(AuditLog).filter(
            AuditLog.workspace_id == ws_id, AuditLog.action == "shopify.custom_app.connected",
        ).first()
        assert audit is not None and audit.details["shop_domain"] == "acme-shop.myshopify.com"
        assert "shpat_test_token_123456" not in json.dumps(audit.details)


def test_us104_change_timeline_route_readonly_case_insensitive_and_url_guard():
    # Protocol-relative URLs blocked by change_timeline_card
    sanitized = sanitize_change_timeline({
        "run_id": "run-1",
        "title": "Test",
        "stages": [{"key": "spec", "label": "Spec", "status": "completed", "href": "//evil.example/x"}],
    })
    assert sanitized is not None and "href" not in sanitized["stages"][0]

    with SessionLocal() as db:
        ws, users = _seed_ws_and_users(db)
        other_ws, other_users = _seed_ws_and_users(db)
        app = PdlcApp(
            workspace_id=ws.id, name="Acme Factory", repository="Acme/Factory", folder=".",
            level=PDLC_LEVEL_RELEASABLE, image_repository="ghcr.io/acme/factory",
        )
        db.add(app)
        db.flush()
        envs = {e.env_name: e for e in seed_default_environments_for_app(db, ws.id, app)}
        wf_def = WorkflowDefinition(workspace_id=ws.id, name="take-ticket-to-merge", title="Take a ticket to merge", latest_version=1)
        db.add(wf_def)
        db.flush()
        db.add(WorkflowVersion(definition_id=wf_def.id, version=1, source="name: take-ticket-to-merge\nsteps: []\n", digest="c" * 64))
        run = WorkflowRun(
            workspace_id=ws.id, definition_id=wf_def.id, version=1,
            title="Notify ops by email when factory receives a shipment", about="Shipment notifier", state="running",
            facts={"repo": "acme/factory", "pull": 7, "spec_deliverable_id": "spec_t7_gm_a1b2c3d4", "ceremony_tier": "L2"},
            started_by=users["owner"].id,
        )
        db.add(run)
        db.flush()
        db.add(PdlcEnvironmentPromotion(
            workspace_id=ws.id, app_id=app.id, environment_id=envs["dev"].id,
            source_run_id=run.id, image_digest=DIGEST_OK, commit_sha=COMMIT_OK,
            status=PROMOTION_STATUS_LIVE, health_summary={"summary": "1/1 ready · emails suppressed"},
        ))
        db.add(PdlcEnvironmentPromotion(
            workspace_id=ws.id, app_id=app.id, environment_id=envs["stg"].id,
            source_run_id=run.id, image_digest=DIGEST_OK, commit_sha=COMMIT_OK,
            status=PROMOTION_STATUS_LIVE, health_summary={"summary": "1/1 ready · [STG] audit passed"},
        ))
        db.add(ApprovalGrant(
            workspace_id=ws.id, subject_type=MODEL_SUBJECT_PROMO, subject_id=str(run.id),
            status=GrantStatus.PENDING.value, expires_at=datetime.now(timezone.utc) + timedelta(hours=2),
        ))
        db.add(PdlcCompoundLearning(
            workspace_id=ws.id, app_id=app.id, source_run_id=run.id,
            fingerprint="a" * 64, kind="invariant", title="Enforce sandbox mode in dev",
            statement="Always set EMAIL_MODE=sandbox in dev namespaces.",
            target_artifact="AGENTS.md", provenance={}, evidence_summary="Verified in dev",
            confidence=0.95, severity="major", stage_b1_decision="ACCEPT",
            decision="ACCEPT", reason_code="accepted", explanation="Clean invariant",
        ))
        ws_id, run_id, viewer = ws.id, run.id, _user_snap(users["viewer"])
        other_ws_id, other_owner = other_ws.id, _user_snap(other_users["owner"])
        db.commit()

    client = _make_client(ws_id, viewer)
    resp = client.get(f"/api/v1/pdlc/changes/{run_id}/timeline")
    assert resp.status_code == 200, resp.text
    tl = resp.json()
    assert tl["schema_version"] == CHANGE_TIMELINE_PART
    assert tl["app_name"] == "Acme Factory"  # matched case-insensitively on repo
    assert tl["overall_status"] == "awaiting_prod_approval"
    by_key = {s["key"]: s for s in tl["stages"]}
    assert by_key["dev"]["status"] == "completed" and by_key["stg"]["status"] == "completed"
    assert by_key["prod_approval"]["status"] == "action_required" and by_key["learnings"]["count"] == 1
    assert by_key["prod_approval"]["label"] == "Approve for production"  # no automation goes with it

    assert _make_client(other_ws_id, other_owner).get(f"/api/v1/pdlc/changes/{run_id}/timeline").status_code == 404

    tracker = SimpleNamespace(outcomes=[(
        "platform_pdlc_start_change", {},
        {"success": True, "run_id": str(run_id), "frontend_data": {"change_timeline": tl}},
    )])
    tl_parts = [p for p in turn_parts(SimpleNamespace(content="Started."), tracker) if p.get("type") == CHANGE_TIMELINE_PART]
    assert len(tl_parts) == 1 and tl_parts[0]["run_id"] == str(run_id)
