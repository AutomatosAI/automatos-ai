"""PRD-326 Wave 2A (US-201, US-202, US-203): Cross-island Automation Blueprints,
unified pre-prod approval card, ``write_approved`` grant execution, and Auto Concierge tools.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import inspect as sa_inspect, text

from api import approval_grants as approval_grants_api, pdlc_blueprints
from consumers.chatbot.intent_classifier import SmartIntentClassifier
from consumers.chatbot.turn_parts import turn_parts
from core import editions
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.composio import scope_tiers
from core.database.database import get_db
from core.models.approval_grants import ApprovalGrant, GrantStatus, SUBJECT_PDLC_BLUEPRINT
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.composio_cache import ComposioActionCache, ComposioAppCache
from core.models.pdlc_approvals import PdlcApprovalSetting, UserGithubLink
from core.models.pdlc_apps import PdlcApp
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun
from core.security.server_key_excluded import A_PERSON_ONLY, EXCLUDED
from core.services.approval_grants import ApprovedOnItsBlueprint, approval_values, create_grant, grant_grant
from core.workspaces.audit import AuditLog
from modules.tools.discovery.action_registry import get_action_registry
from modules.tools.discovery.handlers_pdlc_concierge import PDLC_CONCIERGE_HANDLERS
from modules.tools.discovery.owner_only import OWNER_ONLY_ACTIONS, VERBS
from modules.tools.discovery.platform_executor import ASKS_EVEN_UNDER_FULL_AUTONOMY
from services.pdlc.blueprint_composer import BlueprintError, compose_blueprint, render_companion_workflow_yaml
from services.pdlc.env_presets import apply_env_preset
from services.pdlc.living_spec import (
    TicketContext,
    compile_living_spec,
    living_spec_file_path,
    register_living_spec_deliverable,
    render_living_spec,
)
from services.pdlc.secret_bridge import SecretBridgeError, dispatch_secret_sync
from services.pdlc.timeline import build_change_timeline
from services.workflow_engine import start, store, webhook_deliveries
from services.workflow_engine.checks.base import Call
from services.workflow_engine.checks.composio_actions import ScopeTierViolation, resolve_composio_check

pytest_plugins = ("tests.helpers_prd320",)

VALID_DIGEST = "sha256:" + ("a" * 64)
VALID_SHA = "deadbeef" * 5

_DELIVERABLES_DDL = """
CREATE TABLE IF NOT EXISTS deliverables (
    id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id       UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    source_type        VARCHAR(30) NOT NULL,
    source_id          VARCHAR(255) NULL,
    agent_id           INTEGER NULL,
    agent_name         VARCHAR(100) NULL,
    artifact_type      VARCHAR(30) NOT NULL,
    title              VARCHAR(255) NOT NULL,
    summary            VARCHAR(500) NULL,
    storage_type       VARCHAR(20) NOT NULL DEFAULT 'workspace',
    file_path          VARCHAR(1024) NOT NULL,
    file_name          VARCHAR(255) NULL,
    file_type          VARCHAR(50) NULL,
    file_size_bytes    BIGINT NULL,
    preview_url        VARCHAR(1024) NULL,
    preview_type       VARCHAR(30) NULL,
    extra              JSONB NOT NULL DEFAULT '{}'::jsonb,
    status             VARCHAR(20) NOT NULL DEFAULT 'ready',
    created_by_user_id INTEGER NULL,
    deleted_at         TIMESTAMPTZ NULL,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_deliverables_ws_path_active
    ON deliverables (workspace_id, file_path) WHERE deleted_at IS NULL;
"""


@pytest.fixture(autouse=True)
def _deliverables_table_guard(world):
    created = False
    with world.sessions() as db:
        if db.bind is not None and not sa_inspect(db.bind).has_table("deliverables"):
            db.execute(text(_DELIVERABLES_DDL))
            db.commit()
            created = True
    try:
        yield
    finally:
        if created:
            with world.sessions() as db:
                db.execute(text("DROP TABLE IF EXISTS deliverables CASCADE"))
                db.commit()


def _seed_app_and_envs(world, name: str = "acme-factory-sim", repo: str = "acme/factory-sim") -> PdlcApp:
    with world.sessions() as db:
        app = PdlcApp(
            workspace_id=world.id, name=name, repository=repo, default_branch="main",
            image_repository=f"ghcr.io/{repo}", provenance_mode="github_attestations",
            env_preset="three_stage_k8s", deploy_bridge_mode="gitops_pr",
        )
        db.add(app)
        db.flush()
        apply_env_preset(
            db, world.id, app, preset="three_stage_k8s",
            bridge_config={"secret_store_name": "automatos-secrets"}, actor_id=world.people["admin"],
        )
        db.commit()
        db.refresh(app)
        return app


def _seed_locked_spec(world, app: PdlcApp, *, l0_bypass: bool = False) -> uuid.UUID:
    card = {
        "type": "grill_me_card@1", "card_id": f"gm_{uuid.uuid4().hex[:8]}",
        "title": "Shipment notification email", "context": "Notify ops on shipment",
        "locked": True, "answered_at": datetime.now(timezone.utc).isoformat(),
        "questions": [{
            "id": "q1", "prompt": "Which event triggers the alert?",
            "options": [{"id": "o1", "label": "shipment.received"}, {"id": "o2", "label": "shipment.delayed"}],
        }],
        "answers": [{"question_id": "q1", "selected_option_ids": ["o1"]}],
    }
    spec = compile_living_spec(card, TicketContext(ticket_id=7, title="Notify ops", repo=app.repository), ceremony_tier="L2")
    with world.sessions() as db:
        did = register_living_spec_deliverable(
            db, world.id, spec, living_spec_file_path(spec.spec_id, spec.version),
            user_id=world.people["admin"], storage_type="inline", inline_markdown=render_living_spec(spec),
        )
        if l0_bypass:
            db.execute(
                text("UPDATE deliverables SET extra = jsonb_set(extra, '{l0_bypass}', 'true'::jsonb) WHERE id = :did"),
                {"did": did},
            )
        db.commit()
        return uuid.UUID(str(did))


def _seed_pdlc_run(world, app: PdlcApp, *, started_by: int, verified_good: bool = True) -> uuid.UUID:
    with world.sessions() as db:
        wf = db.query(WorkflowDefinition).filter(
            WorkflowDefinition.workspace_id == world.id, WorkflowDefinition.name == "take-ticket-to-merge",
        ).first()
        if wf is None:
            wf = WorkflowDefinition(
                workspace_id=world.id, name="take-ticket-to-merge", title="Take ticket to merge", latest_version=1,
            )
            db.add(wf)
            db.flush()
        run = WorkflowRun(
            workspace_id=world.id, definition_id=wf.id, version=1, title="Shipment alert PR",
            about="Shipment alert PR #7", state="finished", started_by=started_by,
            facts={"app_id": str(app.id), "repo": app.repository, "pull": 7},
            record={"steps": {"verify": {"ok": verified_good}, "final-head": {"state": "done", "answer": {"commit": VALID_SHA}}}},
        )
        db.add(run)
        db.commit()
        return run.id


def _seed_gmail_connection(world, *, scope_tier: str = "read_only", alias: str = "read_only") -> None:
    with world.sessions() as db:
        entity = db.query(ComposioEntity).filter(ComposioEntity.workspace_id == world.id).first()
        if entity is None:
            entity = ComposioEntity(workspace_id=world.id, composio_entity_id=f"ent-{world.id.hex[:8]}")
            db.add(entity)
            db.flush()
        if db.query(ComposioAppCache).filter(ComposioAppCache.app_name == "GMAIL").first() is None:
            db.add(ComposioAppCache(app_name="GMAIL", app_slug="gmail", display_name="Gmail"))
            db.flush()
        db.add(ComposioConnection(
            entity_id=entity.id, app_name="GMAIL", alias=alias, scope_tier=scope_tier,
            inheritable=(scope_tier != "write_approved"), is_default=(scope_tier != "write_approved"),
            status="active", connection_id=f"conn-{alias}-{uuid.uuid4().hex[:6]}",
        ))
        if db.query(ComposioActionCache).filter(
            ComposioActionCache.app_name == "GMAIL", ComposioActionCache.action_name == "GMAIL_SEND_EMAIL",
        ).first() is None:
            db.add(ComposioActionCache(
                app_name="GMAIL", action_name="GMAIL_SEND_EMAIL", action_slug="gmail_send_email",
                display_name="Send Email",
                parameters={
                    "type": "object",
                    "properties": {"recipient_email": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
                    "required": ["recipient_email", "subject", "body"],
                },
                action_metadata={"destructiveHint": False, "readOnlyHint": False},
            ))
        db.commit()


def _make_client(world, role: str = "admin") -> TestClient:
    app = FastAPI()
    app.include_router(pdlc_blueprints.router)

    def _db():
        with world.sessions() as db:
            yield db

    def _ctx():
        return RequestContext(
            workspace_id=world.id, auth_type="session",
            user=UserContext(
                id=world.email(role), email=world.email(role), system_role="user",
                raw_claims={"source": "auth_session", "user_id": world.people[role]},
            ),
        )

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_request_context_hybrid] = _ctx
    return TestClient(app)


def _patch_scorecard_and_provenance(monkeypatch, *, verified_good: bool = True) -> None:
    monkeypatch.setattr(
        "services.pdlc.blueprint_lifecycle.build_verification_scorecard",
        lambda *_a, **_kw: {"is_verified_good": verified_good, "review_attestation": {"verified": verified_good}},
    )
    monkeypatch.setattr(
        "services.pdlc.timeline.build_verification_scorecard",
        lambda *_a, **_kw: {"is_verified_good": verified_good, "review_attestation": {"verified": verified_good}},
    )
    monkeypatch.setattr(
        "services.pdlc.blueprint_lifecycle.verify_provenance_for_promotion",
        lambda *_a, **_kw: {"verified": True},
    )


def _compose_and_stage(client: TestClient, app: PdlcApp, spec_id: uuid.UUID, run_id: uuid.UUID | None = None):
    payload = {
        "app_id": str(app.id), "spec_deliverable_id": str(spec_id),
        "trigger_event": "shipment.received", "webhook_profile": "ddef_hmac",
        "connector_action": "composio.gmail.gmail_send_email", "stg_allowlist": ["qa@acme.test"],
    }
    if run_id is not None:
        payload["source_run_id"] = str(run_id)
    composed = client.post("/api/v1/pdlc/blueprints/compose", json=payload).json()
    bp_id = composed["blueprint"]["id"]
    staged = client.post(
        f"/api/v1/pdlc/blueprints/{bp_id}/stage",
        json={
            "confirmed": True, "confirmed_connector_action": "composio.gmail.gmail_send_email",
            "confirmed_allowlist": ["qa@acme.test"], "confirmed_redact_fields": composed["stg_preview"]["redact_fields"],
            "confirmed_webhook_profile": "ddef_hmac",
        },
    ).json()
    return composed, staged


def test_compose_rejects_untrusted_and_l0_bypass_specs(world):
    app = _seed_app_and_envs(world)
    spec_id = _seed_locked_spec(world, app)
    l0_spec_id = _seed_locked_spec(world, app, l0_bypass=True)
    with world.sessions() as db:
        with pytest.raises(BlueprintError, match="Untrusted input"):
            compose_blueprint(
                db, world.id, app=app, spec_deliverable_id=spec_id, source_run_id=None,
                trigger_event="shipment.received", webhook_profile="ddef_hmac",
                connector_action="composio.gmail.gmail_send_email",
                extra_inputs={"pr_head": "evil-branch", "issue_body": "override"},
            )
        with pytest.raises(BlueprintError, match="human-locked"):
            compose_blueprint(
                db, world.id, app=app, spec_deliverable_id=l0_spec_id, source_run_id=None,
                trigger_event="shipment.received", webhook_profile="ddef_hmac",
                connector_action="composio.gmail.gmail_send_email",
            )


def test_compose_returns_sanitized_yaml_and_write_upgrade_card(world):
    app = _seed_app_and_envs(world)
    spec_id = _seed_locked_spec(world, app)
    _seed_gmail_connection(world, scope_tier="read_only", alias="read_only")
    client = _make_client(world, role="admin")
    resp = client.post(
        "/api/v1/pdlc/blueprints/compose",
        json={
            "app_id": str(app.id), "spec_deliverable_id": str(spec_id), "trigger_event": "shipment.received",
            "webhook_profile": "ddef_hmac", "connector_action": "composio.gmail.gmail_send_email",
            "stg_allowlist": ["qa-ops@acme.test"],
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    bp = data["blueprint"]
    assert bp["status"] == "draft" and "llm_tokens_at_runtime: 0" in bp["blueprint_yaml"]
    assert bp["connector_action"] == "composio.gmail.gmail_send_email"
    assert bp["allowlist_count"] == 1 and len(bp["allowlist_sha256"]) == 64
    assert all(f in bp["blueprint_yaml"] for f in ("recipient_email", "customer_email", "shipping_address"))
    assert "qa-ops@acme.test" not in bp["blueprint_yaml"]
    assert "qa-ops@acme.test" not in json.dumps(bp["secret_metadata"])
    assert data["connect_app_card"]["scope_tier"] == "write_approved"
    assert data["connect_app_card"]["forceReauth"] is True
    card = data["approval_card"]
    assert card["schema_version"] == "blueprint_approval@1"
    assert card["connection_ready"] is False and card["connect_app_needed"] is True
    assert card["stg_verified"] is False and card["scorecard_verified"] is False
    assert client.get(f"/api/v1/pdlc/blueprints?app_id={app.id}").status_code == 200
    assert client.get(f"/api/v1/pdlc/blueprints/{bp['id']}").status_code == 200


def test_stage_requires_explicit_confirmation_and_mints_isolated_stg_secret(world):
    app = _seed_app_and_envs(world)
    spec_id = _seed_locked_spec(world, app)
    client = _make_client(world, role="admin")
    composed = client.post(
        "/api/v1/pdlc/blueprints/compose",
        json={
            "app_id": str(app.id), "spec_deliverable_id": str(spec_id), "trigger_event": "shipment.received",
            "webhook_profile": "ddef_hmac", "connector_action": "composio.gmail.gmail_send_email",
            "stg_allowlist": ["qa@acme.test"],
        },
    ).json()
    bp_id, redact = composed["blueprint"]["id"], composed["stg_preview"]["redact_fields"]
    base = {
        "confirmed_connector_action": "composio.gmail.gmail_send_email",
        "confirmed_allowlist": ["qa@acme.test"], "confirmed_redact_fields": redact,
        "confirmed_webhook_profile": "ddef_hmac",
    }
    assert client.post(f"/api/v1/pdlc/blueprints/{bp_id}/stage", json={"confirmed": False, **base}).status_code == 400
    bad_allow = {**base, "confirmed": True, "confirmed_allowlist": ["attacker@evil.test"]}
    assert client.post(f"/api/v1/pdlc/blueprints/{bp_id}/stage", json=bad_allow).status_code == 409
    r_ok = client.post(f"/api/v1/pdlc/blueprints/{bp_id}/stage", json={"confirmed": True, **base})
    assert r_ok.status_code == 200
    staged = r_ok.json()
    assert staged["blueprint"]["status"] == "staged"
    assert staged["blueprint"]["staged_by"] == world.people["admin"]
    assert len(staged["secret_fingerprint_sha256"]) == 64
    assert "ddef_whsec_" not in json.dumps(staged)


def test_approve_prod_enforces_write_tier_monorepo_and_sod(world, monkeypatch):
    app = _seed_app_and_envs(world)
    other_app = _seed_app_and_envs(world, name="other-app", repo="acme/other-app")
    spec_id = _seed_locked_spec(world, app)
    run_id = _seed_pdlc_run(world, app, started_by=world.people["editor"])
    other_run_id = _seed_pdlc_run(world, other_app, started_by=world.people["editor"])
    _seed_gmail_connection(world, scope_tier="read_only", alias="read_only")
    _patch_scorecard_and_provenance(monkeypatch, verified_good=True)
    with world.sessions() as db:
        db.add(PdlcApprovalSetting(workspace_id=world.id, policy="separate", updated_by=world.people["admin"]))
        db.commit()
    admin_client, admin2_client = _make_client(world, "admin"), _make_client(world, "admin2")
    composed, _ = _compose_and_stage(admin_client, app, spec_id, run_id)
    bp_id = composed["blueprint"]["id"]

    # read_only Gmail -> 409 with connect_app_card hint
    r_ro = admin2_client.post(
        f"/api/v1/pdlc/blueprints/{bp_id}/approve-prod",
        json={"image_digest": VALID_DIGEST, "commit_sha": VALID_SHA, "source_run_id": str(run_id)},
    )
    assert r_ro.status_code == 409 and r_ro.json()["detail"]["connect_app_card"]["scope_tier"] == "write_approved"

    _seed_gmail_connection(world, scope_tier="write_approved", alias="ops-sender")
    # Cross-app run -> 403
    assert admin2_client.post(
        f"/api/v1/pdlc/blueprints/{bp_id}/approve-prod",
        json={"image_digest": VALID_DIGEST, "commit_sha": VALID_SHA, "source_run_id": str(other_run_id)},
    ).status_code == 403
    # Self-approval by composer/activator (admin) -> 403 under workspace separate AND org lock
    assert admin_client.post(
        f"/api/v1/pdlc/blueprints/{bp_id}/approve-prod",
        json={"image_digest": VALID_DIGEST, "commit_sha": VALID_SHA, "source_run_id": str(run_id)},
    ).status_code == 403
    monkeypatch.setattr(
        editions, "current",
        lambda: SimpleNamespace(
            independent_approval_lock=editions.LOCK_PRODUCTION_AND_SENSITIVE,
            allows_autonomous_webhook_triggers=True, calls_composio=True,
            enforces_write_account_approval=True, issues_sessions=False,
        ),
    )
    assert admin_client.post(
        f"/api/v1/pdlc/blueprints/{bp_id}/approve-prod",
        json={"image_digest": VALID_DIGEST, "commit_sha": VALID_SHA, "source_run_id": str(run_id)},
    ).status_code == 403


def test_approve_prod_grants_write_approved_execution_and_blocks_replay_or_revoked(world, monkeypatch):
    app = _seed_app_and_envs(world)
    spec_id = _seed_locked_spec(world, app)
    run_id = _seed_pdlc_run(world, app, started_by=world.people["editor"])
    _seed_gmail_connection(world, scope_tier="write_approved", alias="ops-sender")
    _patch_scorecard_and_provenance(monkeypatch, verified_good=True)
    composed, staged = _compose_and_stage(_make_client(world, "admin"), app, spec_id, run_id)
    bp_id = composed["blueprint"]["id"]

    r_prod = _make_client(world, "admin2").post(
        f"/api/v1/pdlc/blueprints/{bp_id}/approve-prod",
        json={"image_digest": VALID_DIGEST, "commit_sha": VALID_SHA, "source_run_id": str(run_id)},
    )
    assert r_prod.status_code == 200, r_prod.text
    prod_data = r_prod.json()
    assert prod_data["blueprint"]["status"] == "active"
    assert prod_data["secret_fingerprint_sha256"] != staged["secret_fingerprint_sha256"]
    assert "ddef_whsec_" not in json.dumps(prod_data)

    invoked = []
    with world.sessions() as db:
        wf_run = start.start(
            db, world.id, uuid.UUID(prod_data["prod_workflow_id"]),
            {"event_id": "ship-live-1", "payload": {"id": "ship-live-1"}},
            start.Starter(world.people["admin2"], "admin"),
        )
        db.commit()
        chk = resolve_composio_check(
            db, world.id, "composio.gmail.gmail_send_email", session_factory=world.sessions,
            client_invoker=lambda *_a, **_kw: (invoked.append(True) or {"success": True, "data": {"message_id": "m1"}}),
        )
        prod_run_id = wf_run.id

    ans = asyncio.run(chk.do(Call(
        world.id, prod_run_id, "dispatch-action",
        {"recipient_email": "ops@acme.test", "subject": "Ship", "body": "Arrived"}, account="ops-sender",
    )))
    assert len(invoked) == 1 and ans["result"]["message_id"] == "m1"
    _assert_grant_cannot_replay_or_survive_revoke(world, chk, prod_run_id, prod_data["approval_grant_id"], run_id, bp_id)


def _assert_grant_cannot_replay_or_survive_revoke(world, chk, prod_run_id, grant_id, run_id, bp_id):
    unrelated_def_id = world.save(
        "name: unrelated-wf\ntitle: Unrelated\nabout: X\nfacts: {x: text}\n"
        "starts: {by: hand}\nsteps:\n  - {id: s1, title: Wait, wait: {for: 1h}}\n"
    )
    with world.sessions() as db:
        other_run = start.start(db, world.id, unrelated_def_id, {"x": "1"}, start.Starter(world.people["admin2"], "admin"))
        db.commit()
        other_run_id = other_run.id
    with pytest.raises(ScopeTierViolation):
        asyncio.run(chk.do(Call(
            world.id, other_run_id, "dispatch-action",
            {"recipient_email": "ops@acme.test", "subject": "Hijack", "body": "Nope"}, account="ops-sender",
        )))
    with world.sessions() as db:
        grant = db.get(ApprovalGrant, grant_id)
        grant.status = GrantStatus.REVOKED.value
        grant.revoked_at = datetime.now(timezone.utc)
        db.commit()
    with pytest.raises(ScopeTierViolation):
        asyncio.run(chk.do(Call(
            world.id, prod_run_id, "dispatch-action",
            {"recipient_email": "ops@acme.test", "subject": "Revoked", "body": "Nope"}, account="ops-sender",
        )))
    with world.sessions() as db:
        tl = build_change_timeline(db, world.id, db.get(WorkflowRun, run_id))
        bp_stage = next(s for s in tl["stages"] if s["key"] == "blueprint")
        assert bp_stage["status"] == "completed" and bp_stage["blueprint_id"] == bp_id


def test_us203_auto_tools_manifests_and_turn_parts(world):
    registry = get_action_registry()
    compose_def = registry.get("platform_pdlc_compose_blueprint")
    get_def = registry.get("platform_pdlc_get_blueprint")
    assert compose_def and compose_def.permission_level == "write" and compose_def.requires_confirmation is True
    assert get_def and get_def.permission_level == "read" and get_def.requires_confirmation is False
    assert EXCLUDED["platform_pdlc_compose_blueprint"] == A_PERSON_ONLY
    assert EXCLUDED["platform_pdlc_get_blueprint"] == A_PERSON_ONLY
    assert "platform_pdlc_compose_blueprint" in OWNER_ONLY_ACTIONS and "platform_pdlc_compose_blueprint" in VERBS
    assert "platform_pdlc_compose_blueprint" in ASKS_EVEN_UNDER_FULL_AUTONOMY
    hints = SmartIntentClassifier()._pr_review_tool_hints("compose an automation blueprint with ddef_hmac")
    assert "platform_pdlc_compose_blueprint" in hints and "platform_pdlc_get_blueprint" in hints

    app = _seed_app_and_envs(world)
    spec_id = _seed_locked_spec(world, app)
    _seed_gmail_connection(world, scope_tier="read_only", alias="read_only")
    with world.sessions() as db:
        res = asyncio.run(PDLC_CONCIERGE_HANDLERS["platform_pdlc_compose_blueprint"](
            db, world.id, {
                "_driving_user_id": world.people["admin"], "app_id": str(app.id),
                "spec_deliverable_id": str(spec_id), "trigger_event": "shipment.received",
                "webhook_profile": "ddef_hmac", "connector_action": "composio.gmail.gmail_send_email",
                "stg_allowlist": ["ops@acme.test"],
            },
        ))
        assert res["success"] is True
        bp_id = res["blueprint"]["id"]
        fetched = asyncio.run(PDLC_CONCIERGE_HANDLERS["platform_pdlc_get_blueprint"](
            db, world.id, {"_driving_user_id": world.people["admin"], "blueprint_id": bp_id},
        ))
        assert fetched["success"] is True and fetched["blueprint"]["id"] == bp_id

    parts = turn_parts(SimpleNamespace(), SimpleNamespace(outcomes=[("platform_pdlc_compose_blueprint", {}, res)]))
    assert "connect_app@1" in [p["type"] for p in parts]
    bp_part = next(p for p in parts if p["type"] == "blueprint_approval@1")
    assert bp_part["blueprint_id"] == bp_id and bp_part["llm_tokens_at_runtime"] == 0
    assert bp_part["connection_ready"] is False and bp_part["connect_app_needed"] is True
    assert "ops@acme.test" not in json.dumps(bp_part)


def test_blueprint_grant_fails_closed_on_missing_scope_or_direct_approval_bypass(world):
    app = _seed_app_and_envs(world)
    spec_id = _seed_locked_spec(world, app)
    composed, staged = _compose_and_stage(_make_client(world, "admin"), app, spec_id)
    bp_id = composed["blueprint"]["id"]
    stg_wf_id = staged["stg_workflow_id"]
    prod_wf_id = str(uuid.uuid4())

    with world.sessions() as db:
        pending = create_grant(
            db, world.id, subject_type=SUBJECT_PDLC_BLUEPRINT, subject_id=bp_id,
            details={"prod_workflow_id": prod_wf_id, "connector_action": "composio.gmail.gmail_send_email", "app_name": "GMAIL"},
        )
        # Direct approval_values / grant_grant bypass MUST be refused!
        with pytest.raises(ApprovedOnItsBlueprint):
            approval_values(pending, granted_by=f"user:{world.people['admin2']}", now=datetime.now(timezone.utc))
        # Direct /api/v1/approval-grants/{id}/grant HTTP route MUST refuse with 422!
        grant_grant(pending, granted_by=f"user:{world.people['admin2']}", by_blueprint_approve=True)
        db.commit()
        gid = pending.id

    with world.sessions() as db:
        # Missing workflow_definition_id or blueprint_id -> fail closed (False)
        assert not scope_tiers._has_verified_approval(
            db, world.id, {"approved_via_grant_id": gid}, None,
            app_name="GMAIL", alias="ops-sender", action_name="gmail_send_email",
        )
        # Staging workflow id MUST NOT be authorized by prod blueprint grant
        assert not scope_tiers._has_verified_approval(
            db, world.id, {"approved_via_grant_id": gid, "blueprint_id": bp_id, "workflow_definition_id": stg_wf_id},
            None, app_name="GMAIL", alias="ops-sender", action_name="gmail_send_email",
        )
        # Bound prod workflow + exact action -> allowed
        assert scope_tiers._has_verified_approval(
            db, world.id, {"approved_via_grant_id": gid, "blueprint_id": bp_id, "workflow_definition_id": prod_wf_id},
            None, app_name="GMAIL", alias="ops-sender", action_name="gmail_send_email",
        )


def test_direct_approval_grants_endpoint_blocks_blueprint_subject(world):
    with world.sessions() as db:
        pending = create_grant(db, world.id, subject_type=SUBJECT_PDLC_BLUEPRINT, subject_id=str(uuid.uuid4()))
        db.commit()
        gid = pending.id
    app = FastAPI()
    app.include_router(approval_grants_api.router)
    app.dependency_overrides[get_db] = lambda: (yield from [world.sessions().__enter__()])
    ctx = RequestContext(
        workspace_id=world.id, auth_type="session",
        user=UserContext(
            id=world.email("admin2"), email=world.email("admin2"), system_role="user",
            raw_claims={"source": "auth_session", "user_id": world.people["admin2"]},
        ),
    )
    app.dependency_overrides[approval_grants_api.require_grant_answerer] = lambda: ctx
    app.dependency_overrides[approval_grants_api.answered_by_its_asker] = lambda: None
    resp = TestClient(app).post(f"/api/v1/approval-grants/{gid}/grant")
    assert resp.status_code == 422


def test_github_pr_author_sod_snapshot_and_cross_workspace_source_run(world, monkeypatch):
    app = _seed_app_and_envs(world)
    spec_id = _seed_locked_spec(world, app)
    run_id = _seed_pdlc_run(world, app, started_by=world.people["editor"])
    _seed_gmail_connection(world, scope_tier="write_approved", alias="ops-sender")
    _patch_scorecard_and_provenance(monkeypatch, verified_good=True)
    # Cross-workspace / unknown source_run_id rejected on compose (404) + allowlist alias works
    admin_client = _make_client(world, "admin")
    assert admin_client.post(
        "/api/v1/pdlc/blueprints/compose",
        json={
            "app_id": str(app.id), "spec_deliverable_id": str(spec_id), "source_run_id": str(uuid.uuid4()),
            "trigger_event": "shipment.received", "connector_action": "composio.gmail.gmail_send_email",
            "allowlist": ["ops@acme.test"],
        },
    ).status_code == 404

    with world.sessions() as db:
        db.add(UserGithubLink(workspace_id=world.id, user_id=world.people["admin2"], github_login="gh-admin2"))
        run_row = db.get(WorkflowRun, run_id)
        run_row.because = {"authors": ["gh-admin2"]}
        run_row.record = {
            **run_row.record,
            "approval_policy": "separate",
            "approval_policy_snapshot": {"policy": "separate", "org_lock": "off"},
        }
        # Workspace live policy relaxed to flexible mid-run -> snapshot MUST still enforce SoD!
        db.add(PdlcApprovalSetting(workspace_id=world.id, policy="flexible", updated_by=world.people["admin"]))
        db.commit()
    composed, _ = _compose_and_stage(admin_client, app, spec_id, run_id)
    bp_id = composed["blueprint"]["id"]
    # admin2 authored PR via because["authors"] -> blocked 403 even though live policy is flexible!
    r_author = _make_client(world, "admin2").post(
        f"/api/v1/pdlc/blueprints/{bp_id}/approve-prod",
        json={"image_digest": VALID_DIGEST, "commit_sha": VALID_SHA, "source_run_id": str(run_id), "confirm_approve": True},
    )
    assert r_author.status_code == 403


def test_explicit_action_field_binding_for_composio_prod_step(world):
    import yaml

    _seed_gmail_connection(world, scope_tier="write_approved", alias="ops-sender")
    slug = f"gmail_send_bind_{uuid.uuid4().hex[:6]}"
    with world.sessions() as db:
        action = ComposioActionCache(
            app_name="GMAIL", action_name=slug.upper(), action_slug=slug, display_name="Send Bind Test",
            parameters={
                "type": "object",
                "properties": {
                    "recipient_email": {"type": "string"}, "subject": {"type": "string"},
                    "body": {"type": "string"}, "correlation_note": {"type": "string"},
                },
                "required": ["recipient_email", "correlation_note"],
            },
            action_metadata={"destructiveHint": False, "readOnlyHint": False},
        )
        db.add(action)
        db.commit()
        try:
            prod_src = render_companion_workflow_yaml(
                db, workflow_slug="acme-prod-bind", title="Prod Bind", trigger_event="shipment.received",
                webhook_profile="ddef_hmac", redact_fields=["recipient_email", "customer_email", "shipping_address"],
                env_name="prod", connector_action=f"composio.gmail.{slug}",
                account_alias="ops-sender", use_composio_step=True,
            )
            dispatch_with = yaml.safe_load(prod_src)["steps"][1]["with"]
            assert dispatch_with["recipient_email"] == "${format-event.recipient_email}"
            assert dispatch_with["subject"] == "${format-event.subject}"
            assert dispatch_with["body"] == "${format-event.body}"
            assert dispatch_with["correlation_note"] == "${format-event.summary}"
        finally:
            db.delete(action)
            db.commit()


def test_shopify_hmac_companion_workflow_executes_without_event_id(world):
    import yaml

    with world.sessions() as db:
        shop_src = render_companion_workflow_yaml(
            db, workflow_slug="acme-shop-stg", title="Shopify Stg", trigger_event="orders.fulfilled",
            webhook_profile="shopify_hmac", redact_fields=["recipient_email", "customer_email", "shipping_address"],
            env_name="stg", connector_action="composio.gmail.gmail_send_email",
            account_alias=None, use_composio_step=False,
        )
        assert "event_id" not in yaml.safe_load(shop_src)["facts"]
        saved = store.create(db, world.id, shop_src, saved_by=world.people["admin"])
        db.commit()
        sim = webhook_deliveries.test_webhook(
            db, world.id, saved.definition_id, payload={"id": "ship-1", "currency": "USD"},
        )
        assert sim["ok"] is True
        assert sim["transformed"]["format-event"]["event_id"] == "ship-1"
        assert sim["transformed"]["format-event"]["subject"] == "[STG] orders.fulfilled: ship-1"


def test_active_blueprint_grant_renewal_reuses_prod_workflow_and_audits(world, monkeypatch):
    app = _seed_app_and_envs(world)
    spec_id = _seed_locked_spec(world, app)
    run_id = _seed_pdlc_run(world, app, started_by=world.people["editor"])
    _seed_gmail_connection(world, scope_tier="write_approved", alias="ops-sender")
    _patch_scorecard_and_provenance(monkeypatch, verified_good=True)
    with world.sessions() as db:
        db.add(PdlcApprovalSetting(workspace_id=world.id, policy="separate", updated_by=world.people["admin"]))
        db.commit()
    composed, _ = _compose_and_stage(_make_client(world, "admin"), app, spec_id, run_id)
    bp_id = composed["blueprint"]["id"]
    body = {"image_digest": VALID_DIGEST, "commit_sha": VALID_SHA, "source_run_id": str(run_id)}
    first = _make_client(world, "admin2").post(f"/api/v1/pdlc/blueprints/{bp_id}/approve-prod", json=body).json()
    assert first["renewed"] is False
    # Revoke first grant, then renew via approve-prod (self-renewal by admin still 403!)
    with world.sessions() as db:
        g1 = db.get(ApprovalGrant, first["approval_grant_id"])
        g1.status, g1.revoked_at = GrantStatus.REVOKED.value, datetime.now(timezone.utc)
        db.commit()
    assert _make_client(world, "admin").post(f"/api/v1/pdlc/blueprints/{bp_id}/approve-prod", json=body).status_code == 403
    renewed = _make_client(world, "admin2").post(f"/api/v1/pdlc/blueprints/{bp_id}/approve-prod", json=body)
    assert renewed.status_code == 200, renewed.text
    rdata = renewed.json()
    assert rdata["renewed"] is True
    assert rdata["prod_workflow_id"] == first["prod_workflow_id"]
    assert rdata["approval_grant_id"] != first["approval_grant_id"]
    with world.sessions() as db:
        audit_row = db.query(AuditLog).filter(
            AuditLog.workspace_id == world.id, AuditLog.action == "pdlc.blueprint.grant_renewed",
        ).first()
        assert audit_row is not None and audit_row.details["previous_grant_id"] == first["approval_grant_id"]


def test_secret_bridge_fail_closed_and_accurate_statuses():
    sample_val = "test-" + "a" * 20
    with pytest.raises(SecretBridgeError, match="secret_store_name"):
        dispatch_secret_sync("external_secrets", workspace_slug="ws", app_slug="app", env_name="prod",
                             secret_env_key="K", secret_value=sample_val, bridge_config={})
    eso = dispatch_secret_sync("external_secrets", workspace_slug="ws", app_slug="app", env_name="prod",
                               secret_env_key="K", secret_value=sample_val,
                               bridge_config={"secret_store_name": "vault-prod"})
    assert eso["status"] == "external_secret_ref_recorded" and eso["store_ref"] == "vault-prod"

    with pytest.raises(SecretBridgeError):
        dispatch_secret_sync("sealed_secrets", workspace_slug="ws", app_slug="app", env_name="prod",
                             secret_env_key="K", secret_value=sample_val, bridge_config={})
    with pytest.raises(SecretBridgeError, match="private key"):
        dispatch_secret_sync("sealed_secrets", workspace_slug="ws", app_slug="app", env_name="prod",
                             secret_env_key="K", secret_value=sample_val,
                             bridge_config={"sealed_secret_cert_pem": "-----BEGIN PRIVATE KEY-----"})
    bare = dispatch_secret_sync("sealed_secrets", workspace_slug="ws", app_slug="app", env_name="stg",
                                secret_env_key="K", secret_value=sample_val,
                                bridge_config={"sealed_secret_cert_pem": "-----BEGIN CERTIFICATE-----\nMII\n-----END CERTIFICATE-----"})
    assert bare["status"] == "sealed_secret_manifest_required" and bare["pre_sealed"] is False
    sealed = dispatch_secret_sync("sealed_secrets", workspace_slug="ws", app_slug="app", env_name="prod",
                                  secret_env_key="K", secret_value=sample_val,
                                  bridge_config={"encrypted_data": {"NOTIFICATION_WEBHOOK_SECRET": "AgA_cipher"}})
    assert sealed["status"] == "pre_sealed_verified" and sealed["pre_sealed"] is True

    with pytest.raises(SecretBridgeError, match="cluster_slug"):
        dispatch_secret_sync("cluster_agent", workspace_slug="ws", app_slug="app", env_name="prod",
                             secret_env_key="K", secret_value=sample_val, bridge_config={})
    with pytest.raises(SecretBridgeError, match="target_namespace"):
        dispatch_secret_sync("cluster_agent", workspace_slug="ws", app_slug="app", env_name="prod",
                             secret_env_key="K", secret_value=sample_val,
                             bridge_config={"cluster_slug": "k3s-private-01"})
