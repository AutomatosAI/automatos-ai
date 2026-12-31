"""PRD-326 Wave 3 (US-304): Full Alex Golden-Path E2E Verification Suite.

Exercises the complete plain-English shipment-to-email journey end-to-end across BOTH
``gitops_pr`` AND outbound ``cluster_agent`` deploy bridges:
  1. ``platform_sync_composio_connections`` reconciles Gmail as ``read_only`` (never auto-elevates).
  2. ``connect_automation`` readiness emits ``connect_app@1`` (``write_approved``, ``forceReauth=True``).
  3. Locked ``grill_me_card@1`` -> ``platform_pdlc_compile_spec`` compiles L2 ``living_spec@1``
     (GDPR ``other_text`` & ``answered_by`` stripped).
  4. ``compose_blueprint`` produces zero-secret ``automation_blueprint@1`` (``ddef_hmac``,
     ``composio.gmail.gmail_send_email``, 0 LLM tokens, mandatory ``redact_fields``).
  5. ``dev`` sandbox suppresses outbound mail (``EMAIL_MODE=sandbox``, DNS-only ``NetworkPolicy``);
     ``dev`` secret fails closed ``401`` against ``prod`` trigger.
  6. ``stage`` with explicit human preview confirmation activates ``stg`` companion workflow.
  7. Unified ``blueprint_approval@1`` enforces SoD (blocks PR author / composer / stager),
     approves ``prod`` via independent reviewer -> mints distinct ``prod`` secret -> activates
     ``prod`` companion workflow -> promotes via ``gitops_pr`` AND outbound ``cluster_agent``
     (real Ed25519 PoP + X25519 sealed-secret -> ``bytearray`` zeroed -> DB ciphertext purged).
  8. Live deterministic ``ddef_hmac`` trigger runs ``composio.gmail.gmail_send_email`` with 0 LLM
     tokens and PII redacted; identical replay returns ``200 deduplicated``; tampered payload with
     same ``X-Ddef-Delivery-Id`` fails closed ``409 Conflict``.
  9. Unhealthy ``prod`` rollout triggers automatic Cluster Agent rollback & updates ``change_timeline@1``.
 10. Post-deploy ``PdlcCompoundLearning`` surfaces cleanly on ``change_timeline@1``.
"""

from __future__ import annotations

import base64
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import ed25519, x25519
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import inspect as sa_inspect, text

from api import pdlc_blueprints, pdlc_changes, pdlc_clusters, pdlc_environments
from config import config
from core import editions
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.composio.scope_tiers import SCOPE_TIER_READ_ONLY, SCOPE_TIER_WRITE_APPROVED
from core.credentials.encryption import get_encryption_service
from core.database.database import get_db
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.composio_cache import ComposioActionCache, ComposioAppCache
from core.models.core import UserApiKey
from core.models.pdlc_apps import PDLC_LEVEL_RELEASABLE, PdlcApp
from core.models.pdlc_blueprints import SECRET_DELIVERY_CLUSTER_AGENT, SECRET_DELIVERY_EXTERNAL_SECRETS
from core.models.pdlc_clusters import (
    CLUSTER_JOB_STATUS_ROLLED_BACK,
    CLUSTER_JOB_STATUS_SUCCEEDED,
    CLUSTER_JOB_TYPE_DEPLOY,
    CLUSTER_JOB_TYPE_SYNC_SECRET,
    PdlcClusterJob,
)
from core.models.pdlc_compound import PdlcCompoundLearning
from core.models.pdlc_environments import (
    BRIDGE_MODE_CLUSTER_AGENT,
    BRIDGE_MODE_GITOPS_PR,
    ENV_PRESET_THREE_STAGE_K8S,
    GUARDRAIL_SANDBOX,
    PROMOTION_STATUS_LIVE,
    PdlcAppEnvironment,
    PdlcEnvironmentPromotion,
)
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowStart, WorkflowWebhookDelivery
from modules.tools.discovery.handlers_pdlc_concierge import PDLC_CONCIERGE_HANDLERS
from services.onboarding.goal_prerequisites import GOAL_CONNECT_AUTOMATION, check_goal_prerequisites
from services.pdlc.cluster_job_signer import canonical_pop_message
from services.pdlc.env_presets import apply_env_preset
from services.pdlc.k8s_manifest_renderer import SECRET_SYNC_EXTERNAL_SECRETS, render_environment_manifests
from services.pdlc.living_spec import (
    WorkspaceWorkerUnavailableError,
    living_spec_extra,
    register_living_spec_deliverable,
    render_living_spec,
)
from services.pdlc.secret_bridge import mint_env_webhook_secret
from services.pdlc.timeline import build_change_timeline
from services.workflow_engine import calls_in, webhook_profiles
from services.workflow_engine.checks.base import Call as CheckCall
from services.workflow_engine.checks.composio_actions import resolve_composio_check

AGENT_ROOT = Path(__file__).resolve().parents[2] / "services" / "cluster-agent"
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from agent.config import AgentConfig  # noqa: E402
from agent.k8s_applier import K8sJobApplier  # noqa: E402
from agent.k8s_client import RolloutStatus  # noqa: E402

pytest_plugins = ("tests.helpers_prd320",)

DIGEST_V1 = "sha256:" + ("a" * 64)
DIGEST_BAD = "sha256:" + ("e" * 64)
COMMIT_V1 = "c" * 40
COMMIT_BAD = "d" * 40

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
def _deliverables_guard(world):
    created = False
    with world.sessions() as db:
        if db.bind is not None and not sa_inspect(db.bind).has_table("deliverables"):
            db.execute(text(_DELIVERABLES_DDL))
            db.commit()
            created = True
        elif db.bind is not None:
            db.execute(text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_deliverables_ws_path_active "
                "ON deliverables (workspace_id, file_path) WHERE deleted_at IS NULL"
            ))
            db.commit()
    try:
        yield
    finally:
        if created:
            with world.sessions() as db:
                db.execute(text("DROP TABLE IF EXISTS deliverables CASCADE"))
                db.commit()


class _FakeK8sCluster:
    """In-memory Kubernetes mock tracking deployments, secrets, and rollbacks."""

    def __init__(self, *, healthy_deploy: bool = True) -> None:
        self.healthy_deploy = healthy_deploy
        self.deployments: dict[tuple[str, str], dict] = {}
        self.configmaps: dict[tuple[str, str], dict] = {}
        self.secrets: dict[tuple[str, str], dict[str, str]] = {}
        self.rollbacks: list[tuple[str, str, int | None]] = []
        self._revision = 1

    def get_deployment(self, namespace: str, name: str):
        return self.deployments.get((namespace, name))

    def upsert_configmap(self, namespace: str, name: str, manifest: dict) -> None:
        self.configmaps[(namespace, name)] = dict(manifest)

    def trigger_rollout_restart(self, namespace: str, name: str, annotation_value: str) -> None:
        dep = self.deployments.get((namespace, name))
        if dep is not None:
            dep.setdefault("spec", {}).setdefault("template", {}).setdefault("metadata", {}).setdefault(
                "annotations", {}
            )["automatos.ai/secret-restarted-at"] = annotation_value

    def apply_deployment(self, namespace: str, name: str, manifest: dict) -> None:
        self._revision += 1
        meta = dict(manifest.get("metadata") or {})
        meta["annotations"] = {
            **dict(meta.get("annotations") or {}),
            "deployment.kubernetes.io/revision": str(self._revision),
        }
        self.deployments[(namespace, name)] = {**manifest, "metadata": meta}

    def get_deployment_rollout_status(self, namespace: str, name: str) -> RolloutStatus:
        if self.healthy_deploy:
            return RolloutStatus(
                ready=True, failed=False, ready_replicas=2, desired_replicas=2,
                updated_replicas=2, available_replicas=2, revision=self._revision,
            )
        return RolloutStatus(
            ready=False, failed=True, ready_replicas=0, desired_replicas=2,
            updated_replicas=0, available_replicas=0, revision=self._revision, reason="CrashLoopBackOff",
        )

    def rollback_deployment(self, namespace: str, name: str, target_revision: int | None = None) -> None:
        self.rollbacks.append((namespace, name, target_revision))

    def upsert_secret(self, namespace: str, name: str, data_b64: dict[str, str], labels: dict[str, str]) -> None:
        self.secrets[(namespace, name)] = dict(data_b64)

    def run_sandbox_job(self, namespace: str, job_spec: dict, timeout_seconds: int = 300) -> dict:
        return {"exit_code": 0, "namespace": namespace}


def _make_client(world, role: str | None) -> TestClient:
    app = FastAPI()
    app.include_router(pdlc_blueprints.router)
    app.include_router(pdlc_clusters.router)
    app.include_router(pdlc_environments.router)
    app.include_router(pdlc_changes.router)

    def _db():
        with world.sessions() as db:
            yield db

    app.dependency_overrides[get_db] = _db
    if role is not None:
        def _ctx():
            return RequestContext(
                workspace_id=world.id,
                auth_type="session",
                user=UserContext(
                    id=world.email(role),
                    email=world.email(role),
                    system_role="user",
                    raw_claims={"source": "auth_session", "user_id": world.people[role]},
                ),
            )
        app.dependency_overrides[get_request_context_hybrid] = _ctx
    return TestClient(app)


def _gen_agent_keys():
    ed_priv = ed25519.Ed25519PrivateKey.generate()
    x_priv = x25519.X25519PrivateKey.generate()
    ed_pub_b64 = base64.b64encode(ed_priv.public_key().public_bytes_raw()).decode("ascii")
    x_pub_b64 = base64.b64encode(x_priv.public_key().public_bytes_raw()).decode("ascii")
    return ed_priv, ed_pub_b64, x_priv, x_pub_b64


def _pop_headers(ed_priv, poll_cred: str, method: str, path: str, raw_body: bytes) -> dict[str, str]:
    ts_str = str(int(time.time()))
    sig = base64.b64encode(ed_priv.sign(canonical_pop_message(method, path, ts_str, raw_body))).decode("ascii")
    return {
        "Authorization": f"Bearer {poll_cred}",
        "X-Automatos-Timestamp": ts_str,
        "X-Automatos-Pop-Signature": sig,
        "Content-Type": "application/json",
    }


def _seed_alex_workspace_prereqs(world) -> None:
    with world.sessions() as db:
        db.add(UserApiKey(workspace_id=world.id, provider="openrouter", encrypted_key="enc_key", is_active=True))
        if db.query(ComposioEntity).filter(ComposioEntity.workspace_id == world.id).first() is None:
            db.add(ComposioEntity(workspace_id=world.id, composio_entity_id=f"ws_{world.id}"))
        db.commit()


@pytest.fixture
def isolated_gmail_cache(world):
    """Seed GMAIL_SEND_EMAIL cache for this test and restore prior global cache state on teardown."""
    created_app = False
    created_action = False
    prior_action_params = None
    with world.sessions() as db:
        if db.query(ComposioAppCache).filter(ComposioAppCache.app_name == "GMAIL").first() is None:
            db.add(ComposioAppCache(app_name="GMAIL", app_slug="gmail", display_name="Gmail"))
            created_app = True
        existing = db.query(ComposioActionCache).filter(
            ComposioActionCache.app_name == "GMAIL", ComposioActionCache.action_name == "GMAIL_SEND_EMAIL",
        ).first()
        schema = {
            "type": "object",
            "properties": {
                "recipient_email": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"},
            },
            "required": ["recipient_email", "subject", "body"],
        }
        if existing is None:
            db.add(ComposioActionCache(
                app_name="GMAIL", action_name="GMAIL_SEND_EMAIL", action_slug="gmail_send_email",
                display_name="Send Email", parameters=schema,
                action_metadata={"destructiveHint": False, "readOnlyHint": False},
            ))
            created_action = True
        else:
            prior_action_params = existing.parameters
            existing.parameters = schema
        db.commit()
    try:
        yield
    finally:
        with world.sessions() as db:
            if created_action:
                db.query(ComposioActionCache).filter(
                    ComposioActionCache.app_name == "GMAIL", ComposioActionCache.action_name == "GMAIL_SEND_EMAIL",
                ).delete()
            elif prior_action_params is not None:
                row = db.query(ComposioActionCache).filter(
                    ComposioActionCache.app_name == "GMAIL", ComposioActionCache.action_name == "GMAIL_SEND_EMAIL",
                ).first()
                if row is not None:
                    row.parameters = prior_action_params
            if created_app:
                db.query(ComposioAppCache).filter(ComposioAppCache.app_name == "GMAIL").delete()
            db.commit()


def _seed_app_and_run(world, *, name: str, repo: str, bridge_mode: str, bridge_config: dict) -> tuple[PdlcApp, uuid.UUID]:
    with world.sessions() as db:
        app = PdlcApp(
            workspace_id=world.id, name=name, repository=repo, default_branch="main",
            level=PDLC_LEVEL_RELEASABLE, image_repository=f"ghcr.io/{repo}",
            provenance_mode="github_attestations", env_preset=ENV_PRESET_THREE_STAGE_K8S,
            deploy_bridge_mode=bridge_mode,
        )
        db.add(app)
        db.flush()
        apply_env_preset(
            db, world.id, app, preset=ENV_PRESET_THREE_STAGE_K8S,
            deploy_bridge_mode=bridge_mode, bridge_config=bridge_config, actor_id=world.people["owner"],
        )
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
            workspace_id=world.id, definition_id=wf.id, version=1,
            title="Notify ops by email when factory receives a shipment",
            about="Alex golden path run", state="finished", started_by=world.people["admin"],
            facts={"app_id": str(app.id), "repo": app.repository, "pull": 7, "ceremony_tier": "L2"},
            record={"steps": {"verify": {"ok": True}, "final-head": {"state": "done", "answer": {"commit": COMMIT_V1}}}},
        )
        db.add(run)
        db.commit()
        db.refresh(app)
        return app, run.id


def _locked_grill_me_card() -> dict:
    return {
        "type": "grill_me_card@1",
        "card_id": f"gm_{uuid.uuid4().hex[:8]}",
        "title": "Notify ops by email when factory receives a shipment",
        "context": "Cross-island shipment event to Gmail notification",
        "locked": True,
        "locked_at": datetime.now(timezone.utc).isoformat(),
        "answered_by": "user:alex-personal-id",
        "questions": [{
            "id": "trigger",
            "prompt": "When should ops be emailed?",
            "multi_select": False,
            "allow_other": True,
            "options": [
                {"id": "shipment", "label": "shipment.received", "recommended": True},
                {"id": "daily", "label": "daily.summary", "recommended": False},
            ],
        }],
        "answers": [{
            "question_id": "trigger",
            "selected_option_ids": ["shipment"],
            "other_text": "Private PII note: alex-personal@example.test",
        }],
    }


def _ddef_call(secret: str, delivery_id: str, payload: dict) -> calls_in.Call:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ts = str(int(time.time()))
    sig = webhook_profiles.sign_ddef(secret, ts, raw)
    return calls_in.Call(
        id=delivery_id,
        timestamp=ts,
        signatures=sig,
        body=raw,
        headers={
            "x-ddef-signature-256": sig,
            "x-ddef-timestamp": ts,
            "x-ddef-delivery-id": delivery_id,
        },
    )


def _patch_golden_path_externals(monkeypatch) -> list[dict]:
    monkeypatch.setattr(config, "AUTOMATOS_PUBLIC_WEBHOOK_HOST", "https://hooks.automatos.app")
    strict_lock = SimpleNamespace(
        **{**editions.current().__dict__, "independent_approval_lock": editions.LOCK_PRODUCTION_AND_SENSITIVE}
    )
    monkeypatch.setattr(editions, "current", lambda: strict_lock)
    monkeypatch.setattr(
        "services.pdlc.blueprint_lifecycle.build_verification_scorecard",
        lambda *_a, **_kw: {"is_verified_good": True, "review_attestation": {"verified": True}},
    )
    monkeypatch.setattr(
        "services.pdlc.timeline.build_verification_scorecard",
        lambda *_a, **_kw: {"is_verified_good": True, "review_attestation": {"verified": True}},
    )
    monkeypatch.setattr(
        "services.pdlc.blueprint_lifecycle.verify_provenance_for_promotion",
        lambda *_a, **_kw: {"verified": True},
    )
    opened_prs: list[dict] = []

    def _fake_gitops_pr(_db, _ws_id, app, env, *, image_digest, image_ref, commit_sha, **_kw):
        opened_prs.append({
            "app": app.name, "env": env.env_name, "image_digest": image_digest,
            "image_ref": image_ref, "commit_sha": commit_sha,
        })
        return SimpleNamespace(
            pr_url="https://github.com/acme/infra-gitops/pull/42",
            pr_number=42,
            head_branch="automatos/promote-prod",
            files_rendered=render_environment_manifests(
                app_slug="acme-factory-gitops", workspace_slug="acme", env_name="prod",
                namespace=env.namespace, guardrail_mode=env.guardrail_mode,
                replicas=env.replicas, image_ref=image_ref, secret_sync_mode=SECRET_SYNC_EXTERNAL_SECRETS,
            ),
        )

    monkeypatch.setattr("services.pdlc.blueprint_lifecycle.open_gitops_promotion_pr", _fake_gitops_pr)
    return opened_prs


@pytest.mark.asyncio
async def test_us304_alex_full_golden_path_gitops_and_cluster_agent(world, isolated_gmail_cache, monkeypatch):
    opened_prs = _patch_golden_path_externals(monkeypatch)
    _seed_alex_workspace_prereqs(world)
    admin_client = _make_client(world, "admin")
    owner_client = _make_client(world, "owner")
    anon_client = _make_client(world, None)

    # ── Step 1: platform_sync_composio_connections reconciles Gmail as read_only ──
    with world.sessions() as db:
        entity = db.query(ComposioEntity).filter(ComposioEntity.workspace_id == world.id).one()
        fake_composio = MagicMock()
        fake_composio.composio.connected_accounts.list.return_value = {
            "items": [{
                "id": "acct_gmail_ro_1", "status": "ACTIVE",
                "toolkit": {"slug": "gmail"}, "user_id": entity.composio_entity_id,
            }],
            "next_cursor": None,
        }
        with (
            patch("core.composio.client.composio_available", return_value=True),
            patch("api.composio.get_composio_client", return_value=fake_composio),
        ):
            sync_res = await PDLC_CONCIERGE_HANDLERS["platform_sync_composio_connections"](
                db, world.id, {"_driving_user_id": world.people["owner"]},
            )
        assert sync_res["success"] is True and sync_res["synced"][0]["scope_tier"] == SCOPE_TIER_READ_ONLY

        # ── Step 2: connect_automation emits connect_app@1 write_approved upgrade card ──
        readiness = check_goal_prerequisites(
            db, world.id, GOAL_CONNECT_AUTOMATION, target_app="GMAIL", requires_write=True,
        )
        assert readiness["ready"] is False
        assert readiness["next_card"]["type"] == "connect_app@1"
        assert readiness["next_card"]["scope_tier"] == SCOPE_TIER_WRITE_APPROVED
        assert readiness["next_card"]["forceReauth"] is True

        # Human authorizes write_approved Gmail connection
        db.add(ComposioConnection(
            entity_id=entity.id, app_name="GMAIL", alias="write_ops",
            scope_tier=SCOPE_TIER_WRITE_APPROVED, inheritable=False, is_default=False,
            status="active", connection_id="acct_gmail_write_2",
        ))
        db.commit()

    # Seed GitOps app + Cluster Agent app
    app_gitops, run_gitops_id = _seed_app_and_run(
        world, name="acme-factory-gitops", repo="acme/factory-gitops",
        bridge_mode=BRIDGE_MODE_GITOPS_PR,
        bridge_config={
            "gitops_repository": "acme/infra-gitops",
            "secret_sync": SECRET_SYNC_EXTERNAL_SECRETS,
            "secret_store_name": "acme-vault",
        },
    )
    app_cluster, run_cluster_id = _seed_app_and_run(
        world, name="acme-factory-agent", repo="acme/factory-agent",
        bridge_mode=BRIDGE_MODE_CLUSTER_AGENT,
        bridge_config={"cluster_slug": "alex-k3s", "secret_sync": SECRET_DELIVERY_CLUSTER_AGENT},
    )

    # ── Step 3: Lock grill_me_card@1 -> compile L2 living_spec@1 (GDPR stripped) ──
    spec_captured: dict[str, object] = {}

    def _register_inline(db_arg, ws_arg, spec_arg, path_arg, **kwargs):
        md = render_living_spec(spec_arg)
        spec_captured["md"] = md
        spec_captured["extra"] = living_spec_extra(spec_arg)
        return register_living_spec_deliverable(
            db_arg, ws_arg, spec_arg, path_arg, user_id=world.people["admin"],
            storage_type="inline", inline_markdown=md,
        )

    with world.sessions() as db:
        with (
            patch(
                "modules.tools.discovery.handlers_pdlc_concierge.write_living_spec_file",
                side_effect=WorkspaceWorkerUnavailableError("offline"),
            ),
            patch(
                "modules.tools.discovery.handlers_pdlc_concierge.register_living_spec_deliverable",
                side_effect=_register_inline,
            ),
        ):
            compiled = await PDLC_CONCIERGE_HANDLERS["platform_pdlc_compile_spec"](
                db, world.id, {
                    "card": _locked_grill_me_card(),
                    "app_id": str(app_gitops.id),
                    "_driving_user_id": world.people["admin"],
                },
            )
        assert compiled["success"] is True and compiled["ceremony_tier"] == "L2"
        assert "alex-personal@example.test" not in str(spec_captured["md"])
        assert "user:alex-personal-id" not in json.dumps(spec_captured["extra"])
        spec_id = compiled["deliverable_id"]
        db.commit()

    # ── Step 4: Compose zero-secret automation_blueprint@1 (0 LLM tokens, PII redact_fields) ──
    r_comp_gitops = admin_client.post("/api/v1/pdlc/blueprints/compose", json={
        "app_id": str(app_gitops.id), "spec_deliverable_id": spec_id, "source_run_id": str(run_gitops_id),
        "trigger_event": "shipment.received", "webhook_profile": "ddef_hmac",
        "connector_action": "composio.gmail.gmail_send_email", "stg_allowlist": ["qa@acme.test"],
        "secret_delivery_mode": SECRET_DELIVERY_EXTERNAL_SECRETS,
    })
    assert r_comp_gitops.status_code == 201, r_comp_gitops.text
    bp_gitops = r_comp_gitops.json()["blueprint"]
    bp_doc = yaml.safe_load(bp_gitops["blueprint_yaml"])
    assert bp_doc["secret_delivery"]["plaintext_in_git"] is False
    assert bp_doc["guardrails"]["ssrf_no_redirect"] is True
    assert bp_doc["guardrails"]["allowed_webhook_host"] == "hooks.automatos.app"
    assert all(cw["llm_tokens_at_runtime"] == 0 for cw in bp_doc["companion_workflows"])
    assert "recipient_email" in bp_doc["companion_workflows"][1]["redact_fields"]

    # ── Step 5: Dev sandbox suppresses outbound mail + DNS-only NetworkPolicy ──
    dev_manifests = render_environment_manifests(
        app_slug="acme-factory-gitops", workspace_slug="acme", env_name="dev",
        namespace="acme-factory-gitops-dev", guardrail_mode=GUARDRAIL_SANDBOX,
        replicas=1, image_ref=f"ghcr.io/acme/factory-gitops@{DIGEST_V1}",
        secret_sync_mode=SECRET_SYNC_EXTERNAL_SECRETS,
    )
    assert yaml.safe_load(dev_manifests["configmap.yaml"])["data"]["EMAIL_MODE"] == "sandbox"
    assert yaml.safe_load(dev_manifests["configmap.yaml"])["data"]["NOTIFICATION_ALLOWED_HOSTS"] == ""
    assert len(yaml.safe_load(dev_manifests["networkpolicy.yaml"])["spec"]["egress"]) == 1

    # ── Step 6: Stage with explicit human preview confirmation ──
    stg_preview = r_comp_gitops.json()["stg_preview"]
    r_stg = admin_client.post(f"/api/v1/pdlc/blueprints/{bp_gitops['id']}/stage", json={
        "confirmed": True,
        "confirmed_connector_action": stg_preview["connector_action"],
        "confirmed_allowlist": stg_preview["allowlist"],
        "confirmed_redact_fields": stg_preview["redact_fields"],
        "confirmed_webhook_profile": stg_preview["webhook_profile"],
    })
    assert r_stg.status_code == 200, r_stg.text
    assert r_stg.json()["blueprint"]["status"] == "staged"

    # ── Step 7A: Unified blueprint_approval@1 SoD + GitOps PR Bridge promotion ──
    # Admin (PR author + composer + stager) is strictly blocked from self-approving (403)!
    r_self = admin_client.post(f"/api/v1/pdlc/blueprints/{bp_gitops['id']}/approve-prod", json={
        "image_digest": DIGEST_V1, "commit_sha": COMMIT_V1, "source_run_id": str(run_gitops_id),
    })
    assert r_self.status_code == 403

    # Independent reviewer (owner) approves -> mints distinct prod secret, activates prod workflow, opens GitOps PR!
    r_prod_gitops = owner_client.post(f"/api/v1/pdlc/blueprints/{bp_gitops['id']}/approve-prod", json={
        "image_digest": DIGEST_V1, "commit_sha": COMMIT_V1, "source_run_id": str(run_gitops_id),
    })
    assert r_prod_gitops.status_code == 200, r_prod_gitops.text
    prod_gitops_res = r_prod_gitops.json()
    assert prod_gitops_res["promotion"]["gitops_pr_url"] == "https://github.com/acme/infra-gitops/pull/42"
    assert len(opened_prs) == 1 and opened_prs[0]["image_digest"] == DIGEST_V1
    assert prod_gitops_res["secret_fingerprint_sha256"] != r_stg.json()["secret_fingerprint_sha256"]

    # ── Step 5b + Step 8: Live deterministic ddef_hmac trigger, dev-secret 401, PII redaction, 200 dedup, 409 conflict ──
    prod_start_id = uuid.UUID(prod_gitops_res["prod_webhook_start_id"])
    with world.sessions() as db:
        start_row = db.get(WorkflowStart, prod_start_id)
        prod_secret = get_encryption_service().decrypt(start_row.secret_encrypted)
        dev_secret, _ = mint_env_webhook_secret("ddef_hmac")
        assert dev_secret != prod_secret

        # Dev secret fails closed (401 / NotSigned) against prod trigger!
        with pytest.raises(calls_in.NotSigned):
            calls_in.receive(db, prod_start_id, _ddef_call(dev_secret, "deliv-dev-1", {"event_id": "SHP-1"}))

        # Valid prod ddef_hmac delivery triggers deterministic run & redacts PII
        shipment_payload = {
            "event_id": "SHP-2026-001",
            "recipient_email": "ops-lead@acme.test",
            "customer_email": "buyer@customer.test",
            "shipping_address": "123 Secret Dock Rd",
        }
        wf_run, is_new = calls_in.receive(db, prod_start_id, _ddef_call(prod_secret, "deliv-prod-1", shipment_payload))
        db.commit()
        assert is_new is True
        delivery = db.query(WorkflowWebhookDelivery).filter(
            WorkflowWebhookDelivery.start_id == prod_start_id,
            WorkflowWebhookDelivery.delivery_key == "deliv-prod-1",
        ).first()
        assert delivery is not None and "ops-lead@acme.test" not in json.dumps(delivery.payload_preview or {})
        assert "ops-lead@acme.test" not in json.dumps(wf_run.facts or {})

        # Identical replay returns 200 deduplicated (is_new=False, same run id)
        dup_run, dup_new = calls_in.receive(db, prod_start_id, _ddef_call(prod_secret, "deliv-prod-1", shipment_payload))
        assert dup_new is False and dup_run.id == wf_run.id

        # Tampered payload with same X-Ddef-Delivery-Id fails closed 409 Conflict!
        tampered_payload = {**shipment_payload, "event_id": "SHP-TAMPERED"}
        with pytest.raises(calls_in.DeliveryConflict):
            calls_in.receive(db, prod_start_id, _ddef_call(prod_secret, "deliv-prod-1", tampered_payload))

        # Execute deterministic composio.gmail.gmail_send_email with 0 LLM tokens via blueprint grant
        sent_emails: list[dict] = []

        def _fake_composio_exec(_entity_id, action_name, params, _account_id):
            sent_emails.append({"action": action_name, "params": dict(params)})
            return {"success": True, "data": {"message_id": "msg_1"}}

        check_card = resolve_composio_check(
            db, world.id, "composio.gmail.gmail_send_email",
            session_factory=world.sessions, client_invoker=_fake_composio_exec,
        )
        assert check_card is not None
        out = await check_card.do(CheckCall(
            workspace_id=world.id, run_id=wf_run.id, step="dispatch-action",
            inputs={"recipient_email": "ops@acme.test", "subject": "Shipment SHP-2026-001", "body": "Arrived"},
            account="write_ops",
        ))
        assert out["result"]["message_id"] == "msg_1" and len(sent_emails) == 1

    # ── Step 7B: Outbound Cluster Agent bridge (Ed25519 PoP + X25519 sealed-secret + buffer zeroing + DB purge) ──
    ed_priv, ed_pub, x_priv, x_pub = _gen_agent_keys()
    r_boot = owner_client.post("/api/v1/pdlc/clusters/bootstrap-token", json={
        "name": "Alex Private k3s",
        "cluster_slug": "alex-k3s",
        "allowed_namespaces": ["acme-factory-agent-dev", "acme-factory-agent-stg", "acme-factory-agent-prod"],
        "sandbox_namespace": "automatos-sandbox",
        "managed_secret_names": [
            "acme-factory-agent-webhook-secret",
        ],
    })
    assert r_boot.status_code == 201, r_boot.text
    cluster_id = r_boot.json()["cluster"]["id"]
    r_reg = anon_client.post("/api/v1/pdlc/clusters/register", json={
        "bootstrap_token": r_boot.json()["bootstrap_token"],
        "agent_public_key_ed25519": ed_pub,
        "secret_encryption_public_key_x25519": x_pub,
        "agent_version": "0.3.0",
    })
    assert r_reg.status_code == 200, r_reg.text
    poll_cred, kid = r_reg.json()["poll_credential"], r_reg.json()["key_id"]

    # Compose, stage, and approve Cluster Agent blueprint
    r_comp_ca = admin_client.post("/api/v1/pdlc/blueprints/compose", json={
        "app_id": str(app_cluster.id), "spec_deliverable_id": spec_id, "source_run_id": str(run_cluster_id),
        "trigger_event": "shipment.received", "webhook_profile": "ddef_hmac",
        "connector_action": "composio.gmail.gmail_send_email", "stg_allowlist": ["qa@acme.test"],
        "secret_delivery_mode": SECRET_DELIVERY_CLUSTER_AGENT,
    })
    assert r_comp_ca.status_code == 201, r_comp_ca.text
    bp_ca_id = r_comp_ca.json()["blueprint"]["id"]
    ca_stg = r_comp_ca.json()["stg_preview"]
    assert admin_client.post(f"/api/v1/pdlc/blueprints/{bp_ca_id}/stage", json={
        "confirmed": True, "confirmed_connector_action": ca_stg["connector_action"],
        "confirmed_allowlist": ca_stg["allowlist"], "confirmed_redact_fields": ca_stg["redact_fields"],
        "confirmed_webhook_profile": ca_stg["webhook_profile"],
    }).status_code == 200

    r_prod_ca = owner_client.post(f"/api/v1/pdlc/blueprints/{bp_ca_id}/approve-prod", json={
        "image_digest": DIGEST_V1, "commit_sha": COMMIT_V1, "source_run_id": str(run_cluster_id),
    })
    assert r_prod_ca.status_code == 200, r_prod_ca.text

    # Agent polls with real Ed25519 PoP, applies X25519 sealed-secret & deploy job, zeros memory, reports -> DB purged
    poll_path = f"/api/v1/pdlc/clusters/{cluster_id}/poll"
    poll_body = json.dumps({"max_jobs": 10}).encode("utf-8")
    r_poll = anon_client.post(poll_path, content=poll_body, headers=_pop_headers(ed_priv, poll_cred, "POST", poll_path, poll_body))
    assert r_poll.status_code == 200, r_poll.text
    jobs = r_poll.json()["jobs"]
    assert {j["job_type"] for j in jobs} >= {CLUSTER_JOB_TYPE_SYNC_SECRET, CLUSTER_JOB_TYPE_DEPLOY}

    observed_bufs: list[bytearray] = []
    fake_k8s = _FakeK8sCluster(healthy_deploy=True)
    applier = K8sJobApplier(
        AgentConfig(
            control_plane_url="https://api.automatos.app", cluster_slug="alex-k3s", bootstrap_token="bt_x",
            allowed_namespaces=("acme-factory-agent-dev", "acme-factory-agent-stg", "acme-factory-agent-prod"),
            managed_secret_names=("acme-factory-agent-webhook-secret",),
            sandbox_namespace="automatos-sandbox", rollout_timeout_seconds=10,
        ),
        fake_k8s,
        {kid: x_priv},
        sleep_fn=lambda _s: None,
        buffer_observer=observed_bufs.append,
    )
    for job in jobs:
        apply_res = applier.apply_job(job["signed_envelope"])
        assert apply_res.status == CLUSTER_JOB_STATUS_SUCCEEDED
        rep_path = f"/api/v1/pdlc/clusters/{cluster_id}/jobs/{job['id']}/report"
        rep_body = json.dumps({"status": apply_res.status, "result_summary": apply_res.summary}).encode("utf-8")
        r_rep = anon_client.post(rep_path, content=rep_body, headers=_pop_headers(ed_priv, poll_cred, "POST", rep_path, rep_body))
        assert r_rep.status_code == 200, r_rep.text

    # Every decrypted secret bytearray was explicitly zeroed & DB ciphertext purged!
    assert len(observed_bufs) >= 2
    assert all(all(b == 0 for b in buf) for buf in observed_bufs)
    assert ("acme-factory-agent-prod", "acme-factory-agent-webhook-secret") in fake_k8s.secrets
    with world.sessions() as db:
        for job in jobs:
            row = db.get(PdlcClusterJob, uuid.UUID(job["id"]))
            assert row.signed_envelope.get("purged") is True
            assert "sealed_secret" not in json.dumps(row.signed_envelope)

    # ── Step 9: Unhealthy prod rollout triggers automatic rollback & updates change_timeline@1 ──
    with world.sessions() as db:
        prod_env = db.query(PdlcAppEnvironment).filter(
            PdlcAppEnvironment.app_id == app_cluster.id, PdlcAppEnvironment.env_name == "prod",
        ).one()
        bad_promo = PdlcEnvironmentPromotion(
            workspace_id=world.id, app_id=app_cluster.id, environment_id=prod_env.id,
            source_run_id=run_cluster_id, image_digest=DIGEST_BAD, commit_sha=COMMIT_BAD,
            status=PROMOTION_STATUS_LIVE,
        )
        db.add(bad_promo)
        db.flush()
        from services.pdlc.cluster_job_service import enqueue_promotion_deploy_job
        _ag, bad_job = enqueue_promotion_deploy_job(
            db, world.id, app=app_cluster, env=prod_env, promo=bad_promo,
            image_digest=DIGEST_BAD, image_ref=f"ghcr.io/acme/factory-agent@{DIGEST_BAD}",
            commit_sha=COMMIT_BAD, actor_id=world.people["owner"],
        )
        db.commit()

    r_poll2 = anon_client.post(poll_path, content=poll_body, headers=_pop_headers(ed_priv, poll_cred, "POST", poll_path, poll_body))
    bad_leased = r_poll2.json()["jobs"][0]
    fake_k8s.healthy_deploy = False
    rb_res = applier.apply_job(bad_leased["signed_envelope"])
    assert rb_res.status == CLUSTER_JOB_STATUS_ROLLED_BACK and len(fake_k8s.rollbacks) == 1
    rep_rb_path = f"/api/v1/pdlc/clusters/{cluster_id}/jobs/{bad_leased['id']}/report"
    rep_rb_body = json.dumps({"status": rb_res.status, "result_summary": rb_res.summary}).encode("utf-8")
    assert anon_client.post(
        rep_rb_path, content=rep_rb_body, headers=_pop_headers(ed_priv, poll_cred, "POST", rep_rb_path, rep_rb_body),
    ).status_code == 200

    # ── Step 10: Post-deploy Compound Learning surfaces cleanly on change_timeline@1 ──
    with world.sessions() as db:
        learning = PdlcCompoundLearning(
            workspace_id=world.id, app_id=app_cluster.id, source_run_id=run_cluster_id,
            fingerprint="c" * 64, kind="pitfall",
            title="Validate readiness probe path before prod promotion",
            statement="Always assert /healthz responds 200 in staging before rolling out to prod.",
            target_artifact="AGENTS.md", provenance={}, evidence_summary="Auto-rollback caught CrashLoopBackOff",
            confidence=0.96, severity="major", stage_b1_decision="ACCEPT",
            decision="ACCEPT", reason_code="accepted", explanation="Post-rollback learning",
        )
        db.add(learning)
        db.commit()
        run_obj = db.get(WorkflowRun, run_cluster_id)
        tl = build_change_timeline(db, world.id, run_obj)
        by_key = {s["key"]: s for s in tl["stages"]}
        assert tl["overall_status"] == "failed"
        assert by_key["prod"]["status"] == "failed"
        assert by_key["learnings"]["status"] == "completed" and by_key["learnings"]["count"] == 1
        assert by_key["learnings"]["items"][0]["id"] == str(learning.id)
        assert by_key["learnings"]["items"][0]["href"] == f"/pdlc?tab=compound&learning={learning.id}"
