"""PRD-326 Wave 3 (US-301, US-302, US-303): Hardening, isolated cluster sandbox & HA guardrails suite."""

from __future__ import annotations

import ast
import base64
import hashlib
import hmac
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import ed25519, x25519
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import inspect as sa_inspect, text

from api import pdlc_apps, webhook_signatures, webhooks as webhooks_api
from api.widgets.rate_limit import RateLimitStore
from config import config
from core import editions
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import SessionLocal, get_db
from core.llm import key_resolver
from core.models.core import User, UserApiKey
from core.models.pdlc_apps import PDLC_LEVEL_CHECKABLE, PdlcApp
from core.models.pdlc_clusters import (
    CLUSTER_JOB_TYPE_EPHEMERAL_SANDBOX_CHECK,
    CLUSTER_STATUS_ONLINE,
    PdlcClusterAgent,
)
from core.models.pdlc_compound import PdlcCompoundLearning
from core.models.pdlc_environments import GUARDRAIL_ALLOWLIST, GUARDRAIL_LIVE, GUARDRAIL_SANDBOX
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowVersion
from core.models.workspaces import Workspace
from core.workspaces.models import WorkspaceMember
from modules.tools.execution.change_timeline_card import sanitize_change_timeline
from services.budgets.errors import BudgetExceededError
from services.credits.routing import CreditsExhaustedError
from services.onboarding.goal_prerequisites import (
    GOAL_ADD_FEATURE,
    GOAL_DEPLOY_SERVICE,
    check_goal_prerequisites,
)
from services.pdlc.alert_rules import DEFAULT_ALERT_RULES_PATH, DEFAULT_RUNBOOK_PATH
from services.pdlc.blueprint_composer import compose_blueprint
from services.pdlc.cluster_job_service import (
    ClusterAgentError,
    build_ephemeral_sandbox_job_spec,
    enqueue_cluster_job,
    enqueue_ephemeral_sandbox_check_job,
)
from services.pdlc.env_presets import apply_env_preset, seed_default_environments_for_app
from services.pdlc.ha_guardrails import ADVISORY_CODE_MULTI_REPLICA
from services.pdlc.k8s_manifest_renderer import (
    LOCAL_CLUSTER_WEBHOOK_HOST,
    SECRET_SYNC_EXTERNAL_SECRETS,
    derive_server_egress_hosts,
    render_environment_manifests,
)
from services.pdlc.living_spec import (
    TicketContext,
    compile_living_spec,
    living_spec_file_path,
    register_living_spec_deliverable,
    render_living_spec,
)
from services.pdlc.release_state import build_traceability_artifact_checks, verify_releasable_readiness
from services.pdlc.scorecard import build_verification_scorecard
from services.pdlc.timeline import build_change_timeline
from services.pdlc.workflow_sandbox import maybe_enqueue_cluster_sandbox_check

AGENT_ROOT = Path(__file__).resolve().parents[2] / "services" / "cluster-agent"
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from agent.config import AgentConfig  # noqa: E402
from agent.k8s_applier import K8sJobApplier, SecretNotAllowedError  # noqa: E402

DIGEST_OK = "sha256:" + ("a" * 64)
IMAGE_OK = f"ghcr.io/acme/sandbox-runner@{DIGEST_OK}"
COMMIT_OK = "f" * 40


class _FakeRedisPipeline:
    def __init__(self, store: dict[str, list[tuple[str, float]]]) -> None:
        self._store, self._ops = store, []

    def zremrangebyscore(self, key: str, lo: float, hi: float):
        self._ops.append(("zrem", (key, lo, hi)))
        return self

    def zcard(self, key: str):
        self._ops.append(("zcard", (key,)))
        return self

    def zrange(self, key: str, start: int, stop: int, withscores: bool = False):
        self._ops.append(("zrange", (key, start, stop, withscores)))
        return self

    def zadd(self, key: str, mapping: dict[str, float]):
        self._ops.append(("zadd", (key, mapping)))
        return self

    def expire(self, key: str, ttl: int):
        self._ops.append(("expire", (key, ttl)))
        return self

    def execute(self) -> list:
        out = []
        for op, args in self._ops:
            if op == "zrem":
                key, lo, hi = args
                self._store[key] = [(m, s) for m, s in self._store.get(key, []) if not (lo <= s <= hi)]
                out.append(0)
            elif op == "zcard":
                out.append(len(self._store.get(args[0], [])))
            elif op == "zrange":
                out.append(sorted(self._store.get(args[0], []), key=lambda x: x[1])[:1])
            elif op == "zadd":
                bucket = self._store.setdefault(args[0], [])
                bucket.extend(args[1].items())
                out.append(len(args[1]))
            else:
                out.append(True)
        return out


class _FakeRedis:
    def __init__(self) -> None:
        self._store: dict[str, list[tuple[str, float]]] = {}

    def pipeline(self) -> _FakeRedisPipeline:
        return _FakeRedisPipeline(self._store)


def _seed_ws_and_owner(db, *, webhook_secret: str | None = None):
    key = f"wskey_{uuid4().hex[:12]}"
    ws = Workspace(
        id=uuid4(), name=f"W3 WS {uuid4().hex[:6]}", slug=f"w3-{uuid4().hex[:8]}",
        webhook_key=key, is_active=True, settings={"webhook_secret": webhook_secret} if webhook_secret else {},
    )
    db.add(ws)
    db.flush()
    uid = uuid4().hex[:8]
    owner = User(username=f"owner_{uid}", clerk_user_id=f"clk_owner_{uid}", email=f"owner_{uid}@example.test", name="Owner")
    db.add(owner)
    db.flush()
    db.add(WorkspaceMember(workspace_id=ws.id, user_id=owner.id, role="owner"))
    db.flush()
    return ws, owner


def _sign_hmac(secret: str, payload: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def _make_webhook_client() -> TestClient:
    app = FastAPI()
    app.include_router(webhooks_api.router)

    def _override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    return TestClient(app)


@pytest.fixture(autouse=True)
def _deliverables_table_guard():
    created = False
    with SessionLocal() as db:
        if db.bind is not None and not sa_inspect(db.bind).has_table("deliverables"):
            _ensure_deliverables_table(db)
            created = True
    try:
        yield
    finally:
        if created:
            with SessionLocal() as db:
                db.execute(text("DROP TABLE IF EXISTS deliverables CASCADE"))
                db.commit()


def _ensure_deliverables_table(db) -> None:
    if db.bind is not None and not sa_inspect(db.bind).has_table("deliverables"):
        db.execute(text(
            "CREATE TABLE IF NOT EXISTS deliverables ("
            "id UUID PRIMARY KEY DEFAULT gen_random_uuid(), "
            "workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE, "
            "source_type VARCHAR(30) NOT NULL, source_id VARCHAR(255) NULL, "
            "agent_id INTEGER NULL, agent_name VARCHAR(100) NULL, "
            "artifact_type VARCHAR(30) NOT NULL, title VARCHAR(255) NOT NULL, "
            "summary VARCHAR(500) NULL, storage_type VARCHAR(20) NOT NULL DEFAULT 'workspace', "
            "file_path VARCHAR(1024) NOT NULL, file_name VARCHAR(255) NULL, "
            "file_type VARCHAR(50) NULL, file_size_bytes BIGINT NULL, "
            "preview_url VARCHAR(1024) NULL, preview_type VARCHAR(30) NULL, "
            "extra JSONB NOT NULL DEFAULT '{}'::jsonb, status VARCHAR(20) NOT NULL DEFAULT 'ready', "
            "created_by_user_id INTEGER NULL, deleted_at TIMESTAMPTZ NULL, "
            "created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"
        ))
        db.execute(text(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_deliverables_ws_path_active "
            "ON deliverables (workspace_id, file_path) WHERE deleted_at IS NULL"
        ))
        db.commit()


def _seed_locked_spec(db, ws_id: UUID, user_id: int, repo: str) -> UUID:
    _ensure_deliverables_table(db)
    card = {
        "type": "grill_me_card@1",
        "card_id": f"gm_{uuid4().hex[:8]}",
        "title": "Shipment webhook notifier",
        "context": "Notify ops on shipment",
        "locked": True,
        "answered_at": datetime.now(timezone.utc).isoformat(),
        "questions": [{
            "id": "q1",
            "prompt": "Trigger event?",
            "options": [
                {"id": "o1", "label": "shipment.received"},
                {"id": "o2", "label": "shipment.delayed"},
            ],
        }],
        "answers": [{"question_id": "q1", "selected_option_ids": ["o1"]}],
    }
    spec = compile_living_spec(card, TicketContext(ticket_id=7, title="Notify ops", repo=repo), ceremony_tier="L2")
    did = register_living_spec_deliverable(
        db, ws_id, spec, living_spec_file_path(spec.spec_id, spec.version),
        user_id=user_id, storage_type="inline", inline_markdown=render_living_spec(spec),
    )
    return UUID(str(did))


def _seed_online_agent(db, ws_id: UUID, *, sandbox_ns: str | None = "automatos-sandbox") -> PdlcClusterAgent:
    ed_pub = base64.b64encode(ed25519.Ed25519PrivateKey.generate().public_key().public_bytes_raw()).decode("ascii")
    x_pub = base64.b64encode(x25519.X25519PrivateKey.generate().public_key().public_bytes_raw()).decode("ascii")
    agent = PdlcClusterAgent(
        workspace_id=ws_id, name="Sandbox Cluster", cluster_slug=f"k3s-{uuid4().hex[:6]}",
        allowed_namespaces=["acme-dev", "acme-stg", "acme-prod"], sandbox_namespace=sandbox_ns,
        managed_secret_names=["acme-prod-webhook-secret"], key_id="k1-test",
        agent_public_key_ed25519=ed_pub, secret_encryption_public_key_x25519=x_pub,
        status=CLUSTER_STATUS_ONLINE, capabilities=["deploy", "sync_secret", "rollback", "ephemeral_sandbox"],
    )
    db.add(agent)
    db.flush()
    return agent


# =============================================================================
# US-301 — Workspace Webhook Defense-in-Depth Parity & Server-Derived Egress
# =============================================================================


def test_us301_workspace_webhook_hmac_rate_limit_and_budget_parity(monkeypatch):
    secret = "whsec_w3_hmac_test_secret"
    with SessionLocal() as db:
        ws_signed, _ = _seed_ws_and_owner(db, webhook_secret=secret)
        ws_nosecret, _ = _seed_ws_and_owner(db, webhook_secret=None)
        signed_key, nosecret_key = ws_signed.webhook_key, ws_nosecret.webhook_key
        db.commit()

    client = _make_webhook_client()
    fake_redis = _FakeRedis()
    monkeypatch.setattr(webhook_signatures, "_workspace_webhook_rate_store", RateLimitStore(lambda: fake_redis))
    monkeypatch.setattr(config, "WORKSPACE_WEBHOOK_REQUIRE_HMAC", True)
    monkeypatch.setattr(config, "WORKSPACE_WEBHOOK_RATE_LIMIT_PER_MINUTE", 2)
    monkeypatch.setattr(config, "WEBHOOK_SECRET", None)
    monkeypatch.setattr(webhooks_api, "route_inbound", _async_ok)
    monkeypatch.setattr(webhooks_api, "record_inbound_activity", _async_ok)

    payload = json.dumps({"text": "ping"}).encode("utf-8")

    # Fail closed 401 when REQUIRE_HMAC=True and workspace has no secret
    assert client.post(
        f"/api/webhooks/ws/{nosecret_key}", content=payload, headers={"content-type": "application/json"},
    ).status_code == 401

    # Fail closed 401 on missing or invalid HMAC signature
    assert client.post(
        f"/api/webhooks/ws/{signed_key}", content=payload, headers={"content-type": "application/json"},
    ).status_code == 401
    assert client.post(
        f"/api/webhooks/ws/{signed_key}",
        content=payload,
        headers={"content-type": "application/json", "X-Automatos-Signature-256": "sha256=" + ("0" * 64)},
    ).status_code == 401

    # Valid X-Automatos-Signature-256 and X-Webhook-Signature-256 succeed up to rate limit
    sig = _sign_hmac(secret, payload)
    r1 = client.post(
        f"/api/webhooks/ws/{signed_key}",
        content=payload,
        headers={"content-type": "application/json", "X-Automatos-Signature-256": sig},
    )
    assert r1.status_code == 200 and r1.json()["status"] == "ok"

    r2 = client.post(
        f"/api/webhooks/ws/{signed_key}",
        content=payload,
        headers={"content-type": "application/json", "X-Webhook-Signature-256": sig},
    )
    assert r2.status_code == 200

    # 3rd request in same minute trips per-workspace rate limit -> 429 + Retry-After
    r3 = client.post(
        f"/api/webhooks/ws/{signed_key}",
        content=payload,
        headers={"content-type": "application/json", "X-Automatos-Signature-256": sig},
    )
    assert r3.status_code == 429 and "retry-after" in {k.lower() for k in r3.headers}

    # Budget / credit parity -> 402 when spending limit or SaaS credits are exhausted
    monkeypatch.setattr(webhook_signatures, "_workspace_webhook_rate_store", RateLimitStore(lambda: _FakeRedis()))

    def _raise_budget(*_a, **_kw):
        raise BudgetExceededError("Monthly spending limit reached")

    monkeypatch.setattr(webhook_signatures, "before_budgeted_call", _raise_budget)
    r_budget = client.post(
        f"/api/webhooks/ws/{signed_key}",
        content=payload,
        headers={"content-type": "application/json", "X-Automatos-Signature-256": sig},
    )
    assert r_budget.status_code == 402

    from services.budgets.errors import BudgetCheckUnavailableError

    monkeypatch.setattr(
        webhook_signatures, "before_budgeted_call",
        lambda *_a, **_kw: (_ for _ in ()).throw(BudgetCheckUnavailableError("DB unavailable")),
    )
    assert client.post(
        f"/api/webhooks/ws/{signed_key}",
        content=payload,
        headers={"content-type": "application/json", "X-Automatos-Signature-256": sig},
    ).status_code == 503

    monkeypatch.setattr(webhook_signatures, "before_budgeted_call", lambda *_a, **_kw: None)
    saas_caps = SimpleNamespace(**{**editions.current().__dict__, "billing": True})
    monkeypatch.setattr(editions, "current", lambda: saas_caps)

    # Active UserApiKey must NOT bypass 402 when own_keys_readable() is False
    with SessionLocal() as db:
        ws_row = db.query(Workspace).filter(Workspace.webhook_key == signed_key).one()
        db.add(UserApiKey(workspace_id=ws_row.id, provider="openrouter", encrypted_key="enc_stale", is_active=True))
        ws_bad_sec, _ = _seed_ws_and_owner(db, webhook_secret=None)
        ws_bad_sec.settings = {"webhook_secret": 12345}
        bad_sec_key = ws_bad_sec.webhook_key
        db.commit()

    assert client.post(
        f"/api/webhooks/ws/{bad_sec_key}",
        content=payload,
        headers={"content-type": "application/json", "X-Automatos-Signature-256": sig},
    ).status_code == 401

    monkeypatch.setattr(key_resolver, "own_keys_readable", lambda: False)
    monkeypatch.setattr(webhook_signatures, "before_platform_call", lambda *_a, **_kw: (_ for _ in ()).throw(CreditsExhaustedError()))
    assert client.post(
        f"/api/webhooks/ws/{signed_key}",
        content=payload,
        headers={"content-type": "application/json", "X-Automatos-Signature-256": sig},
    ).status_code == 402


async def _async_ok(*_a, **_kw):
    return {"status": "ok"}


def test_us301_server_derived_notification_allowed_hosts_and_ssrf_guardrail(monkeypatch):
    # SaaS derives strictly from config.AUTOMATOS_PUBLIC_WEBHOOK_HOST
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "AUTOMATOS_PUBLIC_WEBHOOK_HOST", "https://hooks.automatos.app")

    dev_files = render_environment_manifests(
        app_slug="factory-sim", workspace_slug="acme", env_name="dev", namespace="factory-sim-dev",
        guardrail_mode=GUARDRAIL_SANDBOX, replicas=1, image_ref=IMAGE_OK,
        secret_sync_mode=SECRET_SYNC_EXTERNAL_SECRETS,
    )
    dev_cm = yaml.safe_load(dev_files["configmap.yaml"])
    assert dev_cm["data"]["EMAIL_MODE"] == "sandbox"
    assert dev_cm["data"]["NOTIFICATION_ALLOWED_HOSTS"] == ""

    prod_files = render_environment_manifests(
        app_slug="factory-sim", workspace_slug="acme", env_name="prod", namespace="factory-sim-prod",
        guardrail_mode=GUARDRAIL_LIVE, replicas=2, image_ref=IMAGE_OK,
        secret_sync_mode=SECRET_SYNC_EXTERNAL_SECRETS,
    )
    prod_cm = yaml.safe_load(prod_files["configmap.yaml"])
    prod_np = yaml.safe_load(prod_files["networkpolicy.yaml"])
    assert prod_cm["data"]["NOTIFICATION_ALLOWED_HOSTS"] == "hooks.automatos.app"
    assert prod_np["metadata"]["annotations"]["automatos.ai/allowed-egress-hosts"] == "hooks.automatos.app"

    # Local/Enterprise falls back to cluster-internal service DNS (destination-restricted port 8000, NOT open 443)
    monkeypatch.setattr(config, "AUTOMATOS_PUBLIC_WEBHOOK_HOST", "")
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    assert derive_server_egress_hosts(GUARDRAIL_ALLOWLIST) == [LOCAL_CLUSTER_WEBHOOK_HOST]
    stg_files = render_environment_manifests(
        app_slug="factory-sim", workspace_slug="acme", env_name="stg", namespace="factory-sim-stg",
        guardrail_mode=GUARDRAIL_ALLOWLIST, replicas=1, image_ref=IMAGE_OK,
        secret_sync_mode=SECRET_SYNC_EXTERNAL_SECRETS,
    )
    assert yaml.safe_load(stg_files["configmap.yaml"])["data"]["NOTIFICATION_ALLOWED_HOSTS"] == LOCAL_CLUSTER_WEBHOOK_HOST
    stg_np = yaml.safe_load(stg_files["networkpolicy.yaml"])
    non_dns_rules = [r for r in stg_np["spec"]["egress"] if all(p["port"] != 53 for p in r.get("ports", []))]
    assert len(non_dns_rules) == 1
    assert non_dns_rules[0]["ports"] == [{"protocol": "TCP", "port": 8000}]
    assert non_dns_rules[0]["to"][0]["namespaceSelector"]["matchLabels"]["kubernetes.io/metadata.name"] == "automatos"
    assert non_dns_rules[0]["to"][0]["podSelector"]["matchLabels"]["app.kubernetes.io/name"] == "automatos-api"

    # Blueprint YAML + approval card include explicit ssrf_no_redirect & server-derived allowed_webhook_host
    monkeypatch.setattr(config, "AUTOMATOS_PUBLIC_WEBHOOK_HOST", "https://hooks.automatos.app")
    with SessionLocal() as db:
        ws, owner = _seed_ws_and_owner(db)
        app = PdlcApp(
            workspace_id=ws.id, name="Factory Sim", repository="acme/factory-sim",
            default_branch="main", image_repository="ghcr.io/acme/factory-sim",
        )
        db.add(app)
        db.flush()
        seed_default_environments_for_app(db, ws.id, app)
        spec_id = _seed_locked_spec(db, ws.id, owner.id, app.repository)
        res = compose_blueprint(
            db, ws.id, app=app, spec_deliverable_id=spec_id, source_run_id=None,
            trigger_event="shipment.received", webhook_profile="ddef_hmac",
            connector_action="composio.gmail.gmail_send_email", stg_allowlist=["qa@acme.test"],
            actor_id=owner.id,
        )
        bp_doc = yaml.safe_load(res.blueprint.blueprint_yaml)
        assert bp_doc["guardrails"]["ssrf_no_redirect"] is True
        assert bp_doc["guardrails"]["allowed_webhook_host"] == "hooks.automatos.app"
        assert res.approval_card["guardrails"]["ssrf_no_redirect"] is True
        assert res.approval_card["guardrails"]["allowed_webhook_host"] == "hooks.automatos.app"
        db.commit()


# =============================================================================
# US-302 — Typed SANDBOX_RUNNER_URL & Isolated Cluster Agent Ephemeral Sandbox
# =============================================================================


def test_us302_typed_sandbox_runner_url_config_and_goal_readiness(monkeypatch):
    assert hasattr(config, "SANDBOX_RUNNER_URL") and isinstance(config.SANDBOX_RUNNER_URL, str)
    surface = json.loads(
        (Path(__file__).resolve().parents[1] / "reports" / "config-surface.json").read_text(encoding="utf-8")
    )["settings"]
    assert "SANDBOX_RUNNER_URL" in surface
    assert "WORKSPACE_WEBHOOK_REQUIRE_HMAC" in surface
    assert "WORKSPACE_WEBHOOK_RATE_LIMIT_PER_MINUTE" in surface

    # Verify zero os.getenv outside config.py in modified Wave 3 service modules
    orch = Path(__file__).resolve().parents[1]
    for rel in (
        "api/webhook_signatures.py",
        "services/onboarding/goal_prerequisites.py",
        "services/pdlc/workflow_sandbox.py",
        "services/pdlc/cluster_job_service.py",
        "services/pdlc/ha_guardrails.py",
    ):
        tree = ast.parse((orch / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("getenv", "environ"):
                pytest.fail(f"Forbidden os.{node.attr} usage in {rel}")

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    for attr in ("SANDBOX_RUNNER_URL", "SANDBOX_K8S_RUNNER_URL", "SANDBOX_LOCAL_RUNNER_URL", "SANDBOX_AGENTCORE_RUNTIME_ARN"):
        monkeypatch.setattr(config, attr, "")

    with SessionLocal() as db:
        ws, _ = _seed_ws_and_owner(db)
        db.commit()
        res_missing = check_goal_prerequisites(db, ws.id, GOAL_ADD_FEATURE)
        codes = [a["code"] for a in res_missing["readiness_advisories"]]
        assert "sandbox_runner_missing" in codes

        # Setting SANDBOX_RUNNER_URL clears the advisory
        monkeypatch.setattr(config, "SANDBOX_RUNNER_URL", "https://sandbox.automatos.internal")
        res_hosted = check_goal_prerequisites(db, ws.id, GOAL_DEPLOY_SERVICE)
        assert res_hosted["readiness_advisories"] == []

        # Clearing SANDBOX_RUNNER_URL + connecting online Cluster Agent with sandbox_namespace also clears it
        monkeypatch.setattr(config, "SANDBOX_RUNNER_URL", "")
        _seed_online_agent(db, ws.id, sandbox_ns="automatos-sandbox")
        db.commit()
        res_cluster = check_goal_prerequisites(db, ws.id, GOAL_ADD_FEATURE)
        assert res_cluster["readiness_advisories"] == []


def test_us302_ephemeral_sandbox_isolation_and_secret_rejection(monkeypatch):
    for attr in ("SANDBOX_RUNNER_URL", "SANDBOX_K8S_RUNNER_URL", "SANDBOX_LOCAL_RUNNER_URL", "SANDBOX_AGENTCORE_RUNTIME_ARN"):
        monkeypatch.setattr(config, attr, "")

    with SessionLocal() as db:
        ws, owner = _seed_ws_and_owner(db)
        agent = _seed_online_agent(db, ws.id, sandbox_ns="automatos-sandbox")
        db.commit()

        # Fallback dispatches strictly into agent.sandbox_namespace with hardened zero-Secret spec
        job = maybe_enqueue_cluster_sandbox_check(
            db, ws.id, image_ref=IMAGE_OK, command=["pytest", "-q"], actor_id=owner.id,
        )
        assert job is not None
        assert job.job_type == CLUSTER_JOB_TYPE_EPHEMERAL_SANDBOX_CHECK
        assert job.target_namespace == "automatos-sandbox"
        job_spec = job.signed_envelope["payload"]["job_spec"]
        pod_spec = job_spec["spec"]["template"]["spec"]
        assert pod_spec["automountServiceAccountToken"] is False
        c_sc = pod_spec["containers"][0]["securityContext"]
        assert c_sc["runAsNonRoot"] is True and c_sc["readOnlyRootFilesystem"] is True
        assert c_sc["allowPrivilegeEscalation"] is False and c_sc["capabilities"]["drop"] == ["ALL"]
        assert "volumes" not in pod_spec and "envFrom" not in pod_spec["containers"][0]

        # Rejects dev / stg / prod target namespaces
        for bad_ns in ("acme-dev", "acme-stg", "acme-prod"):
            with pytest.raises(ClusterAgentError) as exc_info:
                enqueue_ephemeral_sandbox_check_job(
                    db, ws.id, agent=agent, target_namespace=bad_ns, image_ref=IMAGE_OK, command=["pytest"],
                )
            assert exc_info.value.status_code == 403

        # Rejects unpinned image tag
        with pytest.raises(ClusterAgentError):
            enqueue_ephemeral_sandbox_check_job(
                db, ws.id, agent=agent, target_namespace="automatos-sandbox",
                image_ref="ghcr.io/acme/sandbox-runner:latest", command=["pytest"],
            )

        # Control-plane rejects missing job_spec, secretKeyRef, ephemeralContainers, imagePullSecrets, malformed entries
        for bad_payload in (
            {"command": ["pytest"]},
            {"job_spec": "not-a-mapping"},
        ):
            with pytest.raises(ClusterAgentError) as exc_info:
                enqueue_cluster_job(
                    db, ws.id, agent=agent, job_type=CLUSTER_JOB_TYPE_EPHEMERAL_SANDBOX_CHECK,
                    target_namespace="automatos-sandbox", payload=bad_payload,
                )
            assert exc_info.value.status_code == 422

        for spec_mut in (
            lambda s: s["spec"]["template"]["spec"]["containers"][0].__setitem__(
                "env", [{"name": "LEAK", "valueFrom": {"secretKeyRef": {"name": "prod-secret", "key": "k"}}}]
            ),
            lambda s: s["spec"]["template"]["spec"].__setitem__("ephemeralContainers", [{"name": "dbg", "image": IMAGE_OK}]),
            lambda s: s["spec"]["template"]["spec"].__setitem__("imagePullSecrets", [{"name": "regcred"}]),
            lambda s: s["spec"]["template"]["spec"]["containers"].append("not-a-dict"),
        ):
            bad_spec = build_ephemeral_sandbox_job_spec(
                job_name="sbx-bad", namespace="automatos-sandbox", image_ref=IMAGE_OK, command=["pytest"],
            )
            spec_mut(bad_spec)
            with pytest.raises(ClusterAgentError) as exc_info:
                enqueue_cluster_job(
                    db, ws.id, agent=agent, job_type=CLUSTER_JOB_TYPE_EPHEMERAL_SANDBOX_CHECK,
                    target_namespace="automatos-sandbox", payload={"job_spec": bad_spec},
                )
            assert exc_info.value.status_code == 422
        db.commit()

    # Cluster Agent local k8s_applier defense-in-depth rejects ALL secret mount vectors
    fake_k8s = MagicMock()
    fake_k8s.run_sandbox_job.return_value = {"exit_code": 0}
    applier = K8sJobApplier(
        AgentConfig(
            control_plane_url="https://api.automatos.app",
            cluster_slug="k3s-test",
            bootstrap_token="bt_unused",
            allowed_namespaces=("acme-dev", "acme-stg", "acme-prod"),
            managed_secret_names=("acme-prod-webhook-secret",),
            sandbox_namespace="automatos-sandbox",
        ),
        fake_k8s,
        {},
    )
    base_spec = build_ephemeral_sandbox_job_spec(
        job_name="sbx-clean", namespace="automatos-sandbox", image_ref=IMAGE_OK, command=["pytest"],
    )
    ok_res = applier.apply_job({
        "job_type": "ephemeral_sandbox_check",
        "target_namespace": "automatos-sandbox",
        "payload": {"job_spec": base_spec},
    })
    assert ok_res.status == "succeeded"

    for mutator in (
        lambda s: s["spec"]["template"]["spec"]["containers"][0].setdefault("envFrom", []).append(
            {"secretRef": {"name": "prod-secret"}}
        ),
        lambda s: s["spec"]["template"]["spec"]["containers"][0].setdefault("env", []).append(
            {"name": "TOKEN", "valueFrom": {"secretKeyRef": {"name": "prod-secret", "key": "v"}}}
        ),
        lambda s: s["spec"]["template"]["spec"].setdefault("volumes", []).append(
            {"name": "s", "secret": {"secretName": "prod-secret"}}
        ),
        lambda s: s["spec"]["template"]["spec"].setdefault("volumes", []).append(
            {"name": "p", "projected": {"sources": [{"secret": {"name": "prod-secret"}}]}}
        ),
    ):
        tampered = json.loads(json.dumps(base_spec))
        mutator(tampered)
        with pytest.raises(SecretNotAllowedError):
            applier.apply_job({
                "job_type": "ephemeral_sandbox_check",
                "target_namespace": "automatos-sandbox",
                "payload": {"job_spec": tampered},
            })


# =============================================================================
# US-303 — Multi-Replica Shared-State Guardrails & Day-2 Traceability Closure
# =============================================================================


def test_us303_multi_replica_advisory_traceability_and_timeline_learnings():
    with SessionLocal() as db:
        ws, owner = _seed_ws_and_owner(db)
        app = PdlcApp(
            workspace_id=ws.id,
            name="HA Notifier",
            repository="acme/ha-notifier",
            default_branch="main",
            level=PDLC_LEVEL_CHECKABLE,
            image_repository="ghcr.io/acme/ha-notifier",
            runbook_path=DEFAULT_RUNBOOK_PATH,
            alert_rules_path=DEFAULT_ALERT_RULES_PATH,
            detected_config={"in_memory_dedup": True},
        )
        db.add(app)
        db.flush()
        apply_env_preset(db, ws.id, app, preset="three_stage_k8s", actor_id=owner.id)
        spec_id = _seed_locked_spec(db, ws.id, owner.id, app.repository)
        wf = WorkflowDefinition(workspace_id=ws.id, name="take-ticket-to-merge", title="Take ticket", latest_version=1)
        db.add(wf)
        db.flush()
        db.add(WorkflowVersion(definition_id=wf.id, version=1, source="name: take-ticket-to-merge\nsteps: []\n", digest="1" * 64))
        run = WorkflowRun(
            workspace_id=ws.id, definition_id=wf.id, version=1,
            title="HA shipment alerts", about="HA test", state="finished", started_by=owner.id,
            facts={"app_id": str(app.id), "repo": app.repository, "pull": 9},
        )
        db.add(run)
        db.flush()

        # 1. Multi-replica advisory on blueprint + scorecard when replicas > 1 without shared state
        composed = compose_blueprint(
            db, ws.id, app=app, spec_deliverable_id=spec_id, source_run_id=run.id,
            trigger_event="shipment.received", webhook_profile="ddef_hmac",
            connector_action="composio.gmail.gmail_send_email", stg_allowlist=["ops@acme.test"],
            actor_id=owner.id,
        )
        bp_doc = yaml.safe_load(composed.blueprint.blueprint_yaml)
        ha_guard = bp_doc["guardrails"]["multi_replica_shared_state"]
        assert ha_guard["replicas"] == 2
        assert "redis" in ha_guard["recommended_backends"]
        assert "X-Ddef-Delivery-Id" in ha_guard["recommended_dedup_headers"]

        sc_warn = build_verification_scorecard(db, ws.id, run, app=app)
        assert ADVISORY_CODE_MULTI_REPLICA in sc_warn["warnings"]
        assert any(a["code"] == ADVISORY_CODE_MULTI_REPLICA for a in sc_warn["advisories"])

        # Explicit in_memory_dedup=True keeps warning even when general state_backend=postgres is set
        app.detected_config = {"state_backend": "postgres", "in_memory_dedup": True}
        db.flush()
        sc_mixed = build_verification_scorecard(db, ws.id, run, app=app)
        assert ADVISORY_CODE_MULTI_REPLICA in sc_mixed["warnings"]

        # Declaring Redis shared state clears the advisory
        app.detected_config = {"shared_state_backend": "redis"}
        db.flush()
        sc_clean = build_verification_scorecard(db, ws.id, run, app=app)
        assert ADVISORY_CODE_MULTI_REPLICA not in sc_clean["warnings"]

        # 2. Traceability checks summary for docs/runbook.md & ops/alerts.yml
        trace_summary = build_traceability_artifact_checks(
            app, {"passed": True, "skipped": False, "runbook_found": True, "rules_checked": 3},
        )
        assert trace_summary["verified"] is True
        assert trace_summary["runbook_path"] == "docs/runbook.md"
        assert trace_summary["alert_rules_path"] == "ops/alerts.yml"
        rel_check = verify_releasable_readiness(db, ws.id, app_id=app.id, actor_id=owner.id)
        assert rel_check["checks"]["traceability_configured"] is True

        # 3. Compound Learnings items surfaced cleanly on change_timeline@1
        learning = PdlcCompoundLearning(
            workspace_id=ws.id, app_id=app.id, source_run_id=run.id,
            fingerprint="b" * 64, kind="invariant",
            title="Use Redis or Postgres dedup for multi-replica prod deployments",
            statement="Back webhook dedup state with Redis/Postgres when replicas > 1.",
            target_artifact="AGENTS.md", provenance={}, evidence_summary="Verified in prod",
            confidence=0.95, severity="major", stage_b1_decision="ACCEPT",
            decision="ACCEPT", reason_code="accepted", explanation="HA invariant",
        )
        db.add(learning)
        db.commit()

        tl = build_change_timeline(db, ws.id, run)
        learnings_stage = next(s for s in tl["stages"] if s["key"] == "learnings")
        assert learnings_stage["count"] == 1
        assert learnings_stage["href"] == f"/pdlc/changes/{run.id}#learnings"
        assert len(learnings_stage["items"]) == 1
        item = learnings_stage["items"][0]
        assert item["id"] == str(learning.id)
        assert item["title"] == learning.title
        assert item["kind"] == "invariant"
        assert item["href"] == f"/pdlc?tab=compound&learning={learning.id}"

        sanitized = sanitize_change_timeline({**tl, "overall_status": "rolled_back"})
        assert sanitized is not None and sanitized["overall_status"] == "rolled_back"
        san_learn = next(s for s in sanitized["stages"] if s["key"] == "learnings")
        assert len(san_learn["items"]) == 1 and san_learn["items"][0]["href"] == item["href"]


def test_us303_verify_traceable_endpoint_returns_traceability_checks(monkeypatch):
    with SessionLocal() as db:
        ws, owner = _seed_ws_and_owner(db)
        app = PdlcApp(
            workspace_id=ws.id, name="Trace App", repository="acme/trace-app",
            default_branch="main", level=PDLC_LEVEL_CHECKABLE,
            runbook_path=DEFAULT_RUNBOOK_PATH, alert_rules_path=DEFAULT_ALERT_RULES_PATH,
        )
        db.add(app)
        db.commit()
        ws_id, app_id = ws.id, app.id
        owner_snap = SimpleNamespace(clerk_user_id=owner.clerk_user_id, email=owner.email)

    async def _fake_alert_check(*_a, **_kw):
        return {
            "outcome": "passed", "passed": True, "skipped": False, "commit": COMMIT_OK,
            "rules_checked": 2, "tests_run": 1, "runbook_found": True,
            "log": "ok", "why": "", "config_fingerprint": "",
        }

    monkeypatch.setattr(pdlc_apps, "execute_alert_rules_check", _fake_alert_check)
    fast = FastAPI()
    fast.include_router(pdlc_apps.router)
    fast.dependency_overrides[get_db] = lambda: (yield from _yield_session())
    fast.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=ws_id,
        user=UserContext(id=owner_snap.clerk_user_id, clerk_user_id=owner_snap.clerk_user_id, email=owner_snap.email),
        auth_type="clerk",
    )
    res = TestClient(fast).post(f"/api/v1/pdlc/apps/{app_id}/verify-traceable", json={"commit": COMMIT_OK})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["verified"] is True and body["promoted"] is True
    assert body["traceability_checks"]["verified"] is True
    assert body["traceability_checks"]["runbook_path"] == "docs/runbook.md"
    assert body["traceability_checks"]["alert_rules_path"] == "ops/alerts.yml"


def _yield_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
