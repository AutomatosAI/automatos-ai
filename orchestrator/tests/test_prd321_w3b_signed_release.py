"""PRD-321 Wave 3B (US-302): Signed release via PRD-316 Executor, ``release-a-build`` workflow, and releasable gate."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from api.pdlc_apps import router as pdlc_apps_router
from api.pdlc_changes import router as pdlc_changes_router
from api.pdlc_releases import router as pdlc_releases_router
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import SessionLocal, get_db
from core.models.approval_grants import SUBJECT_CHANGE_PROPOSAL, ApprovalGrant, GrantStatus
from core.models.change_proposals import ChangeExecutor, ChangeProposal
from core.models.core import BoardTask, User
from core.models.pdlc_apps import (
    PDLC_LEVEL_CHECKABLE,
    PDLC_LEVEL_CONNECTED,
    PDLC_LEVEL_RELEASABLE,
    PDLC_LEVEL_TRACEABLE,
    PROVENANCE_MODE_COSIGN_KEY,
    PROVENANCE_MODE_GITHUB_ATTESTATIONS,
    PdlcApp,
)
from core.models.pdlc_releases import (
    RELEASE_STATUS_AWAITING_APPROVAL,
    RELEASE_STATUS_FAILED,
    RELEASE_STATUS_PENDING,
    RELEASE_STATUS_RELEASED,
    RELEASE_STATUS_RELEASING,
    RELEASE_STATUS_ROLLED_BACK,
    PdlcRelease,
)
from core.models.sdk_api_keys import SdkApiKey
from core.models.workflow_definitions import FINISHED, WorkflowRun
from core.models.workspaces import Workspace
from core.workspaces.audit import AuditLog
from core.workspaces.models import WorkspaceMember
from services.changes import states
from services.changes.hello import digest_of
from services.pdlc.change_proof import build_change_proof
from services.pdlc.prove_pr import PROVE_PR_WORKFLOW_NAME, PullRequestMetadata, start_prove_pr_run
from services.pdlc.release_build import (
    RELEASE_BUILD_NAME,
    RELEASE_BUILD_WORKFLOW_YAML,
    already_release_change,
    do_release_change,
    start_release_build_run,
    take_back_release_change,
)
from services.workflow_engine import store
from services.workflow_engine.checks import CATALOGUE
from services.workflow_engine.checks.base import Call, CheckFailed, NotMade, NotYet
from services.workflow_engine.format import parse
from services.workflow_engine.picture import draw

COMMIT_A = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
COMMIT_B = "b2c3d4e5f60718293a4b5c6d7e8f901234567890"
DIGEST_A = "sha256:" + ("0123456789abcdef" * 4)
DIGEST_B = "sha256:" + ("fedcba9876543210" * 4)
IMAGE_REPO = "ghcr.io/acme/billing"
IMAGE_REF_A = f"{IMAGE_REPO}@{DIGEST_A}"
EXECUTOR_NAME = "prod-k8s-eu"
TEMPLATE_NAME = "rollout-digest"
RESOURCE_NAME = "deployment/billing-api"

_CREATE_NOTIFICATIONS_SQL = """
CREATE TABLE IF NOT EXISTS notifications (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
    event_type VARCHAR(50) NOT NULL,
    title VARCHAR(255) NOT NULL,
    message TEXT,
    link_type VARCHAR(30),
    link_id TEXT,
    agent_id INTEGER,
    agent_name VARCHAR(100),
    status VARCHAR(20) NOT NULL DEFAULT 'ok',
    read_at TIMESTAMPTZ,
    dismissed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
)
"""


@pytest.fixture(scope="module", autouse=True)
def _ensure_notifications_table():
    with SessionLocal() as db:
        db.execute(text(_CREATE_NOTIFICATIONS_SQL))
        db.commit()


def _executor_hello(
    *,
    executor_id: str = EXECUTOR_NAME,
    template_name: str = TEMPLATE_NAME,
    digest_param: str = "digest",
    digest_pattern: str = r"^sha256:[0-9a-f]{64}$",
    extra_params: Optional[List[Dict[str, Any]]] = None,
    resource_name: str = RESOURCE_NAME,
) -> Dict[str, Any]:
    params: List[Dict[str, Any]] = [
        {"name": digest_param, "type": "string", "pattern": digest_pattern, "max_length": 256},
    ]
    if extra_params:
        params.extend(extra_params)
    return {
        "schema": "automatos.executor-hello.v1",
        "executor_id": executor_id,
        "paused": False,
        "max_grant_ttl_seconds": 3600,
        "high_risk_approvers": 2,
        "approver_keys": [
            {"keyid": "kid-1", "subject": "user:1", "max_risk": "high", "templates": ["*"]},
        ],
        "templates": [
            {
                "name": template_name,
                "adapter": "gitops",
                "risk": "medium",
                "resources": [resource_name],
                "path_globs": ["deploy/billing.yaml"],
                "params": params,
                "pass_if": {"ops": ["lt", "lte", "eq"], "threshold_min": "0", "threshold_max": "5"},
                "window_seconds": {"min": 60, "max": 3600},
            }
        ],
    }


def _seed_workspace(
    db,
    *,
    multi_person: bool = False,
    app_level: str = PDLC_LEVEL_TRACEABLE,
    with_executor: bool = True,
    digest_field: str = "digest",
    digest_pattern: str = r"^sha256:[0-9a-f]{64}$",
    extra_params: Optional[List[Dict[str, Any]]] = None,
):
    ws = Workspace(
        id=uuid4(),
        name="PDLC W3B WS",
        slug=f"pdlc-w3b-{uuid4().hex[:8]}",
        owner_id=1,
        settings={"pdlc_enabled": True},
    )
    base = int(uuid4().int % 600_000) + 100_000
    role_map = {"owner": "owner", "editor": "editor", "viewer": "viewer"} if multi_person else {"owner": "owner"}
    users: Dict[str, User] = {}
    for idx, label in enumerate(role_map):
        user = User(
            id=base + idx,
            clerk_user_id=f"u3b_{base + idx}",
            email=f"{label}.{base}@example.com",
            username=f"{label}_w3b_{base}",
            name=label.capitalize(),
            is_active=True,
        )
        users[label] = user
        db.add(user)
    ws.owner_id = users["owner"].id
    db.add(ws)
    db.flush()
    for label, role in role_map.items():
        db.add(WorkspaceMember(workspace_id=ws.id, user_id=users[label].id, role=role, is_active=True))

    app = PdlcApp(
        workspace_id=ws.id,
        name="Billing Service",
        repository="acme/billing",
        folder=".",
        default_branch="main",
        check_command="pytest -q",
        level=app_level,
        image_repository=IMAGE_REPO,
        provenance_mode=PROVENANCE_MODE_GITHUB_ATTESTATIONS,
        release_executor_name=EXECUTOR_NAME,
        release_template_name=TEMPLATE_NAME,
        release_digest_field=digest_field,
        release_resource=RESOURCE_NAME,
        release_paths=["deploy/billing.yaml"],
        release_pass_if="lt 1",
        release_window_seconds=300,
        service_labels=["billing-api"],
    )
    db.add(app)
    db.flush()

    executor = None
    if with_executor:
        api_key = SdkApiKey(
            id=uuid4(),
            workspace_id=ws.id,
            name="Executor Key",
            key_hash=f"hash_{uuid4().hex}",
            key_prefix="ak_test",
            key_type="module",
            is_active=True,
            expires_at=datetime.now(timezone.utc) + timedelta(days=30),
        )
        db.add(api_key)
        db.flush()
        hello = _executor_hello(
            digest_param=digest_field,
            digest_pattern=digest_pattern,
            extra_params=extra_params,
        )
        executor = ChangeExecutor(
            workspace_id=ws.id,
            executor_id=EXECUTOR_NAME,
            api_key_id=api_key.id,
            hello=hello,
            hello_digest=digest_of(hello),
            last_seen_at=datetime.now(timezone.utc),
        )
        db.add(executor)
        db.flush()
    return ws, users, app, executor


def _make_client(ws_id: UUID, user_info: SimpleNamespace, role: str = "owner") -> TestClient:
    app = FastAPI()
    app.include_router(pdlc_apps_router)
    app.include_router(pdlc_changes_router)
    app.include_router(pdlc_releases_router)

    def _override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    def _override_ctx() -> RequestContext:
        return RequestContext(
            user=user_info,
            workspace_id=ws_id,
            auth_type="clerk",
        )

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_request_context_hybrid] = _override_ctx
    return TestClient(app)


def _user_info(user: User) -> SimpleNamespace:
    return SimpleNamespace(
        id=user.id, clerk_user_id=user.clerk_user_id, email=user.email, name=user.name, system_role="user",
    )


def _attach_verified_step(
    db,
    run: WorkflowRun,
    *,
    verified: bool = True,
    commit: str = COMMIT_A,
    digest: str = DIGEST_A,
    image_ref: str = IMAGE_REF_A,
    repo: str = "acme/billing",
    state: str = "done",
) -> None:
    record = dict(run.record or {})
    steps = dict(record.get("steps") or {})
    steps["verify-build"] = {
        "state": state,
        "answer": {
            "verified": verified,
            "mode": PROVENANCE_MODE_GITHUB_ATTESTATIONS,
            "repository": repo,
            "commit": commit,
            "digest": digest,
            "image_ref": image_ref,
            "workflow_ref": f"https://github.com/{repo}/.github/workflows/release.yml@refs/heads/main",
            "issuer": "https://token.actions.githubusercontent.com",
            "why": "",
        },
    }
    record["steps"] = steps
    run.record = record
    db.commit()


# ── 1. Workflow YAML & CheckSpec tests ───────────────────────────────────────


def test_release_a_build_yaml_parses_and_draws_with_zero_faults():
    parsed = parse(RELEASE_BUILD_WORKFLOW_YAML, CATALOGUE)
    assert parsed.body["name"] == RELEASE_BUILD_NAME
    assert [s["id"] for s in parsed.body["steps"]] == ["verify-build", "release"]
    picture = draw(parsed.body, CATALOGUE)
    assert len(picture["cards"]) == 2

    spec = CATALOGUE["pdlc.release-change"].spec
    assert spec.changes is True
    assert spec.signed is True
    assert set(spec.takes) == {"app", "commit", "digest", "image_ref", "source_run"}
    assert set(spec.gives) == {"release_id", "change", "digest", "signed_by", "status"}


# ── 2. Security Invariant tests on pdlc.release-change ───────────────────────


def test_release_change_refuses_unverified_or_mismatched_digest_and_commit():
    with SessionLocal() as db:
        ws, users, app, _ = _seed_workspace(db)
        run = start_release_build_run(
            db, ws.id, actor_id=users["owner"].id, created_by=users["owner"].clerk_user_id,
            digest=DIGEST_A, app=app, commit=COMMIT_A,
        )
        db.commit()
        run_id, ws_id, app_id = run.id, ws.id, app.id

    base_inputs = {
        "app": str(app_id),
        "commit": COMMIT_A,
        "digest": DIGEST_A,
        "image_ref": IMAGE_REF_A,
        "source_run": "none",
    }

    # 1. Missing verify-build step -> fail closed
    with pytest.raises(CheckFailed, match="no completed verify-build"):
        asyncio.run(do_release_change(Call(ws_id, run_id, "release", base_inputs, None)))

    # 2. verify-build verified=False -> fail closed
    with SessionLocal() as db:
        run = db.query(WorkflowRun).filter(WorkflowRun.id == run_id).first()
        _attach_verified_step(db, run, verified=False)
    with pytest.raises(CheckFailed, match="did not cryptographically verify"):
        asyncio.run(do_release_change(Call(ws_id, run_id, "release", base_inputs, None)))

    # 3. Mismatched digest (Executor must NEVER receive an unproved digest!)
    with SessionLocal() as db:
        run = db.query(WorkflowRun).filter(WorkflowRun.id == run_id).first()
        _attach_verified_step(db, run, verified=True, digest=DIGEST_A)
    with pytest.raises(CheckFailed, match="digest does not match"):
        asyncio.run(do_release_change(Call(ws_id, run_id, "release", {**base_inputs, "digest": DIGEST_B}, None)))

    # 4. Mismatched commit
    with pytest.raises(CheckFailed, match="commit does not match"):
        asyncio.run(do_release_change(Call(ws_id, run_id, "release", {**base_inputs, "commit": COMMIT_B}, None)))

    # 5. Mismatched repository on verify-build answer
    with SessionLocal() as db:
        run = db.query(WorkflowRun).filter(WorkflowRun.id == run_id).first()
        _attach_verified_step(db, run, verified=True, repo="evil/other")
    with pytest.raises(CheckFailed, match="repository"):
        asyncio.run(do_release_change(Call(ws_id, run_id, "release", base_inputs, None)))

    # Confirm zero ChangeProposals or PdlcReleases were created!
    with SessionLocal() as db:
        assert db.query(ChangeProposal).filter(ChangeProposal.workspace_id == ws_id).count() == 0
        assert db.query(PdlcRelease).filter(PdlcRelease.workspace_id == ws_id).count() == 0


# ── 3. End-to-end signed release lifecycle & app promotion ───────────────────


def test_signed_release_happy_path_syncs_states_and_promotes_app_to_releasable():
    with SessionLocal() as db:
        ws, users, app, _ = _seed_workspace(
            db,
            app_level=PDLC_LEVEL_TRACEABLE,
            digest_field="image_ref",
            digest_pattern=r"^ghcr\.io/.+@sha256:[0-9a-f]{64}$",
            extra_params=[{"name": "commit", "type": "string", "pattern": r"^[0-9a-f]{40}$", "max_length": 64}],
        )
        run = start_release_build_run(
            db, ws.id, actor_id=users["owner"].id, created_by=users["owner"].clerk_user_id,
            digest=DIGEST_A, app=app, commit=COMMIT_A,
        )
        _attach_verified_step(db, run, verified=True, commit=COMMIT_A, digest=DIGEST_A, image_ref=IMAGE_REF_A)
        ws_id, run_id, app_id = ws.id, run.id, app.id

    call = Call(
        ws_id,
        run_id,
        "release",
        {
            "app": str(app_id),
            "commit": COMMIT_A,
            "digest": DIGEST_A,
            "image_ref": IMAGE_REF_A,
            "source_run": "none",
        },
        None,
    )

    # First call creates PRD-316 ChangeProposal (REQUESTED) and PdlcRelease (pending) -> NotYet
    with pytest.raises(NotYet, match="Executor"):
        asyncio.run(do_release_change(call))

    # Retry call reuses the existing open ChangeProposal idempotently (Finding 7)
    with pytest.raises(NotYet, match="Executor"):
        asyncio.run(do_release_change(call))

    with SessionLocal() as db:
        assert db.query(ChangeProposal).filter(ChangeProposal.workspace_id == ws_id).count() == 1
        assert db.query(PdlcRelease).filter(PdlcRelease.release_run_id == run_id).count() == 1
        rel = db.query(PdlcRelease).filter(PdlcRelease.release_run_id == run_id).one()
        prop = db.query(ChangeProposal).filter(ChangeProposal.id == rel.change_proposal_id).one()
        assert rel.status == RELEASE_STATUS_PENDING
        assert rel.image_digest == DIGEST_A
        assert rel.image_ref == IMAGE_REF_A
        assert rel.provenance_verified is True
        assert prop.asked["params"] == {"image_ref": IMAGE_REF_A, "commit": COMMIT_A}
        assert prop.asked["resource"] == RESOURCE_NAME
        assert prop.asked["template"] == TEMPLATE_NAME

        # Transition proposal -> DRAFTED (with an open ApprovalGrant so settle() keeps it drafted)
        grant = ApprovalGrant(
            workspace_id=ws_id,
            subject_type=SUBJECT_CHANGE_PROPOSAL,
            subject_id=str(prop.id),
            status=GrantStatus.PENDING.value,
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
            details={},
        )
        db.add(grant)
        db.flush()
        prop.approval_grant_id = grant.id
        prop.state = states.DRAFTED
        db.commit()
        grant_id = grant.id

    with pytest.raises(NotYet, match="sign"):
        asyncio.run(already_release_change(call))
    with SessionLocal() as db:
        rel = db.query(PdlcRelease).filter(PdlcRelease.release_run_id == run_id).one()
        assert rel.status == RELEASE_STATUS_AWAITING_APPROVAL
        # Transition proposal -> SIGNED (with granted approval card)
        grant = db.query(ApprovalGrant).filter(ApprovalGrant.id == grant_id).one()
        grant.status = GrantStatus.GRANTED.value
        prop = db.query(ChangeProposal).filter(ChangeProposal.id == rel.change_proposal_id).one()
        prop.state = states.SIGNED
        prop.signatures = [{"name": "Owner", "keyid": "kid-1"}]
        db.commit()

    with pytest.raises(NotYet, match="signed"):
        asyncio.run(already_release_change(call))
    with SessionLocal() as db:
        rel = db.query(PdlcRelease).filter(PdlcRelease.release_run_id == run_id).one()
        assert rel.status == RELEASE_STATUS_RELEASING
        # Transition proposal -> VERIFIED
        prop = db.query(ChangeProposal).filter(ChangeProposal.id == rel.change_proposal_id).one()
        prop.state = states.VERIFIED
        db.commit()

    ans = asyncio.run(already_release_change(call))
    assert ans is not None
    assert ans["digest"] == DIGEST_A
    assert ans["signed_by"] == "Owner"
    assert ans["status"] == "verified"

    with SessionLocal() as db:
        rel = db.query(PdlcRelease).filter(PdlcRelease.release_run_id == run_id).one()
        refreshed_app = db.query(PdlcApp).filter(PdlcApp.id == app_id).one()
        assert rel.status == RELEASE_STATUS_RELEASED
        assert rel.released_at is not None
        assert refreshed_app.level == PDLC_LEVEL_RELEASABLE

        # Unified Change Proof includes provenance + releases + workflow_kind == release_build
        run = db.query(WorkflowRun).filter(WorkflowRun.id == run_id).one()
        proof = build_change_proof(db, ws_id, run, reader=None)
        assert proof["workflow_kind"] == "release_build"
        assert proof["provenance"]["verified"] is True
        assert proof["provenance"]["digest"] == DIGEST_A
        assert len(proof["releases"]) == 1
        assert proof["releases"][0]["status"] == RELEASE_STATUS_RELEASED
        assert proof["releases"][0]["signed_by"] == ["Owner"]


def test_rolled_back_proposal_syncs_rolled_back_at_and_raises_not_made():
    with SessionLocal() as db:
        ws, users, app, _ = _seed_workspace(db)
        run = start_release_build_run(
            db, ws.id, actor_id=users["owner"].id, created_by=users["owner"].clerk_user_id,
            digest=DIGEST_A, app=app, commit=COMMIT_A,
        )
        _attach_verified_step(db, run, verified=True)
        ws_id, run_id, app_id = ws.id, run.id, app.id

    call = Call(ws_id, run_id, "release", {
        "app": str(app_id), "commit": COMMIT_A, "digest": DIGEST_A, "image_ref": IMAGE_REF_A, "source_run": "none",
    }, None)
    with pytest.raises(NotYet):
        asyncio.run(do_release_change(call))

    with SessionLocal() as db:
        rel = db.query(PdlcRelease).filter(PdlcRelease.release_run_id == run_id).one()
        prop = db.query(ChangeProposal).filter(ChangeProposal.id == rel.change_proposal_id).one()
        prop.state = states.ROLLED_BACK
        prop.outcome_detail = "Health check spiked 5xx"
        db.commit()

    with pytest.raises(NotMade, match="rolled back"):
        asyncio.run(already_release_change(call))

    with SessionLocal() as db:
        rel = db.query(PdlcRelease).filter(PdlcRelease.release_run_id == run_id).one()
        assert rel.status == RELEASE_STATUS_ROLLED_BACK
        assert rel.rolled_back_at is not None


def test_take_back_release_change_declines_uncollected_proposal():
    with SessionLocal() as db:
        ws, users, app, _ = _seed_workspace(db)
        run = start_release_build_run(
            db, ws.id, actor_id=users["owner"].id, created_by=users["owner"].clerk_user_id,
            digest=DIGEST_A, app=app, commit=COMMIT_A,
        )
        _attach_verified_step(db, run, verified=True)
        ws_id, run_id, app_id = ws.id, run.id, app.id

    call = Call(ws_id, run_id, "release", {
        "app": str(app_id), "commit": COMMIT_A, "digest": DIGEST_A, "image_ref": IMAGE_REF_A, "source_run": "none",
    }, None)
    with pytest.raises(NotYet):
        asyncio.run(do_release_change(call))

    asyncio.run(take_back_release_change(call))
    with SessionLocal() as db:
        rel = db.query(PdlcRelease).filter(PdlcRelease.release_run_id == run_id).one()
        prop = db.query(ChangeProposal).filter(ChangeProposal.id == rel.change_proposal_id).one()
        assert prop.state == states.DECLINED
        assert rel.status == RELEASE_STATUS_FAILED


# ── 4. Routes: /changes/{run_id}/release, /verify-releasable, /rollback, US-307 ──


def test_routes_start_release_from_source_run_and_multi_person_confirmation():
    with SessionLocal() as db:
        ws, users, app, _ = _seed_workspace(db, multi_person=True)
        meta = PullRequestMetadata(
            repo="acme/billing", pull=42, commit=COMMIT_A, branch="main",
            is_fork=False, pr_url="https://github.com/acme/billing/pull/42", authors=("alice",),
        )
        # Seed and confirm prove-pull-request first (two people in workspace)
        with pytest.raises(Exception):
            start_prove_pr_run(
                db, ws.id, actor_id=users["owner"].id, created_by=users["owner"].clerk_user_id, app=app, meta=meta,
            )
        db.commit()
        prov_def = db.query(store.WorkflowDefinition).filter(
            store.WorkflowDefinition.workspace_id == ws.id,
            store.WorkflowDefinition.name == PROVE_PR_WORKFLOW_NAME,
        ).one()
        store.let_run(db, ws.id, prov_def.id, prov_def.latest_version, users["editor"].id)
        source_run = start_prove_pr_run(
            db, ws.id, actor_id=users["owner"].id, created_by=users["owner"].clerk_user_id, app=app, meta=meta,
        )
        # Mark source_run FINISHED with completed github-check proof step (Finding 2)
        source_run.state = FINISHED
        source_run.record = {
            **(source_run.record or {}),
            "steps": {"github-check": {"state": "done", "answer": {"conclusion": "success", "check_run_id": 1}}},
        }
        # Also create an unfinished source_run and an unproved FINISHED run to test Finding 2 rejections
        running_source = start_prove_pr_run(
            db, ws.id, actor_id=users["owner"].id, created_by=users["owner"].clerk_user_id, app=app, meta=meta,
        )
        unproved_source = start_prove_pr_run(
            db, ws.id, actor_id=users["owner"].id, created_by=users["owner"].clerk_user_id, app=app, meta=meta,
        )
        unproved_source.state = FINISHED
        unproved_source.record = {**(unproved_source.record or {}), "steps": {"check": {"state": "done"}}}
        no_commit_source = start_prove_pr_run(
            db, ws.id, actor_id=users["owner"].id, created_by=users["owner"].clerk_user_id, app=app, meta=meta,
        )
        no_commit_source.state = FINISHED
        no_commit_source.facts = {**dict(no_commit_source.facts or {}), "commit": ""}
        no_commit_source.record = {
            **(no_commit_source.record or {}),
            "steps": {"github-check": {"state": "done", "answer": {"conclusion": "success"}}},
        }
        db.commit()
        source_run_id, ws_id = source_run.id, ws.id
        running_id, unproved_id, no_commit_id = running_source.id, unproved_source.id, no_commit_source.id
        owner_info = _user_info(users["owner"])
        editor_id = users["editor"].id

    owner_client = _make_client(ws_id, owner_info, role="owner")

    # Finding 2: unfinished / unproved / empty-commit source runs are rejected (422)
    assert owner_client.post(f"/api/v1/pdlc/changes/{running_id}/release", json={"digest": DIGEST_A}).status_code == 422
    assert owner_client.post(f"/api/v1/pdlc/changes/{unproved_id}/release", json={"digest": DIGEST_A}).status_code == 422
    assert owner_client.post(
        f"/api/v1/pdlc/changes/{no_commit_id}/release", json={"digest": DIGEST_A, "commit": COMMIT_A},
    ).status_code == 422

    # First call in multi-person workspace triggers US-307 confirmation (409)
    r409 = owner_client.post(f"/api/v1/pdlc/changes/{source_run_id}/release", json={"digest": DIGEST_A})
    assert r409.status_code == 409, r409.text
    detail = r409.json()["detail"]
    assert detail["needs_confirmation"] is True

    # Status route exposes release_workflow awaiting confirmation
    st = owner_client.get("/api/v1/pdlc/changes/status")
    assert st.status_code == 200
    assert st.json()["release_workflow"]["installed"] is True
    assert st.json()["release_workflow"]["waits_for_confirmation"] is True

    # Second person confirms release-a-build workflow
    with SessionLocal() as db:
        store.let_run(db, ws_id, UUID(detail["definition_id"]), detail["version"], editor_id)
        db.commit()

    # Mismatched commit against source_run is rejected (422)
    bad = owner_client.post(
        f"/api/v1/pdlc/changes/{source_run_id}/release",
        json={"digest": DIGEST_A, "commit": COMMIT_B},
    )
    assert bad.status_code == 422

    # Valid call defaults app_id and commit from source_run and audits pdlc_release:started
    ok = owner_client.post(f"/api/v1/pdlc/changes/{source_run_id}/release", json={"digest": DIGEST_A})
    assert ok.status_code == 201, ok.text
    body = ok.json()
    assert body["workflow_kind"] == "release_build"
    assert body["commit"] == COMMIT_A

    with SessionLocal() as db:
        audit_row = db.query(AuditLog).filter(
            AuditLog.workspace_id == ws_id, AuditLog.action == "pdlc_release:started",
        ).first()
        assert audit_row is not None
        assert audit_row.details["source_run_id"] == str(source_run_id)
        assert audit_row.details["digest"] == DIGEST_A


def test_verify_releasable_route_and_rollback_linking():
    with SessionLocal() as db:
        ws, users, app, _ = _seed_workspace(db, app_level=PDLC_LEVEL_CHECKABLE, with_executor=True)
        ws2, users2, app2, _ = _seed_workspace(db, app_level=PDLC_LEVEL_CONNECTED, with_executor=False)
        ws_id, app_id, owner_info = ws.id, app.id, _user_info(users["owner"])
        ws2_id, app2_id, owner2_info = ws2.id, app2.id, _user_info(users2["owner"])
        db.commit()

    client = _make_client(ws_id, owner_info, role="owner")
    resp = client.post(f"/api/v1/pdlc/apps/{app_id}/verify-releasable")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["verified"] is True
    assert data["promoted"] is True
    assert data["app"]["level"] == PDLC_LEVEL_RELEASABLE

    with SessionLocal() as db:
        audit = db.query(AuditLog).filter(
            AuditLog.workspace_id == ws_id, AuditLog.action == "pdlc_app:releasable_verified",
        ).first()
        assert audit is not None and audit.details["verified"] is True

    # Fail closed on connected app without executor
    with SessionLocal() as db:
        app_conn = db.query(PdlcApp).filter(PdlcApp.id == app2_id).one()
        app_conn.provenance_mode = PROVENANCE_MODE_COSIGN_KEY
        app_conn.cosign_public_key_pem = None
        db.commit()
    client2 = _make_client(ws2_id, owner2_info, role="owner")
    r2 = client2.post(f"/api/v1/pdlc/apps/{app2_id}/verify-releasable")
    assert r2.status_code == 200
    assert r2.json()["verified"] is False
    assert r2.json()["promoted"] is False
    assert r2.json()["app"]["level"] == PDLC_LEVEL_CONNECTED
    assert len(r2.json()["reasons"]) >= 2

    # Test rollback linking + cross-workspace isolation + list/get release routes
    with SessionLocal() as db:
        task = BoardTask(workspace_id=ws_id, title="Release ticket", status="inbox")
        task2 = BoardTask(workspace_id=ws2_id, title="Other WS ticket", status="inbox")
        db.add_all([task, task2])
        db.flush()
        fwd_prop = ChangeProposal(
            workspace_id=ws_id, task_id=task.id, executor_id=EXECUTOR_NAME, state=states.VERIFIED,
            asked={"template": TEMPLATE_NAME, "resource": RESOURCE_NAME}, history=[], signatures=[{"name": "Owner"}],
        )
        rb_prop = ChangeProposal(
            workspace_id=ws_id, task_id=task.id, executor_id=EXECUTOR_NAME, state=states.VERIFIED,
            asked={"template": TEMPLATE_NAME, "resource": RESOURCE_NAME}, history=[], signatures=[{"name": "Owner"}],
        )
        other_ws_prop = ChangeProposal(
            workspace_id=ws2_id, task_id=task2.id, executor_id=EXECUTOR_NAME, state=states.VERIFIED,
            asked={"template": TEMPLATE_NAME, "resource": RESOURCE_NAME}, history=[], signatures=[],
        )
        db.add_all([fwd_prop, rb_prop, other_ws_prop])
        db.flush()
        rel = PdlcRelease(
            workspace_id=ws_id, app_id=app_id, change_proposal_id=fwd_prop.id,
            commit_sha=COMMIT_A, image_digest=DIGEST_A, image_ref=IMAGE_REF_A,
            provenance_verified=True, provenance_summary={"verified": True},
            status=RELEASE_STATUS_RELEASED, released_by=owner_info.id,
        )
        db.add(rel)
        db.commit()
        rel_id, fwd_id, rb_id, other_id = rel.id, fwd_prop.id, rb_prop.id, other_ws_prop.id

    # Cross-workspace rollback proposal rejected (404)
    assert client.post(f"/api/v1/pdlc/releases/{rel_id}/rollback", json={"rollback_proposal_id": str(other_id)}).status_code == 404
    # Self-proposal rejected (422)
    assert client.post(f"/api/v1/pdlc/releases/{rel_id}/rollback", json={"rollback_proposal_id": str(fwd_id)}).status_code == 422

    # Valid rollback proposal syncs status -> rolled_back and sets rolled_back_at
    rb_resp = client.post(f"/api/v1/pdlc/releases/{rel_id}/rollback", json={"rollback_proposal_id": str(rb_id)})
    assert rb_resp.status_code == 200, rb_resp.text
    rb_body = rb_resp.json()
    assert rb_body["status"] == RELEASE_STATUS_ROLLED_BACK
    assert rb_body["rolled_back_at"] is not None
    assert rb_body["rollback"]["id"] == str(rb_id)

    # List & Get routes work and respect filters
    listed = client.get("/api/v1/pdlc/releases", params={"app_id": str(app_id), "status": RELEASE_STATUS_ROLLED_BACK})
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    fetched = client.get(f"/api/v1/pdlc/releases/{rel_id}")
    assert fetched.status_code == 200
    assert fetched.json()["id"] == str(rel_id)

    # Audit log recorded pdlc_release:rollback_linked
    with SessionLocal() as db:
        rb_audit = db.query(AuditLog).filter(
            AuditLog.workspace_id == ws_id, AuditLog.action == "pdlc_release:rollback_linked",
        ).first()
        assert rb_audit is not None
        assert rb_audit.details["rollback_proposal_id"] == str(rb_id)
