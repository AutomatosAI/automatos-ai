"""PRD-321 Wave 3B (US-303): After — auto-linking incidents to recent releases, manual link/unlink, and one-click context."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from api.pdlc_changes import router as pdlc_changes_router
from api.pdlc_releases import router as pdlc_releases_router
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import SessionLocal, get_db
from core.models.approval_grants import SUBJECT_WORKFLOW_STEP, ApprovalGrant, GrantStatus
from core.models.change_proposals import ChangeProposal
from core.models.core import BoardTask, Chat, User
from core.models.pdlc_apps import PDLC_LEVEL_RELEASABLE, PdlcApp
from core.models.pdlc_releases import (
    INCIDENT_LINK_KIND_AUTO,
    INCIDENT_LINK_KIND_MANUAL,
    RELEASE_STATUS_AWAITING_APPROVAL,
    RELEASE_STATUS_PENDING,
    RELEASE_STATUS_RELEASED,
    PdlcIncidentLink,
    PdlcRelease,
)
from core.models.rooms import (
    CHAT_KIND_ROOM,
    MEMBER_ROLE_MEMBER,
    ROOM_KIND_PRODUCT,
    ChatMember,
)
from core.models.workspaces import Workspace
from core.workspaces.audit import AuditLog
from core.workspaces.models import WorkspaceMember
from services.changes import states
from services.dashboards.telemetry import alert_handoff
from services.dashboards.telemetry.threshold_alerts import ThresholdRule
from services.pdlc.incident_links import (
    auto_link_incident_to_recent_releases,
    try_auto_link_incident,
)
from services.pdlc.prove_pr import PullRequestMetadata, start_prove_pr_run
from services.rooms import kind_rooms
from services.rooms.kinds import KindAgents
from services.workflow_engine import cards

COMMIT_1 = "11223344556677889900aabbccddeeff11223344"
COMMIT_2 = "aabbccddeeff00112233445566778899aabbccdd"
DIGEST_1 = "sha256:" + ("1234567890abcdef" * 4)
DIGEST_2 = "sha256:" + ("abcdef1234567890" * 4)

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


def _seed_ws_with_release(
    db,
    *,
    app_name: str = "Billing API",
    repo: str = "acme/billing-service",
    service_labels=None,
    commit: str = COMMIT_1,
    digest: str = DIGEST_1,
    released_hours_ago: float = 2.0,
    with_source_run: bool = True,
):
    ws = Workspace(
        id=uuid4(),
        name="PDLC Incident WS",
        slug=f"pdlc-inc-{uuid4().hex[:8]}",
        owner_id=1,
        settings={"pdlc_enabled": True},
    )
    uid = int(uuid4().int % 600_000) + 200_000
    owner = User(
        id=uid,
        clerk_user_id=f"uinc_{uid}",
        email=f"owner.{uid}@example.com",
        username=f"owner_inc_{uid}",
        name="Alice OnCall",
        is_active=True,
    )
    db.add(owner)
    ws.owner_id = owner.id
    db.add(ws)
    db.flush()
    db.add(WorkspaceMember(workspace_id=ws.id, user_id=owner.id, role="owner", is_active=True))

    app = PdlcApp(
        workspace_id=ws.id,
        name=app_name,
        repository=repo,
        folder=".",
        default_branch="main",
        check_command="pytest -q",
        level=PDLC_LEVEL_RELEASABLE,
        service_labels=list(service_labels if service_labels is not None else ["billing-api", "payments"]),
    )
    db.add(app)
    db.flush()

    source_run = None
    if with_source_run:
        meta = PullRequestMetadata(
            repo=repo,
            pull=77,
            commit=commit,
            branch="main",
            is_fork=False,
            pr_url=f"https://github.com/{repo}/pull/77",
            authors=("dev1",),
        )
        source_run = start_prove_pr_run(
            db, ws.id, actor_id=owner.id, created_by=owner.clerk_user_id, app=app, meta=meta,
        )
        source_run.record = {
            **(source_run.record or {}),
            "steps": {
                "check": {
                    "state": "done",
                    "answer": {"outcome": "passed", "passed": True, "tests_run": 48, "failed_count": 0},
                },
            },
        }
        grant = ApprovalGrant(
            workspace_id=ws.id,
            subject_type=SUBJECT_WORKFLOW_STEP,
            subject_id=f"{source_run.id}:approve-flexible:1",
            status=GrantStatus.GRANTED.value,
            granted_by=f"user:{owner.id}",
            granted_at=datetime.now(timezone.utc),
            details={"sort": cards.APPROVAL, "step": "approve-flexible", "answered_by": owner.id},
        )
        db.add(grant)
        db.flush()

    task = BoardTask(workspace_id=ws.id, title="Release change ticket", status="done")
    db.add(task)
    db.flush()
    proposal = ChangeProposal(
        workspace_id=ws.id,
        task_id=task.id,
        executor_id="prod-k8s",
        state=states.VERIFIED,
        asked={"template": "rollout-digest", "resource": "deployment/billing"},
        history=[],
        signatures=[{"name": "Alice OnCall", "keyid": "k1"}],
    )
    db.add(proposal)
    db.flush()

    released_at = datetime.now(timezone.utc) - timedelta(hours=released_hours_ago)
    release = PdlcRelease(
        workspace_id=ws.id,
        app_id=app.id,
        source_run_id=source_run.id if source_run else None,
        change_proposal_id=proposal.id,
        commit_sha=commit,
        image_digest=digest,
        image_ref=f"ghcr.io/{repo}@{digest}",
        provenance_verified=True,
        provenance_summary={"verified": True, "digest": digest, "commit": commit},
        status=RELEASE_STATUS_RELEASED,
        released_by=owner.id,
        released_at=released_at,
    )
    db.add(release)
    db.flush()
    return ws, owner, app, source_run, release


def _make_client(ws_id, user_info: SimpleNamespace, role: str = "owner") -> TestClient:
    app = FastAPI()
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


# ── 1. Automatic matching: label, app name, repo, commit, digest, window, isolation ──


def test_auto_link_matches_by_label_commit_digest_and_respects_24h_and_workspace_boundaries():
    with SessionLocal() as db:
        ws, owner, app, _, rel_recent = _seed_ws_with_release(db, released_hours_ago=2.0)
        # Stale release (30h ago) for same app -> must NOT match 24h window!
        rel_old = PdlcRelease(
            workspace_id=ws.id,
            app_id=app.id,
            commit_sha=COMMIT_2,
            image_digest=DIGEST_2,
            provenance_verified=True,
            status=RELEASE_STATUS_RELEASED,
            released_by=owner.id,
            released_at=datetime.now(timezone.utc) - timedelta(hours=30),
        )
        db.add(rel_old)
        # Other workspace release with same labels -> must NOT match!
        ws_other, _, _, _, rel_other = _seed_ws_with_release(db, released_hours_ago=1.0, with_source_run=False)
        room_label = Chat(workspace_id=ws.id, user_id=owner.id, kind=CHAT_KIND_ROOM, room_kind="automatos.war-room/incident", title="Label incident")
        room_commit = Chat(workspace_id=ws.id, user_id=owner.id, kind=CHAT_KIND_ROOM, room_kind="automatos.war-room/incident", title="Commit incident")
        room_digest = Chat(workspace_id=ws.id, user_id=owner.id, kind=CHAT_KIND_ROOM, room_kind="automatos.war-room/incident", title="Digest incident")
        room_unrelated = Chat(workspace_id=ws.id, user_id=owner.id, kind=CHAT_KIND_ROOM, room_kind="automatos.war-room/incident", title="Frontend CSS glitch")
        db.add_all([room_label, room_commit, room_digest, room_unrelated])
        db.flush()

        # 1. Service label match
        l1 = auto_link_incident_to_recent_releases(
            db, ws.id, incident_room_id=room_label.id, labels=("billing-api",),
        )
        assert [ln.release_id for ln in l1] == [rel_recent.id]
        assert l1[0].link_kind == INCIDENT_LINK_KIND_AUTO
        assert l1[0].match_reason.startswith("service_label:")

        # Idempotent re-run creates 0 duplicates
        l1_again = auto_link_incident_to_recent_releases(
            db, ws.id, incident_room_id=room_label.id, labels=("billing-api",),
        )
        assert l1_again == []

        # 2. Commit 12-char prefix match
        l2 = auto_link_incident_to_recent_releases(
            db, ws.id, incident_room_id=room_commit.id, text_signals=(f"Regression at {COMMIT_1[:12]}",),
        )
        assert [ln.release_id for ln in l2] == [rel_recent.id]
        assert l2[0].match_reason == f"commit:{COMMIT_1[:12]}"

        # 3. Exact image digest match
        l3 = auto_link_incident_to_recent_releases(
            db, ws.id, incident_room_id=room_digest.id, text_signals=(f"Image {DIGEST_1} crashing",),
        )
        assert [ln.release_id for ln in l3] == [rel_recent.id]
        assert l3[0].match_reason.startswith("image_digest:")

        # 4. Unrelated text matches nothing
        l4 = auto_link_incident_to_recent_releases(
            db, ws.id, incident_room_id=room_unrelated.id, text_signals=("Frontend CSS glitch",),
        )
        assert l4 == []

        # 5. Stale 30h release & other workspace release were never linked
        assert db.query(PdlcIncidentLink).filter(PdlcIncidentLink.release_id == rel_old.id).count() == 0
        assert db.query(PdlcIncidentLink).filter(PdlcIncidentLink.release_id == rel_other.id).count() == 0
        db.commit()


# ── 2. Hook integration: kind_rooms.make_room & alert_handoff ────────────────


def test_war_room_creation_and_alert_handoff_auto_link_recent_release(monkeypatch):
    with SessionLocal() as db:
        ws, owner, _, _, release = _seed_ws_with_release(db, released_hours_ago=1.0)
        db.commit()

        # Patch kind_rooms.kind_of & kind_agents so make_room works without module installation
        fake_spec = SimpleNamespace(
            kind="automatos.war-room/incident",
            module_id="automatos.war-room",
            auto=False,
        )
        monkeypatch.setattr(kind_rooms, "kind_of", lambda _db, _ws, _rk: fake_spec)
        monkeypatch.setattr(kind_rooms, "kind_agents", lambda _db, _ws, _k, **kw: KindAgents(agents=(), left_out=()))

        made = kind_rooms.make_room(
            db,
            workspace_id=ws.id,
            creator_id=owner.id,
            title="Incident: billing-api 5xx spike",
            room_kind="automatos.war-room/incident",
            members=(),
        )
        room_links = db.query(PdlcIncidentLink).filter(
            PdlcIncidentLink.workspace_id == ws.id,
            PdlcIncidentLink.incident_room_id == made.room.id,
        ).all()
        assert len(room_links) == 1
        assert room_links[0].release_id == release.id
        assert room_links[0].link_kind == INCIDENT_LINK_KIND_AUTO

        # Alert handoff board task auto-linking
        rule = ThresholdRule(
            workspace_id=ws.id,
            dashboard_id=uuid4(),
            feed_key="billing-api",
            query='rate(http_errors_total{service="billing-api"}[5m])',
            op="gt",
            value=0.05,
            for_seconds=60,
            severity="critical",
            on_fire="create_task",
            summary="High 5xx rate on billing-api",
            token_budget_cap=20000,
        )
        res = alert_handoff.open_or_reuse_alert_task(
            db, workspace_id=ws.id, feed_row=None, rule=rule, handoff={"feed_key": "billing-api"},
        )
        db.commit()
        assert res.task_id is not None
        task_links = db.query(PdlcIncidentLink).filter(
            PdlcIncidentLink.workspace_id == ws.id,
            PdlcIncidentLink.incident_task_id == res.task_id,
        ).all()
        assert len(task_links) == 1
        assert task_links[0].release_id == release.id


def test_try_auto_link_is_fail_safe(monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("transient db blip")

    monkeypatch.setattr("services.pdlc.incident_links.auto_link_incident_to_recent_releases", _boom)
    assert try_auto_link_incident(None, uuid4(), incident_room_id=uuid4(), text_signals=("billing-api",)) == []


def test_try_auto_link_savepoint_prevents_outer_transaction_poisoning(monkeypatch):
    """Finding 5: SQL failure inside try_auto_link_incident must NOT poison outer transaction."""
    with SessionLocal() as db:
        ws, owner, _, _, _ = _seed_ws_with_release(db, released_hours_ago=1.0, with_source_run=False)
        db.commit()

        def _sql_error(session, *args, **kwargs):
            session.execute(text("SELECT * FROM table_that_definitely_does_not_exist_w3b"))
            return []

        monkeypatch.setattr("services.pdlc.incident_links.auto_link_incident_to_recent_releases", _sql_error)
        res = try_auto_link_incident(db, ws.id, incident_room_id=uuid4(), text_signals=("billing-api",))
        assert res == []
        # Outer transaction must remain usable (not InFailedSqlTransaction)!
        assert db.execute(text("SELECT 1")).scalar() == 1


def test_auto_link_skips_unapplied_releases_and_avoids_url_or_substring_false_positives():
    """Finding 6: pending/awaiting_approval releases and URL path / partial tokens must NOT auto-link."""
    with SessionLocal() as db:
        ws, owner, app, _, rel_released = _seed_ws_with_release(db, released_hours_ago=1.0, with_source_run=False)
        # Never-applied releases (released_at=None, status=pending / awaiting_approval)
        rel_pending = PdlcRelease(
            workspace_id=ws.id, app_id=app.id, commit_sha=COMMIT_2, image_digest=DIGEST_2,
            provenance_verified=True, status=RELEASE_STATUS_PENDING, released_by=owner.id, released_at=None,
        )
        rel_await = PdlcRelease(
            workspace_id=ws.id, app_id=app.id, commit_sha=COMMIT_2, image_digest=DIGEST_2,
            provenance_verified=True, status=RELEASE_STATUS_AWAITING_APPROVAL, released_by=owner.id, released_at=None,
        )
        db.add_all([rel_pending, rel_await])
        room_fp1 = Chat(workspace_id=ws.id, user_id=owner.id, kind=CHAT_KIND_ROOM, room_kind="automatos.war-room/incident", title="URL check")
        room_fp2 = Chat(workspace_id=ws.id, user_id=owner.id, kind=CHAT_KIND_ROOM, room_kind="automatos.war-room/incident", title="Partial token")
        room_real = Chat(workspace_id=ws.id, user_id=owner.id, kind=CHAT_KIND_ROOM, room_kind="automatos.war-room/incident", title="Real billing-api outage")
        db.add_all([room_fp1, room_fp2, room_real])
        db.flush()

        # URL path segment must NOT false-positive match repo_short "billing-service"
        assert auto_link_incident_to_recent_releases(
            db, ws.id, incident_room_id=room_fp1.id,
            text_signals=("See https://docs.example.com/billing-service/runbook for info",),
        ) == []
        # Hyphenated superset token must NOT false-positive match "billing-api"
        assert auto_link_incident_to_recent_releases(
            db, ws.id, incident_room_id=room_fp2.id,
            text_signals=("Outage in internal-billing-api-v2 proxy",),
        ) == []
        # Real match links ONLY the released release, NEVER pending or awaiting_approval!
        matched = auto_link_incident_to_recent_releases(
            db, ws.id, incident_room_id=room_real.id, text_signals=("Real billing-api outage",),
        )
        assert [ln.release_id for ln in matched] == [rel_released.id]
        db.commit()


# ── 3. Explicit link/unlink routes, cross-workspace isolation, one-click context, Change Proof ──


def test_manual_link_unlink_routes_context_and_change_proof_surface():
    with SessionLocal() as db:
        ws, owner, app, source_run, release = _seed_ws_with_release(db, released_hours_ago=1.0)
        ws2, owner2, _, _, release2 = _seed_ws_with_release(db, released_hours_ago=1.0, with_source_run=False)
        room = Chat(workspace_id=ws.id, user_id=owner.id, kind=CHAT_KIND_ROOM, room_kind="automatos.war-room/incident", title="Checkout outage")
        room2 = Chat(workspace_id=ws2.id, user_id=owner2.id, kind=CHAT_KIND_ROOM, room_kind="automatos.war-room/incident", title="Other WS room")
        task = BoardTask(workspace_id=ws.id, title="Investigate checkout latency", status="in_progress")
        task2 = BoardTask(workspace_id=ws2.id, title="Other WS task", status="inbox")
        db.add_all([room, room2, task, task2])
        db.commit()
        rel_id, rel2_id = release.id, release2.id
        room_id, room2_id, task_id, task2_id = room.id, room2.id, task.id, task2.id
        source_run_id = source_run.id
        ws_id = ws.id
        owner_info = SimpleNamespace(
            id=owner.id, clerk_user_id=owner.clerk_user_id, email=owner.email, name=owner.name, system_role="user",
        )

    client = _make_client(ws_id, owner_info, role="owner")

    # Cross-workspace rejections
    assert client.post(f"/api/v1/pdlc/releases/{rel2_id}/incidents", json={"incident_room_id": str(room_id)}).status_code == 404
    assert client.post(f"/api/v1/pdlc/releases/{rel_id}/incidents", json={"incident_room_id": str(room2_id)}).status_code == 404
    assert client.post(f"/api/v1/pdlc/releases/{rel_id}/incidents", json={"incident_task_id": task2_id}).status_code == 404
    assert client.get("/api/v1/pdlc/incidents/context", params={"room_id": str(room2_id)}).status_code == 404
    assert client.get("/api/v1/pdlc/incidents/context", params={"task_id": task2_id}).status_code == 404

    # Dual-target (both room and task in one call) rejected with 400 (Finding 7)
    assert client.post(
        f"/api/v1/pdlc/releases/{rel_id}/incidents",
        json={"incident_room_id": str(room_id), "incident_task_id": task_id},
    ).status_code == 400

    # Link room manually
    r1 = client.post(
        f"/api/v1/pdlc/releases/{rel_id}/incidents",
        json={"incident_room_id": str(room_id), "match_reason": "Triggered right after rollout"},
    )
    assert r1.status_code == 201, r1.text
    assert r1.json()["created"] is True
    link_id = r1.json()["link"]["link_id"]
    assert r1.json()["link"]["link_kind"] == INCIDENT_LINK_KIND_MANUAL
    assert r1.json()["link"]["room_title"] == "Checkout outage"

    # Duplicate manual link is idempotent (created=False, same link_id)
    r1_dup = client.post(
        f"/api/v1/pdlc/releases/{rel_id}/incidents",
        json={"incident_room_id": str(room_id)},
    )
    assert r1_dup.status_code == 201
    assert r1_dup.json()["created"] is False
    assert r1_dup.json()["link"]["link_id"] == link_id

    # Link ticket manually
    r2 = client.post(
        f"/api/v1/pdlc/releases/{rel_id}/incidents",
        json={"incident_task_id": task_id, "match_reason": "Linked from incident board"},
    )
    assert r2.status_code == 201
    assert r2.json()["created"] is True

    # One-click Change Proof context for room & ticket
    ctx_room = client.get("/api/v1/pdlc/incidents/context", params={"room_id": str(room_id)})
    assert ctx_room.status_code == 200, ctx_room.text
    items = ctx_room.json()["items"]
    assert len(items) == 1
    ctx_item = items[0]
    assert ctx_item["run_id"] == str(source_run_id)
    assert ctx_item["change_proof_url"] == f"/pdlc/changes/{source_run_id}"
    assert ctx_item["app_name"] == "Billing API"
    assert ctx_item["commit_sha"] == COMMIT_1
    assert ctx_item["image_digest"] == DIGEST_1
    assert ctx_item["release_status"] == RELEASE_STATUS_RELEASED
    assert ctx_item["approved_by"] == ["Alice OnCall"]
    assert ctx_item["signed_by"] == ["Alice OnCall"]
    assert ctx_item["tests_summary"]["tests_run"] == 48
    assert ctx_item["tests_summary"]["passed"] is True

    ctx_task = client.get("/api/v1/pdlc/incidents/context", params={"task_id": task_id})
    assert ctx_task.status_code == 200
    assert len(ctx_task.json()["items"]) == 1
    assert ctx_task.json()["items"][0]["change_proof_url"] == f"/pdlc/changes/{source_run_id}"

    # Change Proof view surfaces releases + incidents on the source PR run!
    proof_resp = client.get(f"/api/v1/pdlc/changes/{source_run_id}", params={"check_latest": "false"})
    assert proof_resp.status_code == 200, proof_resp.text
    proof = proof_resp.json()
    assert len(proof["releases"]) == 1
    assert proof["provenance"]["verified"] is True
    assert len(proof["incidents"]) == 2
    assert {i["room_title"] or i["task_title"] for i in proof["incidents"]} == {
        "Checkout outage", "Investigate checkout latency",
    }

    # Unlink room & verify audit rows
    del_resp = client.delete(f"/api/v1/pdlc/releases/{rel_id}/incidents/{link_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    # Room context is now empty
    assert client.get("/api/v1/pdlc/incidents/context", params={"room_id": str(room_id)}).json()["items"] == []

    with SessionLocal() as db:
        actions = {
            row.action
            for row in db.query(AuditLog)
            .filter(AuditLog.workspace_id == ws_id, AuditLog.resource_type == "pdlc_release")
            .all()
        }
        assert "pdlc_release:incident_linked" in actions
        assert "pdlc_release:incident_unlinked" in actions


def test_private_room_idor_and_product_room_rejected_with_404():
    """Finding 3: non-member editors get 404 (never 403) for private rooms; product rooms always 404."""
    with SessionLocal() as db:
        ws, owner, _, _, release = _seed_ws_with_release(db, released_hours_ago=1.0, with_source_run=False)
        uid_ed = int(uuid4().int % 600_000) + 300_000
        outsider = User(
            id=uid_ed, clerk_user_id=f"ued_{uid_ed}", email=f"ed.{uid_ed}@example.com",
            username=f"ed_inc_{uid_ed}", name="Bob Editor", is_active=True,
        )
        db.add(outsider)
        db.flush()
        db.add(WorkspaceMember(workspace_id=ws.id, user_id=outsider.id, role="editor", is_active=True))

        private_room = Chat(
            workspace_id=ws.id, user_id=owner.id, kind=CHAT_KIND_ROOM,
            room_kind="automatos.war-room/incident", title="Secret Security Incident",
        )
        product_room = Chat(
            workspace_id=ws.id, user_id=owner.id, kind=CHAT_KIND_ROOM,
            room_kind=ROOM_KIND_PRODUCT, title="Customer Product Room",
        )
        db.add_all([private_room, product_room])
        db.flush()
        db.add(ChatMember(
            chat_id=private_room.id, workspace_id=ws.id, user_id=owner.id, role=MEMBER_ROLE_MEMBER,
        ))
        db.commit()
        ws_id, rel_id = ws.id, release.id
        priv_id, prod_id = private_room.id, product_room.id
        owner_info = SimpleNamespace(
            id=owner.id, clerk_user_id=owner.clerk_user_id, email=owner.email, name=owner.name, system_role="user",
        )
        outsider_info = SimpleNamespace(
            id=outsider.id, clerk_user_id=outsider.clerk_user_id, email=outsider.email, name=outsider.name, system_role="user",
        )

    owner_client = _make_client(ws_id, owner_info, role="owner")
    outsider_client = _make_client(ws_id, outsider_info, role="editor")

    # Product room is 404 even for workspace owner!
    assert owner_client.post(f"/api/v1/pdlc/releases/{rel_id}/incidents", json={"incident_room_id": str(prod_id)}).status_code == 404
    assert owner_client.get("/api/v1/pdlc/incidents/context", params={"room_id": str(prod_id)}).status_code == 404

    # Non-member editor gets 404 (not 403) when trying to link or read context of private room!
    assert outsider_client.post(f"/api/v1/pdlc/releases/{rel_id}/incidents", json={"incident_room_id": str(priv_id)}).status_code == 404
    assert outsider_client.get("/api/v1/pdlc/incidents/context", params={"room_id": str(priv_id)}).status_code == 404

    # Owner links private room, then non-member editor STILL gets 404 on context & DELETE!
    linked = owner_client.post(f"/api/v1/pdlc/releases/{rel_id}/incidents", json={"incident_room_id": str(priv_id)})
    assert linked.status_code == 201
    link_id = linked.json()["link"]["link_id"]
    assert outsider_client.get("/api/v1/pdlc/incidents/context", params={"room_id": str(priv_id)}).status_code == 404
    assert outsider_client.delete(f"/api/v1/pdlc/releases/{rel_id}/incidents/{link_id}").status_code == 404

    # Once editor joins the room as an active member, context + unlink succeed!
    with SessionLocal() as db:
        db.add(ChatMember(
            chat_id=priv_id, workspace_id=ws_id, user_id=outsider_info.id, role=MEMBER_ROLE_MEMBER,
        ))
        db.commit()
    assert outsider_client.get("/api/v1/pdlc/incidents/context", params={"room_id": str(priv_id)}).status_code == 200
    assert outsider_client.delete(f"/api/v1/pdlc/releases/{rel_id}/incidents/{link_id}").status_code == 200
