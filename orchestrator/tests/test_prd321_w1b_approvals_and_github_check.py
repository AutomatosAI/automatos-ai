"""PRD-321 Wave 1B (US-107 & US-108): approval policy, GitHub account links, multi-person askers, and branch-scoped GitHub checks."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from uuid import uuid4

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.pdlc_apps import router as pdlc_apps_router
from api.pdlc_approvals import router as pdlc_approvals_router
from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.credentials.drivers.github_app import clear_token_cache
from core.database.database import get_db
from core.models.core import User
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_approvals import (
    APPROVAL_POLICY_FLEXIBLE,
    APPROVAL_POLICY_SEPARATE,
    APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE,
)
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowVersion
from core.models.workspaces import Workspace
from core.workspaces.audit import AuditLog
from core.workspaces.models import WorkspaceMember
from services.pdlc import approvals as pdlc_approvals_mod
from services.pdlc import github_checks as gh_checks_mod
from services.pdlc.approvals import set_approval_policy, upsert_user_github_link
from services.pdlc.github_checks import commit_check_name
from services.workflow_engine import answers, cards
from services.workflow_engine.checks import CATALOGUE
from services.workflow_engine.checks.base import Call, CheckFailed
from services.workspace_move.table_map import rule_for

COMMIT_A = "a" * 40
COMMIT_B = "b" * 40
OUR_APP_ID = 777001
OTHER_APP_ID = 999999


def _rsa_pem() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("utf-8")


def _seed_workspace_people(db):
    ws = Workspace(id=uuid4(), name="PDLC Auth WS", slug=f"pdlc-auth-{uuid4().hex[:8]}", owner_id=1)
    base = int(uuid4().int % 800_000) + 20_000
    people: Dict[str, User] = {}
    roles = {"admin": "admin", "alice": "editor", "bob": "editor", "carol": "admin", "viewer": "viewer"}
    for idx, (label, _role) in enumerate(roles.items()):
        u = User(
            id=base + idx,
            clerk_user_id=f"u_{base + idx}",
            email=f"{label}.{base}@example.com",
            username=f"{label}_{base}",
            is_active=True,
        )
        people[label] = u
        db.add(u)
    ws.owner_id = people["admin"].id
    db.add(ws)
    db.flush()
    for label, role in roles.items():
        db.add(WorkspaceMember(workspace_id=ws.id, user_id=people[label].id, role=role, is_active=True))
    db.commit()
    return ws, people


def _make_client(db, ws_id, user: User, role: str, *, include_apps: bool = False) -> TestClient:
    app = FastAPI()
    app.include_router(pdlc_approvals_router)
    if include_apps:
        app.include_router(pdlc_apps_router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        user=SimpleNamespace(id=user.id, clerk_user_id=f"u_{user.id}", email=user.email, system_role="user"),
        workspace_id=ws_id,
        auth_type="clerk",
    )
    return TestClient(app)


def _seed_workflow_run(db, ws_id, started_by: int, *, because: Dict[str, Any]):
    defn = WorkflowDefinition(
        id=uuid4(), workspace_id=ws_id, name=f"pdlc-proof-{uuid4().hex[:6]}", title="Prove PR", latest_version=1,
    )
    db.add(defn)
    db.flush()
    ver = WorkflowVersion(
        definition_id=defn.id,
        version=1,
        source="name: test\n",
        digest="d" * 64,
        saved_by=started_by,
    )
    db.add(ver)
    run = WorkflowRun(
        id=uuid4(),
        workspace_id=ws_id,
        definition_id=defn.id,
        version=1,
        title="Prove PR #12",
        about="PR #12",
        state="running",
        started_by=started_by,
        because=because,
        facts={},
        record={},
    )
    db.add(run)
    db.flush()
    return run


# ---------------------------------------------------------------------------
# US-107: Edition defaults, Policy API, GitHub links, Workflow Check
# ---------------------------------------------------------------------------


def test_approval_policy_edition_defaults_admin_gate_and_audit(db_session, monkeypatch):
    ws, people = _seed_workspace_people(db_session)

    # D3 defaults: Enterprise -> separate, Local/SaaS -> flexible
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    viewer_client = _make_client(db_session, ws.id, people["viewer"], "viewer")
    r_ent = viewer_client.get("/api/v1/pdlc/approval-policy")
    assert r_ent.status_code == 200 and r_ent.json()["policy"] == APPROVAL_POLICY_SEPARATE
    assert r_ent.json()["is_default"] is True and r_ent.json()["sensitive_approvals_needed"] == 2

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    r_loc = viewer_client.get("/api/v1/pdlc/approval-policy")
    assert r_loc.status_code == 200 and r_loc.json()["policy"] == APPROVAL_POLICY_FLEXIBLE
    assert r_loc.json()["asker_may_approve_sensitive"] is True and r_loc.json()["sensitive_approvals_needed"] == 1

    # Non-admin refused on PUT
    editor_client = _make_client(db_session, ws.id, people["alice"], "editor")
    assert editor_client.put("/api/v1/pdlc/approval-policy", json={"policy": "separate"}).status_code == 403

    # Admin updates policy + audit row recorded
    admin_client = _make_client(db_session, ws.id, people["admin"], "admin")
    r_put = admin_client.put("/api/v1/pdlc/approval-policy", json={"policy": APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE})
    assert r_put.status_code == 200
    body = r_put.json()
    assert body["policy"] == APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE and body["is_default"] is False
    assert body["asker_may_approve_standard"] is True and body["asker_may_approve_sensitive"] is False
    assert body["sensitive_approvals_needed"] == 2

    audit = (
        db_session.query(AuditLog)
        .filter(AuditLog.workspace_id == ws.id, AuditLog.action == "pdlc_approval_policy:updated")
        .one()
    )
    assert audit.details["after"] == APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE

    # Workflow check pdlc.approval-policy reads saved setting
    monkeypatch.setattr(pdlc_approvals_mod, "SessionLocal", lambda: db_session)
    monkeypatch.setattr(db_session, "close", lambda: None)
    call = Call(workspace_id=ws.id, run_id=uuid4(), step="pol", inputs={})
    check_ans = asyncio.run(CATALOGUE["pdlc.approval-policy"].do(call))
    assert check_ans == {
        "policy": APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE,
        "asker_may_approve_standard": True,
        "asker_may_approve_sensitive": False,
        "sensitive_approvals_needed": 2,
    }


def test_github_account_link_crud_conflict_and_audit(db_session):
    ws, people = _seed_workspace_people(db_session)
    alice_c = _make_client(db_session, ws.id, people["alice"], "editor")
    bob_c = _make_client(db_session, ws.id, people["bob"], "editor")

    assert alice_c.get("/api/v1/pdlc/github-link").json()["linked"] is False
    assert alice_c.put("/api/v1/pdlc/github-link", json={"github_login": "bad--login"}).status_code == 400

    put_res = alice_c.put("/api/v1/pdlc/github-link", json={"github_login": "@Alice-Dev", "github_user_id": 12345})
    assert put_res.status_code == 200 and put_res.json()["link"]["github_login"] == "alice-dev"
    assert put_res.json()["link"]["verified_at"] is None

    # Bob cannot claim Alice's GitHub login in the same workspace
    assert bob_c.put("/api/v1/pdlc/github-link", json={"github_login": "alice-dev"}).status_code == 409

    # Alice unlinks her own account (audited)
    del_res = alice_c.delete("/api/v1/pdlc/github-link")
    assert del_res.status_code == 200 and del_res.json()["deleted"] is True
    actions = {r.action for r in db_session.query(AuditLog).filter(AuditLog.workspace_id == ws.id).all()}
    assert {"pdlc_github_link:updated", "pdlc_github_link:deleted"}.issubset(actions)


def test_multi_person_askers_separate_unlinked_confirmation_and_flexible_self_approval(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws, people = _seed_workspace_people(db_session)
    upsert_user_github_link(db_session, ws.id, people["alice"].id, "alice-gh")
    upsert_user_github_link(db_session, ws.id, people["bob"].id, "bob-gh")
    set_approval_policy(db_session, ws.id, APPROVAL_POLICY_SEPARATE, people["admin"].id)
    db_session.commit()

    # Scenario 1 (Separate): admin starts run for PR authored by alice-gh and pushed by bob-gh + unlinked stranger-gh
    run_sep = _seed_workflow_run(
        db_session, ws.id, people["admin"].id, because={"authors": ["alice-gh", "bob-gh", "stranger-gh"]},
    )
    card_sep = cards.open_card(
        db_session,
        run_sep,
        {"id": "approve", "title": "Approve PR"},
        cards.APPROVAL,
        ["role:editor"],
        now=datetime.now(timezone.utc),
        part="from",
        number=0,
        asker_may=False,
        covers=[],
    )
    db_session.commit()

    assert set(card_sep.details["askers"]) == {people["admin"].id, people["alice"].id, people["bob"].id}
    assert card_sep.details["unlinked_authors"] == ["stranger-gh"]
    assert card_sep.details["policy_at_time"] == APPROVAL_POLICY_SEPARATE

    # Neither starter (admin), nor linked PR author (alice), nor linked committer (bob) may approve!
    for blocked in (people["admin"], people["alice"], people["bob"]):
        with pytest.raises(answers.NotYours):
            answers.answer(db_session, ws.id, card_sep.id, blocked.id, answers.YES, run_id=run_sep.id, not_an_author=True)

    # Policy change to Flexible AFTER run began does NOT retroactively alter this open card OR a later card on the same run!
    set_approval_policy(db_session, ws.id, APPROVAL_POLICY_FLEXIBLE, people["admin"].id)
    db_session.commit()
    with pytest.raises(answers.NotYours):
        answers.answer(db_session, ws.id, card_sep.id, people["alice"].id, answers.YES, run_id=run_sep.id, not_an_author=True)
    later_card = cards.open_card(
        db_session,
        run_sep,
        {"id": "approve-2", "title": "Second approval"},
        cards.APPROVAL,
        ["role:editor"],
        now=datetime.now(timezone.utc),
        part="from",
        number=0,
        asker_may=False,
        covers=[],
    )
    assert later_card.details["policy_at_time"] == APPROVAL_POLICY_SEPARATE

    # Independent person (carol) MUST confirm not_an_author because stranger-gh is unlinked
    with pytest.raises(answers.CannotAnswer, match="stranger-gh"):
        answers.answer(db_session, ws.id, card_sep.id, people["carol"].id, answers.YES, run_id=run_sep.id)

    granted = answers.answer(
        db_session, ws.id, card_sep.id, people["carol"].id, answers.YES, run_id=run_sep.id, not_an_author=True,
    )
    db_session.commit()
    assert granted.details["confirmed_not_author"] is True
    assert granted.details.get("self_approved") is None

    # Scenario 2 (Flexible): team-of-two finishes a sensitive change while teammate is away; self-approval recorded!
    run_flex = _seed_workflow_run(db_session, ws.id, people["alice"].id, because={"authors": ["alice-gh"]})
    card_flex = cards.open_card(
        db_session,
        run_flex,
        {"id": "approve-sensitive", "title": "Approve sensitive PR"},
        cards.APPROVAL,
        ["role:editor"],
        now=datetime.now(timezone.utc),
        part="from",
        number=0,
        asker_may=True,
        covers=[],
    )
    db_session.commit()

    self_granted = answers.answer(db_session, ws.id, card_flex.id, people["alice"].id, answers.YES, run_id=run_flex.id)
    db_session.commit()
    assert self_granted.details["self_approved"] is True
    assert self_granted.details["policy_at_time"] == APPROVAL_POLICY_FLEXIBLE

    audit_row = (
        db_session.query(AuditLog)
        .filter(AuditLog.workspace_id == ws.id, AuditLog.action == "workflow_run:approved")
        .order_by(AuditLog.id.desc())
        .first()
    )
    assert audit_row.details["self_approved"] is True
    assert audit_row.details["policy_at_time"] == APPROVAL_POLICY_FLEXIBLE


# ---------------------------------------------------------------------------
# US-108: Branch-scoped github.commit-check & branch protection verification
# ---------------------------------------------------------------------------


def _patch_github_app(monkeypatch, db, pem: str, handler):
    clear_token_cache()
    fake_fields = {
        "app_id": str(OUR_APP_ID),
        "installation_id": "555111",
        "private_key_pem": pem,
        "api_base_url": "https://api.github.com",
    }
    monkeypatch.setattr(gh_checks_mod, "find_workspace_github_app", lambda _db, _ws: (None, fake_fields))
    monkeypatch.setattr(gh_checks_mod, "SessionLocal", lambda: db)
    monkeypatch.setattr(db, "close", lambda: None)
    monkeypatch.setattr(gh_checks_mod, "_TRANSPORT_OVERRIDE", httpx.MockTransport(handler))


def test_github_commit_check_branch_scoped_app_isolated_new_push_and_take_back(db_session, monkeypatch):
    ws, _ = _seed_workspace_people(db_session)
    pem = _rsa_pem()
    check_runs_by_sha: Dict[str, List[Dict[str, Any]]] = {
        COMMIT_A: [
            # Spoofed check posted by ANOTHER GitHub App with the exact same name -> MUST BE IGNORED!
            {
                "id": 1001,
                "name": "automatos/approved (main)",
                "head_sha": COMMIT_A,
                "status": "completed",
                "conclusion": "success",
                "app": {"id": OTHER_APP_ID},
            }
        ],
        COMMIT_B: [],
    }
    created_payloads: List[Dict[str, Any]] = []
    patched_payloads: List[Dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path.endswith("/access_tokens"):
            return httpx.Response(201, json={"token": "ghs_" + "test_tok", "permissions": {"checks": "write"}})
        if request.method == "GET" and "/check-runs" in path:
            sha = path.split("/commits/")[1].split("/")[0]
            return httpx.Response(200, json={"total_count": len(check_runs_by_sha.get(sha, [])), "check_runs": check_runs_by_sha.get(sha, [])})
        if request.method == "POST" and path.endswith("/check-runs"):
            body = json.loads(request.content.decode("utf-8"))
            created_payloads.append(body)
            run_id_num = 2001 + len(created_payloads)
            new_run = {
                "id": run_id_num,
                "name": body["name"],
                "head_sha": body["head_sha"],
                "status": "completed",
                "conclusion": "success",
                "html_url": f"https://github.com/acme/svc/runs/{run_id_num}",
                "app": {"id": OUR_APP_ID},
            }
            check_runs_by_sha.setdefault(body["head_sha"], []).append(new_run)
            return httpx.Response(201, json=new_run)
        if request.method == "PATCH" and "/check-runs/" in path:
            body = json.loads(request.content.decode("utf-8"))
            patched_payloads.append({"id": int(path.rsplit("/", 1)[-1]), **body})
            for runs in check_runs_by_sha.values():
                for r in runs:
                    if str(r["id"]) == path.rsplit("/", 1)[-1]:
                        r["conclusion"] = body["conclusion"]
            return httpx.Response(200, json={"id": int(path.rsplit("/", 1)[-1]), "conclusion": body["conclusion"]})
        return httpx.Response(404)

    _patch_github_app(monkeypatch, db_session, pem, _handler)
    assert commit_check_name("main") == "automatos/approved (main)"
    assert commit_check_name("release/v2") == "automatos/approved (release/v2)"

    check = CATALOGUE["github.commit-check"]
    assert check.spec.changes is True and check.permission == "workspace:manage"

    call_a = Call(
        workspace_id=ws.id,
        run_id=uuid4(),
        step="post-check",
        inputs={"repo": "acme/svc", "commit": COMMIT_A, "branch": "main", "approvers": "Alice, Carol"},
    )
    # Spoofed check from OTHER_APP_ID must NOT count!
    assert asyncio.run(check.already(call_a)) is None

    # Post our branch-scoped check on COMMIT_A
    posted = asyncio.run(check.do(call_a))
    assert posted["name"] == "automatos/approved (main)" and posted["check_run_id"] == 2002
    assert created_payloads[0]["name"] == "automatos/approved (main)" and created_payloads[0]["head_sha"] == COMMIT_A

    # Now `already` finds OUR check on COMMIT_A for `main` — NOT for another branch or new commit COMMIT_B!
    assert asyncio.run(check.already(call_a))["check_run_id"] == 2002
    call_other_branch = Call(
        workspace_id=ws.id, run_id=call_a.run_id, step="post-check",
        inputs={"repo": "acme/svc", "commit": COMMIT_A, "branch": "release", "approvers": "Alice"},
    )
    assert asyncio.run(check.already(call_other_branch)) is None
    call_new_push = Call(
        workspace_id=ws.id, run_id=call_a.run_id, step="post-check",
        inputs={"repo": "acme/svc", "commit": COMMIT_B, "branch": "main", "approvers": "Alice"},
    )
    assert asyncio.run(check.already(call_new_push)) is None

    # Short commit SHA refused (40-char required)
    short_call = Call(
        workspace_id=ws.id, run_id=call_a.run_id, step="post-check",
        inputs={"repo": "acme/svc", "commit": "a" * 7, "branch": "main", "approvers": "Alice"},
    )
    with pytest.raises(CheckFailed, match="40"):
        asyncio.run(check.do(short_call))

    # Post a duplicate check run too, then verify take_back cancels ALL matching runs owned by our App!
    posted_dup = asyncio.run(check.do(call_a))
    assert posted_dup["check_run_id"] == 2003
    asyncio.run(check.take_back(call_a))
    assert {p["id"] for p in patched_payloads} == {2002, 2003}
    assert all(p["conclusion"] == "cancelled" for p in patched_payloads)
    assert asyncio.run(check.already(call_a)) is None


@pytest.mark.parametrize(
    "classic_status, classic_body, rules_status, rules_body, expected_protected, expected_req_chk, expected_req_app",
    [
        # Classic protection WITH exact check name AND our app_id -> protected
        (200, {"required_status_checks": {"checks": [{"context": "automatos/approved (main)", "app_id": OUR_APP_ID}]}}, 200, [], True, True, True),
        # Ruleset WITH exact check name AND our integration_id -> protected
        (404, {}, 200, [{"type": "required_status_checks", "parameters": {"required_status_checks": [{"context": "automatos/approved (main)", "integration_id": OUR_APP_ID}]}}], True, True, True),
        # Classic protection WITH check name but NO app_id lock (any source!) -> NOT protected!
        (200, {"required_status_checks": {"checks": [{"context": "automatos/approved (main)", "app_id": None}]}}, 200, [], False, True, False),
        # Classic protection WITH check name locked to wrong app -> NOT protected!
        (200, {"required_status_checks": {"checks": [{"context": "automatos/approved (main)", "app_id": OTHER_APP_ID}]}}, 200, [], False, True, False),
        # Classic protection missing our branch-scoped check name -> NOT protected!
        (200, {"required_status_checks": {"checks": [{"context": "ci/pytest", "app_id": OUR_APP_ID}]}}, 200, [], False, False, False),
        # Missing administration:read permission (403) -> NOT protected!
        (403, {"message": "Forbidden"}, 403, {"message": "Forbidden"}, False, False, False),
        # Mixed 403 + 404 (classic forbidden, rulesets 404) -> NOT protected with permission reason!
        (403, {"message": "Forbidden"}, 404, {"message": "Not Found"}, False, False, False),
    ],
)
def test_branch_protection_route_flags_missing_check_or_app_lock(
    db_session, monkeypatch, classic_status, classic_body, rules_status, rules_body,
    expected_protected, expected_req_chk, expected_req_app,
):
    ws, people = _seed_workspace_people(db_session)
    app = PdlcApp(workspace_id=ws.id, name="Svc", repository="acme/svc", folder=".", default_branch="main")
    db_session.add(app)
    db_session.commit()
    pem = _rsa_pem()

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/access_tokens"):
            return httpx.Response(201, json={"token": "ghs_" + "admin_read", "permissions": {"administration": "read"}})
        if request.url.path.endswith("/protection"):
            return httpx.Response(classic_status, json=classic_body)
        if "/rules/branches/" in request.url.path:
            return httpx.Response(rules_status, json=rules_body)
        return httpx.Response(404)

    _patch_github_app(monkeypatch, db_session, pem, _handler)
    client = _make_client(db_session, ws.id, people["viewer"], "viewer", include_apps=True)
    resp = client.get(f"/api/v1/pdlc/apps/{app.id}/protection")
    assert resp.status_code == 200
    data = resp.json()
    assert data["protected"] is expected_protected
    assert data["status"] == ("protected" if expected_protected else "not protected")
    assert data["requires_check"] is expected_req_chk
    assert data["requires_our_app"] is expected_req_app
    assert data["expected_check_name"] == "automatos/approved (main)"
    if not expected_protected:
        assert len(data["missing_reasons"]) >= 1


def test_branch_protection_route_fails_closed_on_network_error(db_session, monkeypatch):
    ws, people = _seed_workspace_people(db_session)
    app = PdlcApp(workspace_id=ws.id, name="Svc", repository="acme/svc", folder=".", default_branch="main")
    db_session.add(app)
    db_session.commit()
    pem = _rsa_pem()

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/access_tokens"):
            return httpx.Response(201, json={"token": "ghs_" + "admin_read", "permissions": {"administration": "read"}})
        raise httpx.ConnectError("upstream down")

    _patch_github_app(monkeypatch, db_session, pem, _handler)
    client = _make_client(db_session, ws.id, people["viewer"], "viewer", include_apps=True)
    resp = client.get(f"/api/v1/pdlc/apps/{app.id}/protection")
    assert resp.status_code == 200
    data = resp.json()
    assert data["protected"] is False and data["status"] == "not protected"
    assert any("could not read" in r.lower() for r in data["missing_reasons"])


# ---------------------------------------------------------------------------
# Migration & Workspace Move Table Map Classification
# ---------------------------------------------------------------------------


def test_w1b_migration_metadata_and_table_map():
    mig_path = Path(__file__).resolve().parents[1] / "alembic" / "versions" / "prd321_w1b_pdlc_approvals_20261225.py"
    spec = importlib.util.spec_from_file_location("prd321_w1b_mig", mig_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.revision == "prd321_w1b_pdlc_approvals_20261225"
    assert mod.down_revision == "prd321_w1_pdlc_apps_20261225"

    pol_rule = rule_for("pdlc_approval_settings")
    assert pol_rule is not None and pol_rule.moved is False
    gh_rule = rule_for("user_github_links")
    assert gh_rule is not None and gh_rule.moved is False
