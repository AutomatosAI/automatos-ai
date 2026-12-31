"""PRD-321 Wave 1C (US-109): Prove a pull request workflow, end-to-end engine execution, Change Proof API, and PDLC status."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, Dict, List
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from api import pdlc_changes as pdlc_changes_api
from api.pdlc_changes import router as pdlc_changes_router
from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import SessionLocal, get_db
from core.models.core import User
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_approvals import (
    APPROVAL_POLICY_FLEXIBLE,
    APPROVAL_POLICY_SEPARATE,
    APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE,
)
from core.models.workflow_definitions import FINISHED, WorkflowRun
from core.models.workspaces import Workspace
from core.workspaces.audit import AuditLog
from core.workspaces.models import WorkspaceMember
from services.pdlc import approvals as pdlc_approvals_mod
from services.pdlc import prove_pr as prove_pr_mod
from services.pdlc.approvals import set_approval_policy, upsert_user_github_link
from services.pdlc.change_facts import LivePull
from services.pdlc.prove_pr import (
    PROVE_PR_WORKFLOW_NAME,
    PROVE_PR_WORKFLOW_YAML,
    PullRequestMetadata,
    fetch_pr_metadata,
    pdlc_module_status,
)
from services.workflow_engine import answers, calls, cards, move, store
from services.workflow_engine.checks import CATALOGUE, pdlc as pdlc_checks
from services.workflow_engine.format import parse

COMMIT_1 = "1" * 40
COMMIT_2 = "2" * 40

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
    """Ensure ``notifications`` exists on ``create_all`` CI shard DBs (matches ``helpers_prd320.bell``)."""
    with SessionLocal() as db:
        db.execute(text(_CREATE_NOTIFICATIONS_SQL))
        db.commit()


def _seed_workspace(db, *, multi_person: bool = True):
    ws = Workspace(id=uuid4(), name="PDLC W1C WS", slug=f"pdlc-w1c-{uuid4().hex[:8]}", owner_id=1)
    base = int(uuid4().int % 700_000) + 30_000
    role_map = (
        {"admin": "admin", "alice": "editor", "bob": "editor", "carol": "admin", "viewer": "viewer"}
        if multi_person
        else {"owner": "owner"}
    )
    people: Dict[str, User] = {}
    for idx, label in enumerate(role_map):
        user = User(
            id=base + idx,
            clerk_user_id=f"u_{base + idx}",
            email=f"{label}.{base}@example.com",
            username=f"{label}_{base}",
            name=label.capitalize(),
            is_active=True,
        )
        people[label] = user
        db.add(user)
    first_user = next(iter(people.values()))
    ws.owner_id = first_user.id
    db.add(ws)
    db.flush()
    for label, role in role_map.items():
        db.add(WorkspaceMember(workspace_id=ws.id, user_id=people[label].id, role=role, is_active=True))
    app = PdlcApp(
        workspace_id=ws.id,
        name="Checkout Service",
        repository="acme/checkout",
        folder=".",
        default_branch="main",
        check_command="pytest -q",
    )
    db.add(app)
    db.commit()
    return ws, people, app


def _client_for(db, ws_id: UUID, user: User) -> TestClient:
    app = FastAPI()
    app.include_router(pdlc_changes_router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        user=SimpleNamespace(id=user.id, clerk_user_id=user.clerk_user_id, email=user.email, system_role="user"),
        workspace_id=ws_id,
        auth_type="clerk",
    )
    return TestClient(app)


def _drive_claims(db, run_id: UUID, *, max_rounds: int = 20) -> WorkflowRun:
    """Advance the real PRD-320 workflow engine and drain all claimed checks until settled or waiting."""
    pending = list(move.advance(db, run_id).claims)
    rounds = 0
    while pending and rounds < max_rounds:
        rounds += 1
        claim = pending.pop(0)
        outcome = asyncio.run(calls.make(claim))
        next_moved = move.record_call(db, claim, outcome)
        pending.extend(next_moved.claims)
    return db.get(WorkflowRun, run_id)


def _pr_meta(
    *,
    repo: str = "acme/checkout",
    pull: int = 42,
    commit: str = COMMIT_1,
    branch: str = "main",
    is_fork: bool = False,
    authors: tuple[str, ...] = ("alice-gh",),
) -> PullRequestMetadata:
    return PullRequestMetadata(
        repo=repo,
        pull=pull,
        commit=commit,
        branch=branch,
        is_fork=is_fork,
        pr_url=f"https://github.com/{repo}/pull/{pull}",
        authors=authors,
        title=f"PR #{pull}",
    )


def _patch_pdlc_checks(
    monkeypatch,
    db,
    *,
    check_answer: Dict[str, Any],
    risk_answer: Dict[str, Any],
    posted_checks: List[Dict[str, Any]],
):
    async def _fake_execute_app_check(*_args, **_kwargs):
        return dict(check_answer)

    async def _fake_evaluate_pr_risk(*_args, **_kwargs):
        return dict(risk_answer)

    async def _fake_find_commit(*_args, **_kwargs):
        return None

    async def _fake_post_commit(_ws_id, repo, commit, branch, approvers, *, run_id):
        payload = {
            "check_run_id": 88001 + len(posted_checks),
            "name": f"automatos/approved ({branch})",
            "commit": commit,
            "branch": branch,
            "conclusion": "success",
            "html_url": f"https://github.com/{repo}/runs/88001",
            "approvers": approvers,
            "run_id": str(run_id),
        }
        posted_checks.append(payload)
        return {k: v for k, v in payload.items() if k not in ("approvers", "run_id")}

    monkeypatch.setattr(pdlc_approvals_mod, "SessionLocal", lambda: db)
    monkeypatch.setattr(pdlc_checks, "SessionLocal", lambda: db)
    monkeypatch.setattr(db, "close", lambda: None)
    monkeypatch.setattr(pdlc_checks, "execute_app_check", _fake_execute_app_check)
    monkeypatch.setattr(pdlc_checks, "evaluate_pr_risk", _fake_evaluate_pr_risk)
    monkeypatch.setattr(pdlc_checks, "find_our_commit_check", _fake_find_commit)
    monkeypatch.setattr(pdlc_checks, "post_commit_check", _fake_post_commit)


# ---------------------------------------------------------------------------
# 1. Workflow YAML format & semantic validation
# ---------------------------------------------------------------------------


def test_prove_pr_workflow_yaml_parses_cleanly_against_catalogue():
    parsed = parse(PROVE_PR_WORKFLOW_YAML, CATALOGUE)
    body = parsed.body
    assert body["name"] == PROVE_PR_WORKFLOW_NAME
    assert body["title"] == "Prove a pull request"
    assert body["starts"]["by"] == "hand"
    assert set(body["facts"]) == {"app", "repo", "pull", "commit", "branch", "is-fork"}
    step_ids = [s["id"] for s in body["steps"]]
    assert step_ids == [
        "policy",
        "check",
        "risk",
        "approve-sensitive-separate",
        "approve-standard-separate",
        "approve-flexible",
        "github-check",
    ]
    risk_step = next(s for s in body["steps"] if s["id"] == "risk")
    assert risk_step["with"]["commit"] == "${commit}"


# ---------------------------------------------------------------------------
# 2. End-to-end PRD-320 engine execution across risk tiers & approval policies
# ---------------------------------------------------------------------------


def test_e2e_prove_pr_sensitive_separate_posts_real_approver_names(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws, people, app = _seed_workspace(db_session, multi_person=True)
    upsert_user_github_link(db_session, ws.id, people["alice"].id, "alice-gh")
    set_approval_policy(db_session, ws.id, APPROVAL_POLICY_SEPARATE, people["admin"].id)

    # Seed and second-person confirm prove-pull-request (US-307)
    ver = store.create(db_session, ws.id, PROVE_PR_WORKFLOW_YAML, saved_by=people["admin"].id)
    store.let_run(db_session, ws.id, ver.definition_id, ver.version, people["carol"].id)
    db_session.commit()

    posted: List[Dict[str, Any]] = []
    _patch_pdlc_checks(
        monkeypatch,
        db_session,
        check_answer={
            "outcome": "passed",
            "passed": True,
            "counted": True,
            "commit": COMMIT_1,
            "tests_run": 18,
            "failed_count": 0,
            "failed_tests": "",
            "main_failed_tests": "",
            "new_failed_tests": "",
            "log": "18 passed in 1.2s",
        },
        risk_answer={
            "tier": "sensitive",
            "is_sensitive": True,
            "reasons": "Changed or removed test file(s): tests/test_auth.py.",
            "changed_tests": "tests/test_auth.py",
        },
        posted_checks=posted,
    )
    monkeypatch.setattr(pdlc_changes_api, "fetch_pr_metadata", _async_return(_pr_meta(pull=42)))

    admin_c = _client_for(db_session, ws.id, people["admin"])
    resp = admin_c.post(
        "/api/v1/pdlc/changes/prove",
        json={"pr_url": "https://github.com/acme/checkout/pull/42", "app_id": str(app.id), "expected_commit": COMMIT_1},
    )
    assert resp.status_code == 201
    run_id = UUID(resp.json()["run_id"])

    run = _drive_claims(db_session, run_id)
    assert run.state == "running"
    assert posted == []  # NEVER posted before approvals!

    open_cards = [c for c in cards.cards_of(db_session, run, ["approve-sensitive-separate"]) if cards.is_open(c)]
    assert len(open_cards) == 2
    assert all(c.details["asker_may"] is False for c in open_cards)

    for blocked in (people["admin"], people["alice"]):
        with pytest.raises(answers.NotYours):
            answers.answer(db_session, ws.id, open_cards[0].id, blocked.id, answers.YES, run_id=run_id)

    answers.answer(db_session, ws.id, open_cards[0].id, people["bob"].id, answers.YES, run_id=run_id, reason="Diff looks clean")
    answers.answer(db_session, ws.id, open_cards[1].id, people["carol"].id, answers.YES, run_id=run_id, reason="Tests verified")
    db_session.commit()

    run = _drive_claims(db_session, run_id)
    assert run.state == FINISHED
    assert len(posted) == 1
    assert posted[0]["name"] == "automatos/approved (main)"
    assert posted[0]["commit"] == COMMIT_1
    # Real approvers' display names (NOT a placeholder!) must appear in the GitHub check summary
    assert "Bob" in posted[0]["approvers"] and "Carol" in posted[0]["approvers"]

    monkeypatch.setattr(pdlc_changes_api, "pull_or_nothing", _async_return(LivePull(COMMIT_2)))
    detail = admin_c.get(f"/api/v1/pdlc/changes/{run_id}").json()
    assert detail["risk"]["tier"] == "sensitive"
    assert detail["risk"]["changed_tests"] == ["tests/test_auth.py"]
    assert detail["check"]["outcome"] == "passed"
    assert detail["check"]["tests_run"] == 18
    assert len(detail["approvals"]["completed"]) == 2
    assert detail["github_check"]["posted"] is True
    assert detail["newer_commit_available"] is True
    assert detail["latest_pr_commit"] == COMMIT_2
    audit_actions = {row["action"] for row in detail["audit_trail"]}
    assert {"pdlc_change:prove_started", "workflow_run:started", "workflow_run:approved"}.issubset(audit_actions)


def test_e2e_prove_pr_flexible_allows_self_approval_on_counted_pass(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws, people, _ = _seed_workspace(db_session, multi_person=False)
    owner = people["owner"]
    upsert_user_github_link(db_session, ws.id, owner.id, "solo-dev")
    set_approval_policy(db_session, ws.id, APPROVAL_POLICY_FLEXIBLE, owner.id)
    db_session.commit()

    posted: List[Dict[str, Any]] = []
    _patch_pdlc_checks(
        monkeypatch,
        db_session,
        check_answer={
            "outcome": "passed",
            "passed": True,
            "counted": True,
            "commit": COMMIT_1,
            "tests_run": 12,
            "failed_count": 0,
            "failed_tests": "",
            "main_failed_tests": "",
            "new_failed_tests": "",
            "log": "12 passed",
        },
        risk_answer={
            "tier": "sensitive",
            "is_sensitive": True,
            "reasons": "Touches test runner, build, or CI file(s): pyproject.toml.",
            "changed_tests": "",
        },
        posted_checks=posted,
    )
    monkeypatch.setattr(pdlc_changes_api, "fetch_pr_metadata", _async_return(_pr_meta(pull=99, authors=("solo-dev",))))

    owner_c = _client_for(db_session, ws.id, owner)
    resp = owner_c.post("/api/v1/pdlc/changes/prove", json={"pr_url": "https://github.com/acme/checkout/pull/99"})
    assert resp.status_code == 201
    run_id = UUID(resp.json()["run_id"])

    run = _drive_claims(db_session, run_id)
    open_cards = [c for c in cards.cards_of(db_session, run, ["approve-flexible"]) if cards.is_open(c)]
    assert len(open_cards) == 1
    assert open_cards[0].details["asker_may"] is True

    answers.answer(db_session, ws.id, open_cards[0].id, owner.id, answers.YES, run_id=run_id)
    db_session.commit()

    run = _drive_claims(db_session, run_id)
    assert run.state == FINISHED
    assert len(posted) == 1
    assert "Owner" in posted[0]["approvers"]

    detail = owner_c.get(f"/api/v1/pdlc/changes/{run_id}?check_latest=false").json()
    assert detail["approvals"]["completed"][0]["self_approved"] is True
    assert detail["approvals"]["completed"][0]["policy_at_time"] == APPROVAL_POLICY_FLEXIBLE


def test_e2e_prove_pr_uncounted_pass_never_approves_or_posts_github_check(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws, people, _ = _seed_workspace(db_session, multi_person=False)
    owner = people["owner"]
    posted: List[Dict[str, Any]] = []
    _patch_pdlc_checks(
        monkeypatch,
        db_session,
        check_answer={
            "outcome": "passed (uncounted)",
            "passed": False,
            "counted": False,
            "commit": COMMIT_1,
            "tests_run": 0,
            "failed_count": 0,
            "failed_tests": "",
            "main_failed_tests": "",
            "new_failed_tests": "",
            "log": "exit 0 (no junit report)",
        },
        risk_answer={
            "tier": "standard",
            "is_sensitive": False,
            "reasons": "Standard code change with no sensitive triggers.",
            "changed_tests": "",
        },
        posted_checks=posted,
    )
    monkeypatch.setattr(pdlc_changes_api, "fetch_pr_metadata", _async_return(_pr_meta(pull=88)))

    owner_c = _client_for(db_session, ws.id, owner)
    run_id = UUID(
        owner_c.post("/api/v1/pdlc/changes/prove", json={"pr_url": "https://github.com/acme/checkout/pull/88"}).json()["run_id"]
    )
    run = _drive_claims(db_session, run_id)
    assert run.state == FINISHED
    assert posted == []  # Uncounted exit-0 pass MUST NEVER enter approval or post automatos/approved!
    assert run.record["steps"]["approve-flexible"]["state"] == "off"
    assert run.record["steps"]["github-check"]["state"] == "off"


def test_e2e_prove_pr_standard_separate_when_sensitive_uses_flexible_branch(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws, people, _ = _seed_workspace(db_session, multi_person=False)
    owner = people["owner"]
    set_approval_policy(db_session, ws.id, APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE, owner.id)
    db_session.commit()

    posted: List[Dict[str, Any]] = []
    _patch_pdlc_checks(
        monkeypatch,
        db_session,
        check_answer={
            "outcome": "passed",
            "passed": True,
            "counted": True,
            "commit": COMMIT_1,
            "tests_run": 8,
            "failed_count": 0,
            "failed_tests": "",
            "main_failed_tests": "",
            "new_failed_tests": "",
            "log": "8 passed",
        },
        risk_answer={
            "tier": "standard",
            "is_sensitive": False,
            "reasons": "Standard code change with no sensitive triggers.",
            "changed_tests": "",
        },
        posted_checks=posted,
    )
    monkeypatch.setattr(pdlc_changes_api, "fetch_pr_metadata", _async_return(_pr_meta(pull=15)))

    owner_c = _client_for(db_session, ws.id, owner)
    run_id = UUID(
        owner_c.post("/api/v1/pdlc/changes/prove", json={"pr_url": "https://github.com/acme/checkout/pull/15"}).json()["run_id"]
    )
    run = _drive_claims(db_session, run_id)
    assert run.record["steps"]["approve-sensitive-separate"]["state"] == "off"
    assert run.record["steps"]["approve-standard-separate"]["state"] == "off"
    assert run.record["steps"]["approve-flexible"]["state"] == "waiting"


def test_e2e_prove_pr_failed_check_runs_risk_but_skips_approvals_and_github_check(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws, people, _ = _seed_workspace(db_session, multi_person=False)
    owner = people["owner"]
    posted: List[Dict[str, Any]] = []
    _patch_pdlc_checks(
        monkeypatch,
        db_session,
        check_answer={
            "outcome": "failed",
            "passed": False,
            "counted": True,
            "commit": COMMIT_1,
            "tests_run": 10,
            "failed_count": 2,
            "failed_tests": "test_flaky_main\ntest_new_bug",
            "main_failed_tests": "test_flaky_main",
            "new_failed_tests": "test_new_bug",
            "log": "FAILED test_new_bug",
        },
        risk_answer={
            "tier": "standard",
            "is_sensitive": False,
            "reasons": "Standard code change with no sensitive triggers.",
            "changed_tests": "",
        },
        posted_checks=posted,
    )
    monkeypatch.setattr(pdlc_changes_api, "fetch_pr_metadata", _async_return(_pr_meta(pull=7)))

    owner_c = _client_for(db_session, ws.id, owner)
    run_id = UUID(
        owner_c.post("/api/v1/pdlc/changes/prove", json={"pr_url": "https://github.com/acme/checkout/pull/7"}).json()["run_id"]
    )
    run = _drive_claims(db_session, run_id)
    assert run.state == FINISHED
    assert posted == []

    detail = owner_c.get(f"/api/v1/pdlc/changes/{run_id}?check_latest=false").json()
    assert detail["risk"]["tier"] == "standard"
    assert detail["check"]["outcome"] == "failed"
    assert detail["check"]["main_failed_tests"] == ["test_flaky_main"]
    assert detail["check"]["new_failed_tests"] == ["test_new_bug"]
    assert detail["github_check"]["posted"] is False


# ---------------------------------------------------------------------------
# 3. API contract: authoritative GitHub metadata, TOCTOU pin, US-307, URL validation, PDLC gate
# ---------------------------------------------------------------------------


def test_prove_pr_api_us307_no_silent_confirm_toctou_pin_url_guard_and_isolation(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws1, people1, app1 = _seed_workspace(db_session, multi_person=True)
    ws2, people2, _ = _seed_workspace(db_session, multi_person=False)

    monkeypatch.setattr(pdlc_changes_api, "fetch_pr_metadata", _async_return(_pr_meta(pull=55)))

    admin_c = _client_for(db_session, ws1.id, people1["admin"])
    carol_c = _client_for(db_session, ws1.id, people1["carol"])

    # Rejects GitLab MR URL and non-GitHub hosts (400)
    assert admin_c.post("/api/v1/pdlc/changes/prove", json={"pr_url": "https://gitlab.com/acme/checkout/-/merge_requests/55"}).status_code == 400
    assert admin_c.post("/api/v1/pdlc/changes/prove", json={"pr_url": "https://git.evil.example/acme/checkout/pull/55"}).status_code == 400

    # Rejects malformed expected_commit (400) and mismatched expected_commit (409 TOCTOU pin)
    assert admin_c.post("/api/v1/pdlc/changes/prove", json={"pr_url": "https://github.com/acme/checkout/pull/55", "expected_commit": "short"}).status_code == 400
    assert admin_c.post("/api/v1/pdlc/changes/prove", json={"pr_url": "https://github.com/acme/checkout/pull/55", "expected_commit": COMMIT_2}).status_code == 409

    # First start in multi-person workspace auto-seeds prove-pull-request and returns 409 needs_confirmation
    first_try = admin_c.post("/api/v1/pdlc/changes/prove", json={"pr_url": "https://github.com/acme/checkout/pull/55"})
    assert first_try.status_code == 409
    detail = first_try.json()["detail"]
    assert detail["needs_confirmation"] is True
    defn_id = UUID(detail["definition_id"])

    # A second person clicking Prove PR MUST NOT silently auto-confirm the workflow!
    second_try = carol_c.post("/api/v1/pdlc/changes/prove", json={"pr_url": "https://github.com/acme/checkout/pull/55"})
    assert second_try.status_code == 409
    assert second_try.json()["detail"]["needs_confirmation"] is True

    # Explicit confirmation via US-307 let_run -> now start succeeds!
    store.let_run(db_session, ws1.id, defn_id, detail["version"], people1["carol"].id)
    db_session.commit()

    started = admin_c.post("/api/v1/pdlc/changes/prove", json={"pr_url": "https://github.com/acme/checkout/pull/55"})
    assert started.status_code == 201
    body = started.json()
    assert body["repo"] == "acme/checkout" and body["pull"] == 55 and body["commit"] == COMMIT_1
    assert body["app"]["id"] == str(app1.id)

    # Viewer cannot start (403) but CAN list and read
    viewer_c = _client_for(db_session, ws1.id, people1["viewer"])
    assert viewer_c.post("/api/v1/pdlc/changes/prove", json={"pr_url": "https://github.com/acme/checkout/pull/55"}).status_code == 403
    assert viewer_c.get("/api/v1/pdlc/changes").json()["total"] == 1

    # Archived prove-pull-request returns clean 422 instead of 500
    store.set_archived(db_session, ws1.id, defn_id, True, by=people1["admin"].id)
    db_session.commit()
    archived_resp = admin_c.post("/api/v1/pdlc/changes/prove", json={"pr_url": "https://github.com/acme/checkout/pull/55"})
    assert archived_resp.status_code == 422
    assert "archived" in archived_resp.json()["detail"].lower()

    # Other workspace is strictly isolated
    other_c = _client_for(db_session, ws2.id, people2["owner"])
    assert other_c.get(f"/api/v1/pdlc/changes/{body['run_id']}?check_latest=false").status_code == 404
    assert other_c.get("/api/v1/pdlc/changes").json()["total"] == 0

    audit = (
        db_session.query(AuditLog)
        .filter(AuditLog.workspace_id == ws1.id, AuditLog.action == "pdlc_change:prove_started")
        .one()
    )
    assert audit.details["commit"] == COMMIT_1


def test_fetch_pr_metadata_collects_commit_authors_and_fixes_fork_detection(monkeypatch):
    ws_id = uuid4()

    @asynccontextmanager
    async def _fake_reading(_ws_id):
        async def _ask(action, _params):
            if action == "GITHUB_GET_A_PULL_REQUEST":
                return {
                    "title": "Add helper",
                    "user": {"login": "pr-opener"},
                    "head": {
                        "sha": COMMIT_1,
                        "user": {"login": "pr-opener"},
                        # Same-repo PR inside a forked repository (repo.fork=True, same full_name!) -> NOT a fork PR!
                        "repo": {"full_name": "org/forked-repo", "fork": True},
                    },
                    "base": {"ref": "main", "repo": {"full_name": "org/forked-repo", "fork": True}},
                }
            if action == prove_pr_mod.LIST_PR_COMMITS_ACTION:
                return {
                    "files": [
                        {"author": {"login": "commit-dev"}, "committer": {"login": "web-flow"}},
                        {"author": {"login": "dependabot[bot]"}, "committer": {"login": "co-author"}},
                    ]
                }
            raise AssertionError(f"Unexpected action {action}")

        yield _ask

    monkeypatch.setattr(prove_pr_mod.github, "reading", _fake_reading)
    meta = asyncio.run(fetch_pr_metadata(ws_id, "org/forked-repo", 12))
    assert meta.is_fork is False
    assert meta.authors == ("pr-opener", "commit-dev", "co-author")

    # Deleted fork repo (head.repo is None) MUST fail closed as is_fork=True
    @asynccontextmanager
    async def _fake_deleted_fork(_ws_id):
        async def _ask(action, _params):
            if action == "GITHUB_GET_A_PULL_REQUEST":
                return {
                    "user": {"login": "stranger"},
                    "head": {"sha": COMMIT_1, "repo": None},
                    "base": {"ref": "main", "repo": {"full_name": "org/app"}},
                }
            return {"files": []}

        yield _ask

    monkeypatch.setattr(prove_pr_mod.github, "reading", _fake_deleted_fork)
    deleted_meta = asyncio.run(fetch_pr_metadata(ws_id, "org/app", 13))
    assert deleted_meta.is_fork is True


def test_pdlc_module_status_and_backend_enablement_gate(db_session, monkeypatch):
    ws = Workspace(id=uuid4(), name="Status WS", slug=f"pdlc-st-{uuid4().hex[:8]}", owner_id=1)
    user = User(
        id=int(uuid4().int % 700_000) + 100_000,
        clerk_user_id=f"u_st_{uuid4().hex[:6]}",
        email=f"st.{uuid4().hex[:6]}@example.com",
        username=f"st_{uuid4().hex[:6]}",
        is_active=True,
    )
    db_session.add(user)
    ws.owner_id = user.id
    db_session.add(ws)
    db_session.flush()
    db_session.add(WorkspaceMember(workspace_id=ws.id, user_id=user.id, role="owner", is_active=True))
    db_session.commit()

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    client = _client_for(db_session, ws.id, user)
    st_local = client.get("/api/v1/pdlc/changes/status").json()
    assert st_local["enabled"] is True and st_local["sandboxes_enabled"] is True

    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CODING_SANDBOXES_ENABLED", False)
    st_ent = client.get("/api/v1/pdlc/changes/status").json()
    assert st_ent["enabled"] is False and st_ent["sandboxes_enabled"] is False and st_ent["reason"]

    # Backend API refuses POST /prove with 403 when PDLC is disabled!
    blocked = client.post("/api/v1/pdlc/changes/prove", json={"pr_url": "https://github.com/acme/checkout/pull/1"})
    assert blocked.status_code == 403

    ws.settings = {"pdlc_enabled": True}
    db_session.commit()
    st_override = pdlc_module_status(db_session, ws.id)
    assert st_override["enabled"] is True and st_override["source"] == "workspace_setting"
    assert st_override["sandboxes_enabled"] is False


def _async_return(value: Any):
    async def _fn(*_args, **_kwargs):
        return value

    return _fn
