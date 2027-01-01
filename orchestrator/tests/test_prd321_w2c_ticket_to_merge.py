"""PRD-321 Wave 2C: 'Take a ticket to a merge' workflow, US-201/203/204/205 execution, unified Change Proof, and API."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from api.pdlc_changes import router as pdlc_changes_router
from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import SessionLocal, get_db
from core.models.core import Agent, BoardTask, User
from core.models.orchestration import OrchestrationTask
from core.models.orchestration_enums import ActorType, TaskState
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_approvals import APPROVAL_POLICY_FLEXIBLE, APPROVAL_POLICY_SEPARATE
from core.models.workflow_definitions import FINISHED, WorkflowRun
from core.models.workspaces import Workspace
from core.workspaces.audit import AuditLog
from core.workspaces.models import WorkspaceMember
from services.orchestration_state import transition_task
from services.pdlc import alert_rules as pdlc_alert_rules_mod
from services.pdlc import approvals as pdlc_approvals_mod
from services.pdlc import merge_policy as pdlc_merge_policy_mod
from services.pdlc.approvals import set_approval_policy
from services.pdlc.ticket_to_merge import (
    CODER_AGENT_NAME,
    TICKET_TO_MERGE_NAME,
    TICKET_TO_MERGE_TITLE,
    TICKET_TO_MERGE_WORKFLOW_YAML,
    VERIFIER_AGENT_NAME,
)
from services.workflow_engine import answers, calls, cards, move, store
from services.workflow_engine.checks import CATALOGUE, tickets as tickets_checks
from services.workflow_engine.format import parse
from services.workflow_engine.format.spec import MAX_STEPS
from services.workflow_engine.picture import draw

SHA_1 = "1" * 40
SHA_2 = "2" * 40
SHA_3 = "3" * 40
DIGEST_1 = "sha256:" + ("a" * 64)
TAR_SHA_1 = "sha256:" + ("b" * 64)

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
    """Ensure ``notifications`` exists on ``create_all`` CI shard DBs."""
    with SessionLocal() as db:
        db.execute(text(_CREATE_NOTIFICATIONS_SQL))
        db.commit()


def _seed_workspace(
    db,
    *,
    multi_person: bool = True,
    merge_enabled: bool = False,
    container_build_enabled: bool = False,
    check_command: Optional[str] = "pytest -q",
):
    ws = Workspace(id=uuid4(), name="PDLC W2C WS", slug=f"pdlc-w2c-{uuid4().hex[:8]}", owner_id=1)
    base = int(uuid4().int % 600_000) + 50_000
    role_map = (
        {"admin": "admin", "alice": "editor", "bob": "editor", "carol": "admin", "viewer": "viewer"}
        if multi_person
        else {"owner": "owner"}
    )
    users: Dict[str, User] = {}
    for idx, label in enumerate(role_map):
        user = User(
            id=base + idx,
            clerk_user_id=f"u2c_{base + idx}",
            email=f"{label}.{base}@example.com",
            username=f"{label}_w2c_{base}",
            name=label.capitalize(),
            is_active=True,
        )
        users[label] = user
        db.add(user)
    ws.owner_id = next(iter(users.values())).id
    db.add(ws)
    db.flush()
    for label, role in role_map.items():
        db.add(WorkspaceMember(workspace_id=ws.id, user_id=users[label].id, role=role, is_active=True))
    for agent_name in (CODER_AGENT_NAME, VERIFIER_AGENT_NAME):
        db.add(Agent(workspace_id=ws.id, name=agent_name, agent_type="custom", status="active", configuration={}))
    app = PdlcApp(
        workspace_id=ws.id,
        name="Billing Service",
        repository="acme/billing",
        folder=".",
        default_branch="main",
        check_command=check_command,
        merge_enabled=merge_enabled,
        container_build_enabled=container_build_enabled,
        dockerfile_path="Dockerfile" if container_build_enabled else None,
    )
    ticket = BoardTask(
        workspace_id=ws.id,
        title="Fix rounding bug in invoice totals",
        description="Round invoice totals to 2 decimal places using half-up rounding.",
        status="inbox",
    )
    db.add(app)
    db.add(ticket)
    db.commit()
    db.refresh(ticket)
    return ws, users, app, ticket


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


def _check_ans(passed: bool, *, commit: str = SHA_1, failed: str = "") -> Dict[str, Any]:
    return {
        "outcome": "passed" if passed else "failed",
        "passed": passed,
        "counted": True,
        "commit": commit,
        "tests_run": 12,
        "failed_count": 0 if passed else 1,
        "failed_tests": failed,
        "main_failed_tests": "",
        "new_failed_tests": failed,
        "settings": "",
        "log": "12 passed" if passed else f"FAILED {failed}",
    }


def _drain_claims(
    db,
    claims_list: List[calls.Claim],
    check_handler: Callable[[calls.Claim], Optional[Dict[str, Any]]],
    called_steps: Optional[List[str]],
) -> bool:
    queue = list(claims_list)
    ran = False
    while queue:
        ran = True
        claim = queue.pop(0)
        if called_steps is not None:
            called_steps.append(claim.call.step)
        stub = check_handler(claim)
        outcome = (
            calls.Outcome(calls.ANSWERED, calls._typed(claim.check, stub))
            if stub is not None
            else asyncio.run(calls.make(claim))
        )
        queue.extend(move.record_call(db, claim, outcome).claims)
    return ran


def _complete_agent_tasks(
    db,
    run: WorkflowRun,
    agent_outputs: Mapping[str, Dict[str, Any]],
    recorded_prompts: Optional[Dict[str, str]],
) -> bool:
    progressed = False
    steps_rec = (run.record or {}).get("steps") or {}
    for sid, entry in list(steps_rec.items()):
        if not isinstance(entry, Mapping) or entry.get("state") != "working":
            continue
        task_id = entry.get("task")
        if not task_id or sid not in agent_outputs:
            continue
        task = db.get(OrchestrationTask, task_id, populate_existing=True)
        if task is None or task.state != TaskState.QUEUED.value:
            continue
        if recorded_prompts is not None:
            recorded_prompts[sid] = task.description or ""
        task.output = json.dumps(agent_outputs[sid])
        for st in (TaskState.ASSIGNED, TaskState.RUNNING, TaskState.COMPLETED, TaskState.VERIFYING, TaskState.VERIFIED):
            transition_task(db, task, st, ActorType.COORDINATOR, "test", "done")
        db.commit()
        progressed = True
    return progressed


def _answer_open_cards(
    db, run: WorkflowRun, auto_answer_people: Optional[Mapping[str, tuple[int, str]]],
) -> bool:
    progressed = False
    for sid, (person_id, decision) in (auto_answer_people or {}).items():
        for card in cards.cards_of(db, run, [sid]):
            if not cards.is_open(card):
                continue
            answers.answer(db, run.workspace_id, card.id, person_id, decision, run_id=run.id)
            db.commit()
            progressed = True
    return progressed


def _drive_workflow(
    db,
    run_id: UUID,
    *,
    agent_outputs: Mapping[str, Dict[str, Any]],
    check_handler: Callable[[calls.Claim], Optional[Dict[str, Any]]],
    auto_answer_people: Optional[Mapping[str, tuple[int, str]]] = None,
    recorded_prompts: Optional[Dict[str, str]] = None,
    called_steps: Optional[List[str]] = None,
    max_iters: int = 80,
) -> WorkflowRun:
    for _ in range(max_iters):
        moved = move.advance(db, run_id)
        progressed = _drain_claims(db, moved.claims, check_handler, called_steps)
        run = db.get(WorkflowRun, run_id, populate_existing=True)
        if _complete_agent_tasks(db, run, agent_outputs, recorded_prompts):
            progressed = True
        if _answer_open_cards(db, run, auto_answer_people):
            progressed = True
        run = db.get(WorkflowRun, run_id, populate_existing=True)
        if run is None or run.state == FINISHED or not progressed:
            return run
    return db.get(WorkflowRun, run_id, populate_existing=True)


def _patch_local_db(monkeypatch, db) -> None:
    """Route local workflow check DB sessions onto the test's transactional ``db_session``."""
    @contextmanager
    def _yield_db():
        yield db

    monkeypatch.setattr(pdlc_alert_rules_mod, "SessionLocal", lambda: db)
    monkeypatch.setattr(pdlc_approvals_mod, "SessionLocal", lambda: db)
    monkeypatch.setattr(pdlc_merge_policy_mod, "SessionLocal", lambda: db)
    monkeypatch.setattr(tickets_checks, "get_db_session", _yield_db)
    monkeypatch.setattr(db, "close", lambda: None)


def _confirm_workflow(db, ws_id: UUID, saved_by: int, confirmed_by: int) -> None:
    ver = store.create(db, ws_id, TICKET_TO_MERGE_WORKFLOW_YAML, saved_by=saved_by)
    store.let_run(db, ws_id, ver.definition_id, ver.version, confirmed_by)
    db.commit()


# ---------------------------------------------------------------------------
# 1. Workflow YAML validation, US-203 blind verification invariant, & Rule 8 caps
# ---------------------------------------------------------------------------


def test_ticket_to_merge_yaml_valid_blind_verifier_and_rule8_caps():
    spec_cat = {name: chk.spec for name, chk in CATALOGUE.items()}
    parsed = parse(TICKET_TO_MERGE_WORKFLOW_YAML, spec_cat)
    body = parsed.body
    assert body["name"] == TICKET_TO_MERGE_NAME
    assert body["title"] == TICKET_TO_MERGE_TITLE
    assert body["starts"]["by"] == "hand"
    assert len(body["steps"]) <= MAX_STEPS

    pic = draw(body, CATALOGUE)
    assert len(pic["cards"]) == len(body["steps"])

    steps_by_id = {s["id"]: s for s in body["steps"]}
    # US-203 BLIND VERIFICATION INVARIANT: verifiers NEVER reference any coder step output!
    forbidden_coder_refs = ("change-r1", "fix-check-r2", "fix-review-r2", "fix-review-r3")
    for idx, vid in enumerate(("verify-r1", "verify-r2", "verify-r3"), start=1):
        prompt = steps_by_id[vid]["does"]
        assert steps_by_id[vid]["agent"] == VERIFIER_AGENT_NAME
        assert "${agree.acceptance-criteria}" in prompt
        assert f"${{diff-v{idx}.diff}}" in prompt
        assert f"${{diff-v{idx}.changed_files}}" in prompt
        for coder_step in forbidden_coder_refs:
            assert coder_step not in prompt

    # Rule 8 caps: 2 check rounds -> escalate-checks + ask-escalate-checks; 3 review rounds -> escalate-review + ask-escalate-review
    assert {"check-r1", "check-r2", "escalate-checks", "ask-escalate-checks"}.issubset(steps_by_id)
    assert "check-r3" not in steps_by_id
    assert {"verify-r1", "verify-r2", "verify-r3", "escalate-review", "ask-escalate-review"}.issubset(steps_by_id)
    assert "verify-r4" not in steps_by_id


# ---------------------------------------------------------------------------
# 2. US-201 Agree flow (unclear ticket + Rule 9 cannot-do stop)
# ---------------------------------------------------------------------------


def test_us201_unclear_ticket_posts_question_and_skips_coding_and_pr(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    _patch_local_db(monkeypatch, db_session)
    ws, users, app, ticket = _seed_workspace(db_session, multi_person=False)
    owner = users["owner"]
    client = _client_for(db_session, ws.id, owner)

    resp = client.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app.id), "ticket_id": ticket.id})
    assert resp.status_code == 201
    run_id = UUID(resp.json()["run_id"])

    called: List[str] = []
    run = _drive_workflow(
        db_session,
        run_id,
        agent_outputs={
            "agree": {
                "clear": False,
                "cannot-do": False,
                "question": "Should tax be rounded per line item or on the invoice subtotal?",
                "acceptance-criteria": "",
                "plan": "",
            },
        },
        check_handler=lambda _claim: None,
        called_steps=called,
    )
    assert run.state == FINISHED
    assert "note-unclear" in called
    assert "open-pr" not in called
    steps = (run.record or {}).get("steps") or {}
    assert steps["agree-approval"]["state"] == "off"
    assert steps["change-r1"]["state"] == "off"

    proof = client.get(f"/api/v1/pdlc/changes/{run_id}?check_latest=false").json()
    assert proof["workflow_kind"] == "ticket_to_merge"
    assert proof["agreement"]["clear"] is False
    assert "per line item" in proof["agreement"]["question"]
    assert proof["pull"] is None


def test_rule9_coding_cannot_do_posts_explanation_and_stops_cleanly(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    _patch_local_db(monkeypatch, db_session)
    ws, users, app, ticket = _seed_workspace(db_session, multi_person=False)
    owner = users["owner"]
    client = _client_for(db_session, ws.id, owner)

    run_id = UUID(
        client.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app.id), "ticket_id": ticket.id}).json()["run_id"]
    )
    called: List[str] = []
    run = _drive_workflow(
        db_session,
        run_id,
        agent_outputs={
            "agree": {
                "clear": True,
                "cannot-do": False,
                "question": "",
                "acceptance-criteria": "Round invoice totals to 2 decimals.",
                "plan": "Update billing/totals.py.",
            },
            "change-r1": {
                "done": False,
                "cannot-do": True,
                "summary": "Required currency library is absent from the offline package mirror.",
            },
        },
        check_handler=lambda _claim: None,
        auto_answer_people={"agree-approval": (owner.id, answers.DONE)},
        called_steps=called,
    )
    assert run.state == FINISHED
    assert "note-cannot-do" in called
    assert "open-pr" not in called
    steps = (run.record or {}).get("steps") or {}
    assert steps["head-r1"]["state"] == "off"


# ---------------------------------------------------------------------------
# 3. US-204 Rounds & Rule 8 escalations (2 failed checks / 3 failed reviews)
# ---------------------------------------------------------------------------


def test_us204_two_failed_check_rounds_escalates_to_person_and_skips_verify(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    _patch_local_db(monkeypatch, db_session)
    ws, users, app, ticket = _seed_workspace(db_session, multi_person=False)
    owner = users["owner"]
    client = _client_for(db_session, ws.id, owner)
    run_id = UUID(
        client.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app.id), "ticket_id": ticket.id}).json()["run_id"]
    )

    def _stub(claim: calls.Claim) -> Optional[Dict[str, Any]]:
        sid = claim.call.step
        if sid in ("head-r1", "head-r2"):
            return {"commit": SHA_1 if sid == "head-r1" else SHA_2, "branch": claim.call.inputs["branch"], "exists": True}
        if sid == "open-pr":
            return {"pull": 101, "pr_url": "https://github.com/acme/billing/pull/101", "commit": SHA_1, "branch": claim.call.inputs["head"], "node_id": "PR_101", "draft": True}
        if sid == "check-r1":
            return _check_ans(False, commit=SHA_1, failed="test_rounding_half_up")
        if sid == "check-r2":
            return _check_ans(False, commit=SHA_2, failed="test_rounding_half_up")
        return None

    called: List[str] = []
    run = _drive_workflow(
        db_session,
        run_id,
        agent_outputs={
            "agree": {"clear": True, "cannot-do": False, "question": "", "acceptance-criteria": "Half-up rounding", "plan": "Fix rounding"},
            "change-r1": {"done": True, "cannot-do": False, "summary": "Attempted round 1 fix"},
            "fix-check-r2": {"done": True, "cannot-do": False, "summary": "Attempted round 2 fix"},
        },
        check_handler=_stub,
        auto_answer_people={"agree-approval": (owner.id, answers.DONE)},
        called_steps=called,
    )
    assert "escalate-checks" in called
    assert "verify-r1" not in called
    assert "github-check" not in called
    # Run is paused waiting on human escalation card ask-escalate-checks!
    esc_cards = [c for c in cards.cards_of(db_session, run, ["ask-escalate-checks"]) if cards.is_open(c)]
    assert len(esc_cards) == 1
    assert "Round 1" in esc_cards[0].details["does"] and "Attempted round 2 fix" in esc_cards[0].details["does"]

    proof = client.get(f"/api/v1/pdlc/changes/{run_id}?check_latest=false").json()
    assert proof["rounds"]["escalated"] is True
    assert len(proof["rounds"]["check_rounds"]) == 2
    assert len(proof["rounds"]["review_rounds"]) == 0


def test_us204_three_failed_review_rounds_escalates_and_keeps_verifier_blind(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    _patch_local_db(monkeypatch, db_session)
    ws, users, app, ticket = _seed_workspace(db_session, multi_person=False)
    owner = users["owner"]
    client = _client_for(db_session, ws.id, owner)
    run_id = UUID(
        client.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app.id), "ticket_id": ticket.id}).json()["run_id"]
    )

    def _stub(claim: calls.Claim) -> Optional[Dict[str, Any]]:
        sid = claim.call.step
        if claim.check.title == "Read a branch head commit on GitHub":
            return {"commit": SHA_1, "branch": claim.call.inputs["branch"], "exists": True}
        if sid == "open-pr":
            return {"pull": 102, "pr_url": "https://github.com/acme/billing/pull/102", "commit": SHA_1, "branch": claim.call.inputs["head"], "node_id": "PR_102", "draft": True}
        if sid in ("check-r1", "check-rv2", "check-rv3"):
            return _check_ans(True, commit=SHA_1)
        if sid in ("diff-v1", "diff-v2", "diff-v3"):
            return {"commit": SHA_1, "files_changed": 1, "changed_files": "billing.py", "diff": "+round(x, 2)", "annotated_diff": "", "standards": "", "truncated": False}
        return None

    prompts: Dict[str, str] = {}
    called: List[str] = []
    secret_coder_note = "SECRET_CODER_EXPLANATION_TOKEN_991"
    run = _drive_workflow(
        db_session,
        run_id,
        agent_outputs={
            "agree": {"clear": True, "cannot-do": False, "question": "", "acceptance-criteria": "Use Decimal half-up", "plan": "Edit billing.py"},
            "change-r1": {"done": True, "cannot-do": False, "summary": secret_coder_note},
            "verify-r1": {"passed": False, "findings": "Still uses float round()", "tests-added": False},
            "fix-review-r2": {"done": True, "cannot-do": False, "summary": secret_coder_note},
            "verify-r2": {"passed": False, "findings": "Negative values round wrong", "tests-added": False},
            "fix-review-r3": {"done": True, "cannot-do": False, "summary": secret_coder_note},
            "verify-r3": {"passed": False, "findings": "Missing zero-total edge case", "tests-added": False},
        },
        check_handler=_stub,
        auto_answer_people={"agree-approval": (owner.id, answers.DONE)},
        recorded_prompts=prompts,
        called_steps=called,
    )
    assert "escalate-review" in called
    assert "final-check" not in called
    assert "merge" not in called
    for vid in ("verify-r1", "verify-r2", "verify-r3"):
        assert secret_coder_note not in prompts[vid]
    esc_cards = [c for c in cards.cards_of(db_session, run, ["ask-escalate-review"]) if cards.is_open(c)]
    assert len(esc_cards) == 1

    proof = client.get(f"/api/v1/pdlc/changes/{run_id}?check_latest=false").json()
    assert proof["rounds"]["escalated"] is True
    assert len(proof["rounds"]["review_rounds"]) == 3


# ---------------------------------------------------------------------------
# 4. US-205 End-to-end happy path + D5 container build + D6 merge policy
# ---------------------------------------------------------------------------


def _build_stub_answer(container_enabled: bool) -> Dict[str, Any]:
    return {
        "outcome": "built" if container_enabled else "skipped",
        "passed": True,
        "skipped": not container_enabled,
        "commit": SHA_3,
        "digest": DIGEST_1 if container_enabled else "",
        "oci_tar_sha256": TAR_SHA_1 if container_enabled else "",
        "dockerfile": "Dockerfile" if container_enabled else "",
        "context": "." if container_enabled else "",
        "log": "built ok" if container_enabled else "disabled",
    }


def _happy_path_stub(
    *, container_enabled: bool, recorded_actions: List[str],
) -> Callable[[calls.Claim], Optional[Dict[str, Any]]]:
    static_steps: Dict[str, Dict[str, Any]] = {
        "diff-v1": {"commit": SHA_1, "files_changed": 1, "changed_files": "billing.py", "diff": "+Decimal(x)", "annotated_diff": "", "standards": "", "truncated": False},
        "build": _build_stub_answer(container_enabled),
        "risk": {"tier": "standard", "is_sensitive": False, "reasons": "Standard change", "changed_tests": "", "looked_for": ""},
        "github-check": {"check_run_id": 9901, "name": "automatos/approved (main)", "commit": SHA_3, "branch": "main", "conclusion": "success", "html_url": "https://github.com/acme/billing/runs/9901"},
        "mark-ready": {"ready": True, "pull": 205, "commit": SHA_3, "pr_url": "https://github.com/acme/billing/pull/205"},
        "merge": {"merged_as": SHA_3},
    }
    tracked = {"open-pr", "build", "github-check", "mark-ready", "merge"}

    def _stub(claim: calls.Claim) -> Optional[Dict[str, Any]]:
        sid = claim.call.step
        if sid in tracked:
            recorded_actions.append(sid)
        if claim.check.title in (
            "Read a branch head commit on GitHub",
            "Verify branch head matches blind-verified commit",
        ):
            commit = SHA_3 if sid in ("final-head", "head-v1", "v1-pass-checked") else SHA_1
            return {"commit": commit, "branch": claim.call.inputs["branch"], "exists": True}
        if sid == "open-pr":
            return {"pull": 205, "pr_url": "https://github.com/acme/billing/pull/205", "commit": SHA_1, "branch": claim.call.inputs["head"], "node_id": "PR_205", "draft": True}
        if sid in ("check-r1", "check-v1", "final-check"):
            return _check_ans(True, commit=claim.call.inputs["commit"])
        return static_steps.get(sid)

    return _stub


def test_us205_happy_path_with_d5_build_and_d6_merge_allowed(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "TICKET_APPROVE_MERGES_PR_REPOS", "acme/billing")
    ws, users, app, ticket = _seed_workspace(
        db_session, multi_person=True, merge_enabled=True, container_build_enabled=True,
    )
    set_approval_policy(db_session, ws.id, APPROVAL_POLICY_SEPARATE, users["admin"].id)
    _confirm_workflow(db_session, ws.id, users["admin"].id, users["carol"].id)
    _patch_local_db(monkeypatch, db_session)

    admin_c = _client_for(db_session, ws.id, users["admin"])
    resp = admin_c.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app.id), "ticket_id": ticket.id})
    assert resp.status_code == 201
    run_id = UUID(resp.json()["run_id"])

    actions: List[str] = []
    prompts: Dict[str, str] = {}
    agent_outputs = {
        "agree": {"clear": True, "cannot-do": False, "question": "", "acceptance-criteria": "Half-up Decimal", "plan": "Update billing.py"},
        "change-r1": {"done": True, "cannot-do": False, "summary": "CODER_ONLY_NOTE_DO_NOT_LEAK"},
        "verify-r1": {"passed": True, "findings": "", "tests-added": True},
    }
    stub = _happy_path_stub(container_enabled=True, recorded_actions=actions)
    run = _drive_workflow(
        db_session,
        run_id,
        agent_outputs=agent_outputs,
        check_handler=stub,
        auto_answer_people={"agree-approval": (users["admin"].id, answers.DONE)},
        recorded_prompts=prompts,
    )
    assert "CODER_ONLY_NOTE_DO_NOT_LEAK" not in prompts["verify-r1"]
    assert "github-check" not in actions and "merge" not in actions

    # Under Separate policy, Admin (starter) is blocked, Carol (separate admin with merge permission) approves!
    open_cards = [c for c in cards.cards_of(db_session, run, ["approve-standard-separate"]) if cards.is_open(c)]
    assert len(open_cards) == 1
    with pytest.raises(answers.NotYours):
        answers.answer(db_session, ws.id, open_cards[0].id, users["admin"].id, answers.YES, run_id=run_id)
    answers.answer(db_session, ws.id, open_cards[0].id, users["carol"].id, answers.YES, run_id=run_id, reason="Verified")
    db_session.commit()

    run = _drive_workflow(db_session, run_id, agent_outputs=agent_outputs, check_handler=stub)
    assert run.state == FINISHED
    assert actions == ["open-pr", "build", "github-check", "mark-ready", "merge"]

    proof = admin_c.get(f"/api/v1/pdlc/changes/{run_id}?check_latest=false").json()
    assert proof["container_build"]["digest"] == DIGEST_1
    assert proof["merge"]["allowed"] is True
    assert proof["merge"]["merged"] is True
    assert proof["merge"]["sha"] == SHA_3
    assert proof["github_check"]["posted"] is True


def test_us205_stops_after_github_check_when_d6_merge_policy_denies(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "TICKET_APPROVE_MERGES_PR_REPOS", "")
    ws, users, app, ticket = _seed_workspace(
        db_session, multi_person=False, merge_enabled=False, container_build_enabled=False,
    )
    owner = users["owner"]
    set_approval_policy(db_session, ws.id, APPROVAL_POLICY_FLEXIBLE, owner.id)
    _patch_local_db(monkeypatch, db_session)

    client = _client_for(db_session, ws.id, owner)
    run_id = UUID(
        client.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app.id), "ticket_id": ticket.id}).json()["run_id"]
    )
    actions: List[str] = []
    agent_outputs = {
        "agree": {"clear": True, "cannot-do": False, "question": "", "acceptance-criteria": "Half-up", "plan": "Edit"},
        "change-r1": {"done": True, "cannot-do": False, "summary": "Done"},
        "verify-r1": {"passed": True, "findings": "", "tests-added": False},
    }
    stub = _happy_path_stub(container_enabled=False, recorded_actions=actions)
    run = _drive_workflow(
        db_session,
        run_id,
        agent_outputs=agent_outputs,
        check_handler=stub,
        auto_answer_people={
            "agree-approval": (owner.id, answers.DONE),
            "approve-flexible": (owner.id, answers.YES),
        },
    )
    assert run.state == FINISHED
    assert actions == ["open-pr", "build", "github-check"]

    proof = client.get(f"/api/v1/pdlc/changes/{run_id}?check_latest=false").json()
    assert proof["container_build"]["skipped"] is True
    assert proof["merge"]["allowed"] is False
    assert proof["merge"]["merged"] is False
    assert proof["github_check"]["posted"] is True


# ---------------------------------------------------------------------------
# 5. API isolation, US-307 confirmation refusal, PDLC gate, list & status
# ---------------------------------------------------------------------------


def test_api_from_ticket_us307_409_isolation_404_disabled_403_and_audit(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws1, users1, app1, ticket1 = _seed_workspace(db_session, multi_person=True)
    ws2, users2, app2, ticket2 = _seed_workspace(db_session, multi_person=False)

    # Multi-person workspace without confirmation -> 409 (US-307)
    admin1 = _client_for(db_session, ws1.id, users1["admin"])
    res_409 = admin1.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app1.id), "ticket_id": ticket1.id})
    assert res_409.status_code == 409
    assert res_409.json()["detail"]["needs_confirmation"] is True

    # Status reports ticket_workflow waiting for confirmation
    st = admin1.get("/api/v1/pdlc/changes/status").json()
    assert st["ticket_workflow"]["installed"] is True
    assert st["ticket_workflow"]["waits_for_confirmation"] is True

    # Cross-workspace ticket/app -> 404
    assert admin1.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app1.id), "ticket_id": ticket2.id}).status_code == 404
    assert admin1.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app2.id), "ticket_id": ticket1.id}).status_code == 404

    # Solo workspace starts cleanly, appears in GET /changes, and writes pdlc_change:ticket_started audit row
    owner2 = _client_for(db_session, ws2.id, users2["owner"])
    res_201 = owner2.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app2.id), "ticket_id": ticket2.id})
    assert res_201.status_code == 201
    run_id = res_201.json()["run_id"]
    listed = owner2.get("/api/v1/pdlc/changes").json()
    assert any(item["run_id"] == run_id and item["workflow_kind"] == "ticket_to_merge" for item in listed["items"])
    audit = (
        db_session.query(AuditLog)
        .filter(AuditLog.workspace_id == ws2.id, AuditLog.action == "pdlc_change:ticket_started")
        .first()
    )
    assert audit is not None and audit.details["ticket_id"] == ticket2.id

    # PDLC disabled -> 403
    ws2.settings = {"pdlc_enabled": False}
    db_session.commit()
    res_403 = owner2.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app2.id), "ticket_id": ticket2.id})
    assert res_403.status_code == 403
